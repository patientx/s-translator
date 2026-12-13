"""End-to-end prototype: a CBZ/ZIP, a folder of images or image files in, a translated CBZ out.

Three lanes work on different pages at the same time:
  GPU lane      detect -> crops -> OCR (routed per crop) -> erase      one page at a time, models loaded once
  translation   DeepSeek, in page order: each page gets the previous page's English as context, and the English
                earlier pages gave the names in its text
  CPU pool      letter, measuring pass                                 several pages at once (processes)
Then, for the whole job (one chapter, one dialogue size, as letter.py --chapter): chapter size = median of the
page sizes (scaled for pages at another resolution) -> final lettering (CPU pool) -> tight balloons shortened
(several at once) -> those pages lettered again, and every page if the chapter size moved. Same result as the
stage scripts' translate.py -> letter.py --chapter -> translate.py --shorten -> letter.py --chapter.

What has to share the 16 GB card decides the order of the GPU work:
  - FLUX (quality mode) runs in sd-server, which needs ~8.3 GB of its own. So every page is read first
    (detection, OCR), then the detection and OCR models are freed and every page is erased.
  - The local translator (Hy-MT2-7B on llama-server, ~8.5 GB) starts only after all GPU work, with the GPU
    models freed; lettering still overlaps with translation. DeepSeek overlaps with the GPU work.
A page that fails at any step is kept untranslated in the output; the job goes on.
--sequential runs the same code one step at a time: the baseline for the speed comparison.
--private keeps the pages' content out of the console: pages are numbered p001..., every stage's output goes
to <job>/private.log, and the console and timing.json get only counts, times and error types.

Usage: .venv/bin/python -I pipeline.py IN [IN ...] [-o OUT.cbz] [--mode fast|quality] [--art lama|osor|flux]
           [--flux-steps 3|4] [--translator deepseek|hymt] [--lang en|tr] [--about TEXT] [--names FILE] [--workers N] [--sequential]
           [--private] [--resume] [--script FILE] [--format same|png|jpg] [--job DIR] [--vram GB]
  IN            a .cbz/.zip, a folder of images, or image files (pages in natural name order)
  --mode        fast: LaMa for text over artwork (default) | quality: FLUX.2-klein on stable-diffusion.cpp
  --art         the over-art eraser directly (overrides --mode)
  --flux-steps  FLUX's steps per region: 4 (default), or 3: a fifth less time per region, but a small drawing right
                beside the text can come out smeared (FINDINGS, "Quality mode: can FLUX cost less?")
  --translator  deepseek (default, the API) | hymt (Hy-MT2-7B, local, offline)
  --lang        the language to translate into: en (default) | tr (Turkish; English source text is translated too)
  --about       one line about the series for the translator; --names: a name list (glossary JSON)
  --script      letter this translation (a translate.py output keyed by page stem) instead of translating
  --job         work folder (default out/jobs/<input name>); the stage files stay there for inspection
  --vram        GB of VRAM PyTorch may hold (default 10; less while FLUX's server is up)
  --think       DeepSeek's thinking mode (better on damaged OCR, ~5x slower); DS_THINK=1 does the same
  --resume      continue the job in --job where it stopped, or start it. With other translation settings
                (translator, --think, --about, --names, --script, --format) the pages already read and erased
                are kept and only translating and lettering run again; --retranslate does that with the same
                settings. Another input, eraser, --flux-steps or --private setting starts the job over (exit 3).
Writes OUT.cbz (default <job>/<input name>.en.cbz) and <job>/timing.json. Exit status: 0 every page translated,
1 the CBZ was written but some pages are kept untranslated, 3 the job folder belongs to another input, eraser,
--flux-steps or --private setting, 4 the job folder isn't one, 5 the input was refused (over pipeline.LIMITS: a
ZIP bomb, a giant page, too many pages; retrying won't help); anything else: the job stopped (it can be resumed).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import queue
import re
import shutil
import signal
import statistics
import sys
import threading
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

# At most 2 ROCm hardware queues per process (set before torch loads; the servers inherit it). The card gives ROCm
# 8 compute queues; PyTorch and a HIP sd-server at the default 4 each filled them, the GPU then time-sliced the
# two processes, and a 4 s LaMa call took 90 s to over 8 min at 99% busy and 65 W (FINDINGS, "All on ROCm").
os.environ.setdefault("GPU_MAX_HW_QUEUES", "2")

ROOT = Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
PADDLE = ROOT / "models/PaddlePaddle__PaddleOCR-VL-1.6-GGUF"
HYMT = ROOT / "models/tencent__Hy-MT2-7B-GGUF/HY-MT2-7B-Q8_0.gguf"
# llama.cpp built with HIP (ROCm) by build_servers.sh, installed by setup.sh from the release: Vulkan compute on this
# card (Mesa RADV) hard-hung the PC (FINDINGS, "Later the same day"). LLAMA_SERVER points at another binary (an A/B
# test).
LLAMA_SERVER = os.environ.get("LLAMA_SERVER") or str(ROOT / ".tools/servers/llama-server/llama-server")


def natural(s):
    return [int(t) if t.isdecimal() else t.lower() for t in re.split(r"(\d+)", s)]


def auto_workers():
    """Lettering processes for this PC: one per core but two (the GPU lane and the main thread need theirs),
    fewer when RAM is short. Measured: a lettering process peaks at ~0.66 GB; the main process with its models
    and the servers need ~5 GB beside them. A browser left open must not push the PC out of memory."""
    cores = max(1, (os.cpu_count() or 4) - 2)
    try:
        avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
    except (OSError, StopIteration, ValueError):
        return cores
    return max(1, min(cores, int((avail - 5.0) / 0.8)))


def die_with_parent():
    """preexec_fn for a child server: the kernel stops it when the job dies (even by SIGKILL or a crash), so it
    can't stay behind holding VRAM. SIGKILL, not SIGTERM: llama-server ignores a SIGTERM while it is still
    loading its model and stayed behind with ~8.5 GB (2026-11-07); the servers and workers keep nothing."""
    if not sys.platform.startswith("linux"):
        return
    import ctypes
    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass


def durable_write(path, data):
    """Write a file so that after a crash or a hang it is either the old version or the whole new one (a
    temporary file, fsync, rename, fsync of the folder)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data.encode() if isinstance(data, str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def checkpoint(name):
    """Test hook for the resume tests: PIPELINE_KILL_AT=<name> kills the job right here, as a crash would."""
    if os.environ.get("PIPELINE_KILL_AT") == name:
        os.kill(os.getpid(), signal.SIGKILL)


def sha256_of(paths):
    """One checksum over the input files (for a folder: every image in it, in name order)."""
    h = hashlib.sha256()
    for inp in map(Path, paths):
        files = sorted((f for f in inp.rglob("*") if f.is_file()), key=lambda f: natural(str(f))) if inp.is_dir() \
            else [inp]
        for f in files:
            h.update(str(f.relative_to(inp) if inp.is_dir() else f.name).encode())
            with open(f, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
    return h.hexdigest()


class Progress:
    """Which page finished which step (read: detection, crops, OCR; erase; translate), kept in <job>/progress
    so an interrupted job resumes where it stopped. A step's mark is written only after os.sync(): a mark
    means the step's files are on disk. Files without one (written when a crash, a kill or a hang came, and
    after a hang often empty) are redone. Each lane also records the step it is in; a page that was in the same
    step when the job stopped twice is left out from then on (kept untranslated), so a page that hangs the PC
    can't stop every attempt."""
    STEPS = ("read", "erase", "translate")

    def __init__(self, job):
        self.d = job / "progress"
        self.d.mkdir(parents=True, exist_ok=True)

    def done(self, stem, step):
        return (self.d / f"{stem}.{step}").exists()

    def redo(self, stem, step):  # the step runs (again): every later step depends on it
        for s in self.STEPS[self.STEPS.index(step):]:
            (self.d / f"{stem}.{s}").unlink(missing_ok=True)

    def mark(self, stem, step):
        os.sync()
        durable_write(self.d / f"{stem}.{step}", "")

    def enter(self, lane, stem, step):
        durable_write(self.d / f"_current.{lane}", f"{step} {stem}")

    def leave(self, lane):
        (self.d / f"_current.{lane}").unlink(missing_ok=True)

    def left_out(self):
        return {f.name[:-len(".left-out")]: f.read_text() for f in self.d.glob("*.left-out")}

    def interrupted(self):
        """At a resume: the steps the lanes were in when the last run stopped -> [(step, stem, times)]."""
        out = []
        for f in sorted(self.d.glob("_current.*")):
            try:
                step, stem = f.read_text().split(" ", 1)
            except (OSError, ValueError):
                f.unlink(missing_ok=True)
                continue
            if self.done(stem, step):
                f.unlink(missing_ok=True)
                continue
            c = self.d / f"{stem}.{step}.stops"
            times = (int(c.read_text() or 0) if c.exists() else 0) + 1
            durable_write(c, str(times))
            if times >= 2:
                durable_write(self.d / f"{stem}.left-out", f"{step}: stopped the job {times} times")
            f.unlink(missing_ok=True)
            out.append((step, stem, times))
        return out


# a step's revision: bumped when its code changes what it produces, so a job made before redoes that step (and the
# steps after it) when it is resumed or translated again. erase 2: the sound-effect rules of 2026-11-07;
# 3: big sound effects that don't repeat are kept (erase.big_sound)
# 4: LaMa no longer sees a mirror image of the text it erases; 5: a line that starts with its speaker's name is
# not a repeated sound. read 2: a crop with nothing to read is not text; 3: a line of which only a piece was
# boxed is read whole (make_crops.unread_line)
STEP_REVS = {"read": 3, "erase": 5}
IMAGE_OPTS = ("art", "flux_steps", "private", "keep_latin")  # what reading and erasing depend on: a change starts the job over
TARGET = {"lang": "en"}  # the language of this run (main sets it); the eraser keeps Latin text only for English
LETTER_OPTS = ("format",)        # what only the lettered pages depend on: a change letters them again
# every other option is the translation's: a change translates again, keeping the pages read and erased


def forget_lettering(job, prog):
    """The lettered pages go (they are made again on every resume anyway); the translations stay."""
    (prog.d / "_complete").unlink(missing_ok=True)
    (job / "timing.json").unlink(missing_ok=True)
    for d in ("letter", "final"):
        shutil.rmtree(job / d, ignore_errors=True)


def forget_translation(job, prog):
    """Translation settings changed (or --retranslate): drop the translations, the lettering and the marks of
    the translate step, keep every page as read and erased. Returns how many pages are erased."""
    for f in list(prog.d.glob("*.translate")) + list(prog.d.glob("*.translate.stops")):
        f.unlink(missing_ok=True)
    for f in prog.d.glob("*.left-out"):  # a page left out while translating gets its chance with the new ones
        if f.read_text().startswith("translate:"):
            f.unlink(missing_ok=True)
    (prog.d / "_current.net").unlink(missing_ok=True)
    for f in ("translation.json", "translation_final.json"):
        (job / f).unlink(missing_ok=True)
    forget_lettering(job, prog)
    os.sync()
    return len(list(prog.d.glob("*.erase")))


class Status:
    """<job>/status.json, rewritten every second while the job runs and at each phase: pages read, erased,
    translated and lettered, pages failed, and the phase. For the s-translator command's progress line (and a
    web page later); the progress marks stay the job's real state. t0 tells a reader this run's file from one
    an earlier run left."""
    def __init__(self, job, prog, n, failed):
        self.f, self.prog, self.n, self.failed = job / "status.json", prog, n, failed
        self.t0, self.phase, self.lettered = time.time(), "starting", set()
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.write()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self.stop.wait(1.0):
            self.write()

    def write(self):
        with self.lock:
            c = {"read": 0, "erase": 0, "translate": 0}
            try:
                for name in os.listdir(self.prog.d):
                    k = name.rsplit(".", 1)[-1]
                    if k in c:
                        c[k] += 1
            except OSError:
                pass
            data = {"t0": self.t0, "phase": self.phase, "pages": self.n, **c, "lettered": len(self.lettered),
                    "failed": len(self.failed)}
            try:
                tmp = self.f.with_name("status.json.tmp")
                tmp.write_text(json.dumps(data))
                os.replace(tmp, self.f)
            except OSError:
                pass

    def set(self, phase):
        self.phase = phase
        self.write()

    def close(self):
        self.stop.set()
        self.set("done")


# Limits on input from anyone else, checked before anything is unpacked: a "ZIP bomb" (a small archive that
# unpacks to gigabytes) or a giant image would otherwise fill the RAM, since every entry is read whole. The
# sizes in a ZIP's headers can be trusted: Python's zipfile stops at the declared size and fails the CRC check.
LIMITS = {
    "file_mb": 200,      # one page or archive entry, unpacked (a 100 MP PNG is ~100-150 MB)
    "total_mb": 3000,    # everything in the inputs, unpacked
    "ratio": 100,        # unpacked/packed for an entry over 1 MB (JPEG and PNG pages barely compress)
    "entries": 3000,     # files in one archive
    "pages": 1000,       # pages in one job
    "page_mp": 100,      # pixels per page, in millions (an 800 x 60,000 webtoon strip is 48)
}


class InputRefused(ValueError):
    """An input over LIMITS (exit 5: retrying won't help). The message holds sizes and counts only, no names."""


def check_archive(z):
    """Refuse a ZIP/CBZ whose headers announce too much (see LIMITS); returns its unpacked size in bytes."""
    infos = [i for i in z.infolist() if not i.is_dir()]
    if len(infos) > LIMITS["entries"]:
        raise InputRefused(f"the archive has {len(infos)} files (limit {LIMITS['entries']})")
    for i in infos:
        if i.file_size > LIMITS["file_mb"] * 2**20:
            raise InputRefused(f"a file in the archive unpacks to {i.file_size / 2**20:.0f} MB "
                               f"(limit {LIMITS['file_mb']} MB)")
        if i.file_size > 2**20 and i.file_size > LIMITS["ratio"] * max(i.compress_size, 1):
            raise InputRefused(f"a file in the archive is compressed {i.file_size / max(i.compress_size, 1):.0f}x "
                               f"(limit {LIMITS['ratio']}x: a ZIP bomb?)")
    return sum(i.file_size for i in infos)


def check_inputs(inputs):
    """Refuse inputs over LIMITS before unpacking (also used by runner.py on its inbox). Page pixels are checked
    per page in unpack()."""
    total, pages = 0, 0
    for inp in map(Path, inputs):
        if inp.is_dir():
            files = [p for p in inp.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT]
            sizes = [p.stat().st_size for p in files]
        elif inp.suffix.lower() in (".cbz", ".zip"):
            with zipfile.ZipFile(inp) as z:
                total += check_archive(z)
                pages += sum(1 for n in z.namelist() if Path(n).suffix.lower() in IMAGE_EXT and "__MACOSX" not in n)
            continue
        else:
            sizes = [inp.stat().st_size]
        if any(s > LIMITS["file_mb"] * 2**20 for s in sizes):
            raise InputRefused(f"a page file is over {LIMITS['file_mb']} MB")
        total, pages = total + sum(sizes), pages + len(sizes)
    if total > LIMITS["total_mb"] * 2**20:
        raise InputRefused(f"the input unpacks to {total / 2**20:.0f} MB (limit {LIMITS['total_mb']} MB)")
    if pages > LIMITS["pages"]:
        raise InputRefused(f"the input has {pages} pages (limit {LIMITS['pages']})")


def check_page(data):
    """Refuse a page over LIMITS['page_mp'] from its header (nothing decoded). A file Pillow can't read passes:
    its page fails later and is kept as it was."""
    import io
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
    except Image.DecompressionBombError:
        raise InputRefused(f"a page is over {2 * Image.MAX_IMAGE_PIXELS / 1e6:.0f} MP") from None
    except Exception:
        return
    if w * h > LIMITS["page_mp"] * 1e6:
        raise InputRefused(f"a page is {w}x{h} ({w * h / 1e6:.0f} MP, limit {LIMITS['page_mp']} MP)")


def unpack(inputs, pages_dir, numbered=False):
    """Copy the pages into pages_dir as <stem><ext>, in reading order. Stems come from the file names, or are
    p001, p002... (numbered). Returns the pages [{"stem", "name", "ext"}] and the archive's other entries
    (ComicInfo.xml...) as [(name, bytes)]. Raises InputRefused for inputs over LIMITS."""
    check_inputs(inputs)
    found, other = [], []
    for inp in map(Path, inputs):
        if inp.is_dir():
            found += [(str(p.relative_to(inp)), p.read_bytes) for p in inp.rglob("*")
                      if p.is_file() and p.suffix.lower() in IMAGE_EXT]
        elif inp.suffix.lower() in (".cbz", ".zip"):
            z = zipfile.ZipFile(inp)
            for info in z.infolist():
                n = info.filename
                if n.endswith("/") or "__MACOSX" in n:
                    continue
                if Path(n).suffix.lower() in IMAGE_EXT:
                    found.append((n, lambda info=info, z=z: z.read(info)))
                else:
                    other.append((n, z.read(info)))
        else:
            found.append((inp.name, inp.read_bytes))
    pages, seen = [], set()
    pages_dir.mkdir(parents=True, exist_ok=True)
    for i, (name, read) in enumerate(sorted(found, key=lambda x: natural(x[0])), 1):
        if numbered:
            stem = f"p{i:03d}"
        else:
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", str(Path(name).with_suffix(""))).strip("_") or "page"
        base, k = stem, 2
        while stem in seen:
            stem, k = f"{base}_{k}", k + 1
        seen.add(stem)
        ext = Path(name).suffix.lower()
        data = read()
        check_page(data)
        page = {"stem": stem, "name": name, "ext": ext, "file": f"{stem}{ext}"}
        fixed = normalized(data)
        if fixed is not None:  # the stages get the page as a viewer shows it; the original stays for a failed page
            (pages_dir.parent / "source").mkdir(exist_ok=True)
            (pages_dir.parent / "source" / f"{stem}{ext}").write_bytes(data)
            page["file"], page["source"] = f"{stem}.png", f"{stem}{ext}"
            data = fixed
        (pages_dir / page["file"]).write_bytes(data)
        pages.append(page)
    return pages, other


def normalized(data):
    """The page as a viewer shows it, as PNG bytes, or None when it needs nothing (an ordinary RGB, grey or
    palette page keeps its exact bytes). Fixed: an EXIF orientation (pixels stored sideways), transparency
    (on white, the paper; converting to RGB would make it black), 16- and 32-bit pixels (to 8-bit; converting
    clips them to white). A file that can't be read is left alone: its page fails and is kept as it was."""
    import io
    import numpy as np
    from PIL import Image, ImageOps
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except Exception:
        return None
    rotated = im.getexif().get(0x0112, 1) not in (0, 1)
    alpha = im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info
    deep = im.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F")
    if not (rotated or alpha or deep):
        return None
    if rotated:
        im = ImageOps.exif_transpose(im)
    if deep:
        a = np.asarray(im).astype(np.float64)
        if im.mode.startswith("I;16"):
            a = a / 257.0
        else:
            lo, hi = float(a.min()), float(a.max())
            a = (a - lo) * (255.0 / (hi - lo)) if hi > lo else a * 0
        im = Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8), "L")
    if alpha:
        im = im.convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def unpack_others(inputs):
    """The archives' non-image entries (ComicInfo.xml...) as [(name, bytes)], for the output CBZ."""
    out = []
    for inp in map(Path, inputs):
        if inp.is_file() and inp.suffix.lower() in (".cbz", ".zip"):
            z = zipfile.ZipFile(inp)
            check_archive(z)
            out += [(info.filename, z.read(info)) for info in z.infolist()
                    if not info.is_dir() and "__MACOSX" not in info.filename
                    and Path(info.filename).suffix.lower() not in IMAGE_EXT]
    return out


class Clock:
    """Start and end of every step, per lane, for timing.json and the summary."""

    def __init__(self):
        self.t0, self.spans, self.lock = time.time(), [], threading.Lock()

    def add(self, lane, step, stem, t1, t2):
        with self.lock:
            self.spans.append({"lane": lane, "step": step, "page": stem,
                               "start": round(t1 - self.t0, 3), "end": round(t2 - self.t0, 3)})

    def run(self, lane, step, stem, fn, *a, **k):
        t = time.time()
        try:
            return fn(*a, **k)
        finally:
            self.add(lane, step, stem, t, time.time())


class LlamaServer:
    """A llama-server (llama.cpp built with HIP, LLAMA_SERVER) of this job's own, on a free port, stopped at the
    end."""

    def __init__(self, args, log_path):
        self.args, self.log_path, self.proc, self.log, self.url = args, log_path, None, None, None

    def start(self, timeout=300):
        import atexit
        import socket
        import subprocess
        import urllib.request
        from rocm_env import server_env  # PyTorch's ROCm from the venv, not the distro's
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen([LLAMA_SERVER, *self.args, "--host", "127.0.0.1", "--port", str(port)],
                                     stdout=self.log, stderr=subprocess.STDOUT,
                                     preexec_fn=die_with_parent if sys.platform.startswith("linux") else None,
                                     env=server_env(LLAMA_SERVER))
        atexit.register(self.close)
        t = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            if time.time() - t > timeout:
                raise RuntimeError(f"llama-server did not become ready within {timeout} s")
            time.sleep(0.5)
        self.url = f"http://127.0.0.1:{port}"
        return port

    def close(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except Exception:
                self.proc.kill()
        if self.log is not None:
            self.log.close()
            self.log = None


class NeedsServer(Exception):
    """Raised while reading in the PyTorch phase when a crop needs a llama-server engine (PaddleOCR-VL): the page
    finishes its reading in the llama-server phase, after every page's PyTorch work."""


SERVER_ENGINES = {"paddle-vl-1.6"}  # OCR engines on llama-server; the others run in PyTorch
HANDOVER_S = 2.0  # the pause at each switch between PyTorch and llama-server work (twice per chapter)


def vram_used_mb():
    for f in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            return int(f.read_text()) // 2**20
        except (OSError, ValueError):
            pass
    return 0


def wait_vram_settled(timeout=10.0):
    """Until the card's used memory stops changing (a stopped server's memory is back), at most timeout s."""
    t, last = time.time(), vram_used_mb()
    while time.time() - t < timeout:
        time.sleep(0.25)
        now = vram_used_mb()
        if abs(now - last) < 64:
            return
        last = now


class PaddleOCR:
    """PaddleOCR-VL 1.6 as an OCR engine, its server started the first time a Korean or Chinese crop needs it
    (the same flags as the benchmarks' server on :8081). If it cannot start, every such crop gets an empty reading,
    which ocr_route counts as a hard fail and replaces with Hayai's."""

    def __init__(self, log_path):
        self.srv = LlamaServer(["-m", str(PADDLE / "PaddleOCR-VL-1.6-GGUF.gguf"), "--mmproj",
                                str(PADDLE / "PaddleOCR-VL-1.6-GGUF-mmproj.gguf"), "--temp", "0", "-ngl", "99",
                                "-c", "8192"], log_path)
        self.f, self.broken = None, None
        if os.environ.get("PADDLE_OFF"):  # test switch: no llama-server on the GPU; Hayai reads Korean/Chinese
            self.broken = "PADDLE_OFF set"

    def __call__(self, im):
        if self.f is None and not self.broken:
            try:
                from ocr_engines import eng_llama
                self.f = eng_llama(self.srv.start(180))
            except Exception as e:
                self.broken = str(e)
                self.srv.close()
                print(f"  ! PaddleOCR-VL unavailable ({e}); Hayai reads Korean/Chinese for the rest of this job")
        if self.broken:
            return ""
        try:
            return self.f(im)
        except Exception as e:  # one crop falls back to Hayai, not the page
            print(f"  ! PaddleOCR-VL request failed ({e}); Hayai's reading used for this crop")
            return ""

    def close(self):
        self.srv.close()


class Timed:
    """A model call that adds its time to a profile (prof[key] = [seconds, calls]); key may be a function of
    nothing (the current step). Attributes pass through, so close() and the like still work."""

    def __init__(self, fn, key, prof):
        self.fn, self.key, self.prof = fn, key, prof

    def __call__(self, *a, **k):
        t = time.time()
        try:
            return self.fn(*a, **k)
        finally:
            key = self.key() if callable(self.key) else self.key
            e = self.prof.setdefault(key, [0.0, 0])
            e[0] += time.time() - t
            e[1] += 1

    @property
    def batch(self):
        """fn.batch (several inputs in one call), timed the same way and counted as that many calls. A model
        without one has no batch here either (AttributeError, as getattr(x, "batch", None) expects)."""
        many = self.fn.batch

        def timed(items):
            t = time.time()
            try:
                return many(items)
            finally:
                key = self.key() if callable(self.key) else self.key
                e = self.prof.setdefault(key, [0.0, 0])
                e[0] += time.time() - t
                e[1] += len(items)
        return timed

    def __getattr__(self, name):
        return getattr(self.fn, name)


class GpuLane:
    """Every GPU model of the job, loaded once: detection, the OCR engines (on first use), LaMa and the
    over-art eraser. Only one thread calls it. prof: time per model and step (the profile in timing.json)."""

    def __init__(self, art, job, vram_gb, flux_steps=4):
        import torch
        self.torch, self.total = torch, torch.cuda.get_device_properties(0).total_memory
        self.cap(vram_gb)
        self.vram = {}  # per page: the most PyTorch held, GB
        self.vram_step = {"read": {}, "erase": {}}  # the same, per step
        import erase
        erase.KEEP_LATIN = TARGET["lang"] == "en"
        from detect import load_models
        from ocr_route import reader
        self.erase = erase
        self.prof, self.step = {}, "read"
        kor, ogk, seg = load_models()
        self.models = (Timed(kor, "read: detect koharu", self.prof), Timed(ogk, "read: detect ogkalu", self.prof),
                       Timed(seg, "read: glyph segmenter", self.prof))
        self.lama = Timed(erase.Lama(ROOT / "models/lama/anime-manga-big-lama.pt"), "erase: lama", self.prof)
        self.art, self.flux = art, erase.art_eraser(art, flux_steps)
        if self.flux is not None:
            self.flux = Timed(self.flux, f"erase: {art}", self.prof)
        # the glyph segmenter that built the masks also checks art erasers for redrawn text
        self.glyph_check = None
        if self.flux is not None:
            from PIL import Image
            self.glyph_check = Timed(lambda img: seg(Image.fromarray(img)) > 0, "erase: glyph check", self.prof)
        self.engines = {"paddle-vl-1.6": PaddleOCR(job / "paddle_server.log")}
        self.cached = reader(self.engine)

        def torch_only(name):
            if name in SERVER_ENGINES:
                raise NeedsServer(name)
            return self.engine(name)
        self.cached_torch = reader(torch_only)  # a cache hit never asks for the engine

    def cap(self, gb):
        """A ceiling for PyTorch's caching allocator. Without one it kept every block it ever used, and with
        llama-server beside it the card sat at 16.0 of 16 GB. A page that needs more fails (kept untranslated)."""
        self.torch.cuda.set_per_process_memory_fraction(min(1.0, gb * 2**30 / self.total), 0)

    def engine(self, name):
        if name not in self.engines:
            from ocr_engines import ENGINES
            self.engines[name] = ENGINES[name]()
        return Timed(self.engines[name], lambda: f"{self.step}: ocr {name}", self.prof)

    def _track(self, stem, fn, step):
        self.torch.cuda.reset_peak_memory_stats()
        try:
            return fn()
        finally:
            peak = round(self.torch.cuda.max_memory_reserved() / 2**30, 2)
            self.vram[stem] = max(self.vram.get(stem, 0), peak)
            self.vram_step[step][stem] = max(self.vram_step[step].get(stem, 0), peak)
            self.torch.cuda.empty_cache()  # cached blocks back to the card after every step, for the servers too

    def read(self, clock, stem, path, torch_only=False):
        """Detection, crops and OCR routing. torch_only: the PyTorch part only; returns True when the page still
        needs a llama-server engine (PaddleOCR-VL for Korean/Chinese crops), which finish_read() then runs."""
        from detect import detect_page
        from make_crops import crop_page
        from ocr_route import route_page

        self.step = "read"
        pending = {"server": False}

        def run():
            clock.run("gpu", "detect", stem, detect_page, self.models, path, preview=False)
            clock.run("gpu", "crops", stem, crop_page, stem, sheet=False)
            try:
                clock.run("gpu", "ocr", stem, route_page, stem, self.cached_torch if torch_only else self.cached)
            except NeedsServer:
                pending["server"] = True  # its Hayai and CPT-flex readings are cached already
        self._track(stem, run, "read")
        return pending["server"]

    def finish_read(self, clock, stem):
        """The llama-server phase of reading: the OCR routing again, every PyTorch reading from the cache, the
        Korean and Chinese crops read by PaddleOCR-VL."""
        from ocr_route import route_page
        self.step = "read"
        self._track(stem, lambda: clock.run("gpu", "ocr", stem, route_page, stem, self.cached), "read")

    def drop_server(self):
        """Stop PaddleOCR-VL's server once every page is read (waits for its process to exit): the rest of the GPU
        work is PyTorch."""
        p = self.engines.pop("paddle-vl-1.6", None)
        if p is not None:
            p.close()

    def handover(self):
        """A clean switch between the PyTorch and llama-server halves of the work: PyTorch's queued work finished
        and its spare memory returned, the card's memory settled (a stopped server's is back), then a short pause.
        It happens twice per chapter, each time through here. (Added while llama-server ran on Vulkan, before the
        hangs were traced to Vulkan itself; kept, it costs ~5 s a chapter.)"""
        self.torch.cuda.synchronize()
        self.torch.cuda.empty_cache()
        wait_vram_settled()
        time.sleep(HANDOVER_S)

    def erase_one(self, clock, stem, art_eraser=True):
        """art_eraser=False: LaMa erases the text over artwork too (the safer retry after a FLUX/OSOR failure)."""
        flux, check = (self.flux, self.glyph_check) if art_eraser else (None, None)
        self.step = "erase"
        line = self._track(stem, lambda: clock.run("gpu", "erase", stem, self.erase.erase_page, stem, self.lama,
                                                    self.art if art_eraser else "lama", flux, check,
                                                    lambda: self.engine("hayai"), extras=False), "erase")
        print(f"{line}  VRAM {self.vram[stem]:.1f} GB", flush=True)

    def drop_readers(self):
        """Free what only reading needs (the two detectors, CPT-flex, PaddleOCR-VL's server). Erasing keeps the
        glyph segmenter (redraw check), Hayai (region flags) and LaMa."""
        import gc
        self.models = (None, None, self.models[2])
        self.engines.pop("cpt-flex", None)
        p = self.engines.pop("paddle-vl-1.6", None)
        if p is not None:
            p.close()
        gc.collect()
        self.torch.cuda.empty_cache()

    def close(self):
        """Stop the servers and free every model (the local translator needs the card next)."""
        import gc
        for e in self.engines.values():
            if hasattr(e, "close"):
                e.close()
        if self.flux is not None and hasattr(self.flux, "close"):
            self.flux.close()
        self.models = self.lama = self.flux = self.glyph_check = None
        self.engines = {}
        gc.collect()
        self.torch.cuda.empty_cache()


# ---------------------------------------------------------------- lettering (runs in the CPU pool's processes)
def _worker_init():
    die_with_parent()  # a lettering process ends with its job
    import cv2
    cv2.setNumThreads(1)  # one page per process: OpenCV's own threads would only fight the other workers
    import letter  # noqa: F401  (loaded once per process, before the first page arrives)


def _rss_gb():
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)  # the process's peak RAM, GB


def _warm():
    return os.getpid()


def letter_measure(stem, entry, measured=None):
    """Measuring pass: the page's dialogue size and every block's largest fitting size (reused later).
    measured: sizes found before (same block box and text), not searched again."""
    import letter
    t = time.time()
    measured = dict(measured or {})
    _, ps = letter.letter_page(stem, entry, measured=measured, measure_only=True)
    return {"stem": stem, "page_size": ps, "measured": measured, "t": (t, time.time()), "rss": _rss_gb()}


def letter_final(stem, entry, size, measured, out_path):
    """Final pass at the chapter size: writes the lettered page and its layout."""
    import letter
    t = time.time()
    img, layout = letter.letter_page(stem, entry, size, measured=measured)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    letter.OUT.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".tmp" + out_path.suffix)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        img.save(tmp, quality=92)
    else:
        img.save(tmp)
    os.replace(tmp, out_path)
    (letter.OUT / f"{stem}.layout.json").write_text(json.dumps(layout, indent=1))
    return {"stem": stem, "layout": layout, "measured": measured, "t": (t, time.time()), "rss": _rss_gb()}


class Inline:
    """The --sequential stand-in for the process pool: runs each call at once, in this process."""

    class Done:
        def __init__(self, v=None, e=None):
            self.v, self.e = v, e

        def result(self):
            if self.e is not None:
                raise self.e
            return self.v

    def submit(self, fn, *a):
        try:
            return self.Done(fn(*a))
        except Exception as e:
            return self.Done(e=e)

    def shutdown(self, **k):
        pass


# ---------------------------------------------------------------- the job
def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="a CBZ/ZIP, a folder of page images or image files: one chapter")
    ap.add_argument("-o", "--out", help="the output CBZ (default: <job>/<name>.en.cbz)")
    ap.add_argument("--mode", choices=["fast", "quality"], default="fast",
                    help="the eraser for text over artwork: fast = LaMa, quality = FLUX.2-klein (default: fast)")
    ap.add_argument("--art", choices=["lama", "osor", "flux"], help="that eraser chosen directly (overrides --mode)")
    ap.add_argument("--flux-steps", type=int, choices=[3, 4], default=4,
                    help="FLUX's steps per region (default: 4). 3: a fifth less time per region, but a small drawing "
                         "right beside the text can come out smeared")
    ap.add_argument("--translator", choices=["deepseek", "hymt"], default="deepseek",
                    help="deepseek (the API, default) or hymt (Hy-MT2-7B, local and offline)")
    ap.add_argument("--lang", choices=["en", "tr"], default="en",
                    help="the language to translate into: en (default) or tr (Turkish; English text is translated too)")
    ap.add_argument("--about", default="", help="one line about the series, for the translator")
    ap.add_argument("--names", help='a JSON glossary {"source name": "English name"}')
    ap.add_argument("--workers", type=int, default=None, help="lettering processes (default: from free RAM)")
    ap.add_argument("--sequential", action="store_true", help="no overlap between GPU, translation and lettering")
    ap.add_argument("--private", action="store_true",
                    help="no page names or text on the console; the stages' output goes to <job>/private.log")
    ap.add_argument("--think", action="store_true",
                    help="DeepSeek's thinking mode: better on damaged OCR, ~5x slower (also DS_THINK=1)")
    ap.add_argument("--resume", action="store_true",
                    help="continue the job in --job where it stopped; with other translation settings only "
                         "translating and lettering run again")
    ap.add_argument("--retranslate", action="store_true",
                    help="with --resume: translate and letter again, keeping the pages already read and erased")
    ap.add_argument("--script", help="a finished translation to letter instead of translating")
    ap.add_argument("--format", choices=["same", "png", "jpg"], default="same",
                    help="the output pages' image format (default: the same as the input's)")
    ap.add_argument("--job", help="the job folder (default: app/out/jobs/<name>)")
    ap.add_argument("--vram", type=float, default=10.0, help="PyTorch's VRAM ceiling in GB (default: 10)")
    a = ap.parse_args(argv)
    TARGET["lang"] = a.lang
    if a.think and a.translator != "deepseek":
        ap.error("--think is DeepSeek's thinking mode; it doesn't apply to --translator hymt")
    think = a.translator == "deepseek" and (a.think or bool(os.environ.get("DS_THINK")))
    if think:
        os.environ["DS_THINK"] = "1"  # translate.py reads it for every request
    else:
        os.environ.pop("DS_THINK", None)  # a DS_THINK in the shell means nothing to Hy-MT2
    if a.workers is None:
        a.workers = auto_workers()
    art = a.art or {"fast": "lama", "quality": "flux"}[a.mode]
    if a.flux_steps != 4 and art != "flux":
        ap.error("--flux-steps is FLUX's setting; it applies to --mode quality (or --art flux)")
    local = a.translator == "hymt" and not a.script
    name = Path(a.inputs[0]).stem if len(a.inputs) == 1 else "job"
    job = Path(a.job) if a.job else ROOT / "out" / "jobs" / name
    out_cbz = Path(a.out) if a.out else job / f"{name}.{a.lang}.cbz"
    # one run at a time on a job folder: reletter.py (the owner's fixes, desktop app) takes the same lock, so a
    # page is never lettered again while this run deletes, writes or packs the pages (held until the run ends)
    import fcntl
    job.parent.mkdir(parents=True, exist_ok=True)
    job_lock = open(job.with_name(job.name + ".lock"), "w")
    fcntl.flock(job_lock, fcntl.LOCK_EX)
    # what the output depends on. Reading and erasing depend only on the pages, the eraser and --private (it
    # names the pages); the other settings only on translating and lettering, so a change there keeps them
    opts = {"art": art, "flux_steps": a.flux_steps if art == "flux" else None,
            "translator": a.translator, "think": think, "about": a.about, "format": a.format,
            "lang": a.lang, "keep_latin": a.lang == "en",
            "private": a.private, "names": sha256_of([a.names]) if a.names else None,
            "script": sha256_of([a.script]) if a.script else None}
    sha = sha256_of(a.inputs)
    meta, retranslate, reletter = None, None, False
    if a.resume and (job / "job.json").exists():
        try:
            meta = json.loads((job / "job.json").read_text())
        except (OSError, ValueError):
            meta = None
        old = dict(meta.get("options", {})) if meta else {}
        old.setdefault("think", False)  # a job from before --think
        old.setdefault("lang", "en")  # ...and from before --lang
        old.setdefault("keep_latin", True)
        old.setdefault("flux_steps", 4 if old.get("art") == "flux" else None)  # ...and from before --flux-steps
        if meta is not None and (meta.get("sha256") != sha or any(old.get(k) != opts[k] for k in IMAGE_OPTS)):
            print(f"{job} holds a job for another input, eraser, --flux-steps or --private setting; run without "
                  "--resume to start over", file=sys.stderr)
            sys.exit(3)
        if meta is not None:
            changed = sorted(k for k in opts if old.get(k) != opts[k])
            text = [k for k in changed if k not in LETTER_OPTS]
            retranslate = (f"other translation settings ({', '.join(text)})" if text
                           else "asked to translate again (--retranslate)" if a.retranslate else None)
            reletter = bool(changed) and retranslate is None
    if meta is None:  # a fresh folder: the stage caches must not carry another run's readings
        if job.exists():
            if not (job / ".pipeline-job").exists():
                print(f"{job} exists and is not a pipeline job folder; choose another --job", file=sys.stderr)
                sys.exit(4)
            shutil.rmtree(job)
        job.mkdir(parents=True)
        (job / ".pipeline-job").touch()

    # --private: everything the stages print (and the pool's processes, which inherit the descriptors) goes to
    # the job's private.log; the console gets say() only
    if a.private:
        console = os.fdopen(os.dup(1), "w", buffering=1)
        plog = open(job / "private.log", "a", buffering=1)
        sys.stdout.flush(), sys.stderr.flush()
        os.dup2(plog.fileno(), 1), os.dup2(plog.fileno(), 2)
    else:
        console = sys.stdout

    def say(*x):
        print(*x, file=console, flush=True)

    def failure(stem, step, e):
        if a.private:
            traceback.print_exc()  # the details, to private.log
            return f"{step}: {type(e).__name__}"
        return f"{step}: {type(e).__name__}: {e}"

    # every stage module reads its folders from these, at import time (also in the pool's processes)
    os.environ["BENCH_OUT"], os.environ["PAGES_DIR"] = str(job), str(job / "pages")
    for k in ("ERASE_OUT", "LETTER_OUT", "LETTER_SCRIPT", "LETTER_GROUPS"):  # overrides for the stage scripts run by hand
        os.environ.pop(k, None)
    sys.path.insert(0, str(ROOT))

    clock = Clock()
    prog = Progress(job)
    stale = []
    if meta is not None:
        stale = [st for st in Progress.STEPS[:2] if meta.get("revs", {}).get(st, 1) != STEP_REVS[st]]
    if stale:  # reading or erasing changed since this job ran: redo from the earliest such step
        for pg in meta["pages"]:
            prog.redo(pg["stem"], stale[0])
        forget_translation(job, prog)
        meta["revs"], meta["options"] = dict(STEP_REVS), opts
        durable_write(job / "job.json", json.dumps(meta, indent=1))
        say(f"the {'reader' if stale[0] == 'read' else 'eraser'} changed since this job ran: "
            + ("reading" if stale[0] == "read" else "erasing (the pages read are kept)") + " and translating again")
        retranslate, reletter = None, False
    if retranslate:
        kept = forget_translation(job, prog)
        say(f"{retranslate}: the {kept} pages already read and erased are kept; translating again")
    elif reletter:
        forget_lettering(job, prog)
        say("another output format: the translations are kept; lettering again")
    if retranslate or reletter:
        meta["options"] = opts
        durable_write(job / "job.json", json.dumps(meta, indent=1))
    if meta is None:
        try:
            pages, _ = unpack(a.inputs, job / "pages", numbered=a.private)
        except InputRefused as e:
            print(f"INPUT REFUSED: {e}", flush=True)
            sys.exit(5)
        os.sync()  # the pages are on disk before job.json says they are there
        durable_write(job / "job.json", json.dumps({"sha256": sha, "options": opts, "revs": STEP_REVS, "pages": pages},
                                                   indent=1))
        resumed = False
    else:
        pages, resumed = meta["pages"], True
    stems = [p["stem"] for p in pages]
    by_stem = {p["stem"]: p for p in pages}
    n = len(pages)
    failed = dict(prog.left_out())
    if resumed:
        for step, stem, times in prog.interrupted():
            if times >= 2:
                failed[stem] = f"{step}: stopped the job {times} times, left out"
        failed.update(prog.left_out())
        said = {st: sum(prog.done(s, st) for s in stems) for st in Progress.STEPS}
        say(f"resuming: {said['read']}/{n} read, {said['erase']}/{n} erased, {said['translate']}/{n} translated"
            + (f"; {len(failed)} pages left out (they stopped the job twice)" if failed else ""))
    say(f"{n} pages, over-art eraser {art}, translator {a.translator}{' (thinking)' if think else ''}, "
        + ("sequential" if a.sequential else f"overlapped, {a.workers} lettering processes"))
    status = Status(job, prog, n, failed)

    def final_path(p):
        ext = {"png": ".png", "jpg": ".jpg"}.get(a.format, p["ext"] if p["ext"] in (".jpg", ".jpeg", ".png") else ".png")
        return job / "final" / f"{p['stem']}{ext}"

    need_gpu = [p for p in pages if p["stem"] not in failed and not prog.done(p["stem"], "erase")]
    # the pool starts first, so its processes import the letterer while the GPU models load
    if a.sequential:
        pool = Inline()
    else:
        pool = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"), initializer=_worker_init)
        warm = [pool.submit(_warm) for _ in range(a.workers)]
    gpu = None
    if need_gpu:
        t = time.time()
        gpu = GpuLane(art, job, a.vram, a.flux_steps)
        clock.add("gpu", "load models", "-", t, time.time())
    if not a.sequential:
        for w in warm:
            w.result()

    import translate
    from ocr_route import load_json
    translate.BACKEND["name"] = a.translator
    translate.TARGET["lang"] = a.lang
    glossary = json.loads(Path(a.names).read_text()) if a.names else {}
    given = json.loads(Path(a.script).read_text()) if a.script else None
    # translations so far; after the shortening step, translation_final.json holds the finished script
    final_f = job / "translation_final.json"
    shortened = final_f.exists()
    script = load_json(final_f if shortened else job / "translation.json")
    # the owner's fixes (desktop app): lettered instead of the machine's English wherever they still apply, also
    # after translating again; the script itself stays the machine's translation
    import edits
    fixes = edits.load(job)

    def lettered(stem):
        return edits.apply(script[stem], fixes.get(stem))
    measures, mt = {}, None

    def translate_one(stem, previous, names):
        if given is not None:
            return given.get(stem) or {"lang": a.lang, "blocks": [], "skipped": []}
        return clock.run("net", "translate", stem, translate.translate_page, stem, glossary, a.about, previous,
                         names)

    ready = queue.Queue()
    progress = {"translated": 0}

    def translation_lane():  # pages arrive in reading order; each is lettered (measuring pass) once translated
        previous, names = [], {}  # names: the chapter's names so far, each with the English it got first
        for _ in stems:
            stem = ready.get()
            if stem in failed:
                continue
            if prog.done(stem, "translate") and stem in script:
                entry = script[stem]  # translated by an earlier run
            else:
                prog.redo(stem, "translate")
                prog.enter("net", stem, "translate")
                try:
                    entry = translate_one(stem, previous, names)
                    if any(str(b.get("skip", "")).startswith("translation failed") for b in entry.get("skipped", [])):
                        # a balloon without its English would be lettered empty, over text already erased
                        raise RuntimeError("some balloons were not translated")
                except Exception as e:
                    failed[stem] = failure(stem, "translate", e)
                    print(f"{stem}: translation FAILED ({failed[stem]})", flush=True)
                    prog.leave("net")
                    continue
                script[stem] = entry
                durable_write(job / ("translation_final.json" if shortened else "translation.json"),
                              json.dumps(script, ensure_ascii=False, indent=1))
                checkpoint(f"translate:{stem}:after")
                prog.mark(stem, "translate")
                prog.leave("net")
            previous = [b["text"] for b in entry["blocks"]][-12:]
            translate.remember(names, entry)
            measures[stem] = pool.submit(letter_measure, stem, edits.apply(entry, fixes.get(stem)))
            progress["translated"] += 1
            if progress["translated"] % 10 == 0 or progress["translated"] == n:
                say(f"  translated {progress['translated']}/{n}")

    retried = {}

    def safer(p, step, e):
        """One retry with safer settings, or None. Out of memory while reading: the page at most 8 MP (the output
        page is then that size too). Erasing with FLUX or OSOR failed: LaMa for the text over artwork."""
        import torch
        torch.cuda.empty_cache()
        if step == "read" and isinstance(e, torch.OutOfMemoryError) and not p.get("scaled"):
            from PIL import Image
            src = job / "pages" / p.get("file", f"{p['stem']}{p['ext']}")
            im = Image.open(src).convert("RGB")
            k = min(0.7, (8e6 / (im.width * im.height)) ** 0.5)
            if not p.get("source"):
                (job / "source").mkdir(exist_ok=True)
                shutil.copy(src, job / "source" / src.name)
                p["source"] = src.name
            im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS).save(
                job / "pages" / f"{p['stem']}.png")
            p["file"], p["scaled"] = f"{p['stem']}.png", True
            os.sync()
            durable_write(job / "job.json", json.dumps({"sha256": sha, "options": opts, "revs": STEP_REVS,
                                                        "pages": pages}, indent=1))
            return f"at {round(im.width * k)}x{round(im.height * k)} px"
        if step == "erase" and gpu.flux is not None:
            return "with LaMa for the text over artwork"
        return None

    def gpu_step(p, step, phase=None):
        """phase (reading only): "torch" does the PyTorch part and returns "server" if the page still needs
        PaddleOCR-VL; "server" finishes such a page. The GPU then switches between PyTorch and llama-server twice per
        chapter, not on every page (FINDINGS, "ROCm and Vulkan take turns", from when llama-server ran on Vulkan)."""
        stem = p["stem"]
        if stem in failed:
            return
        if prog.done(stem, step):
            return
        if phase != "server":
            prog.redo(stem, step)
        prog.enter("gpu", stem, step)
        checkpoint(f"{step}:{stem}:before")
        left = {"server": False}

        def run(safe=False):
            if step == "read" and phase == "server":
                gpu.finish_read(clock, stem)
            elif step == "read":
                left["server"] = gpu.read(clock, stem, job / "pages" / p.get("file", f"{stem}{p['ext']}"),
                                          torch_only=phase == "torch")
            else:
                gpu.erase_one(clock, stem, art_eraser=not safe)
        try:
            try:
                run()
            except Exception as e:
                how = safer(p, step, e)
                if how is None:
                    raise
                print(f"{stem}: {step} failed ({type(e).__name__}); trying once more {how}", flush=True)
                retried[stem] = f"{step}: {how}"
                run(safe=True)
        except Exception as e:
            failed[stem] = failure(stem, step, e)
            print(f"{stem}: {step} FAILED ({failed[stem]}); the page stays untranslated", flush=True)
            prog.leave("gpu")
            return
        if left["server"]:
            prog.leave("gpu")
            return "server"
        checkpoint(f"{step}:{stem}:after")
        prog.mark(stem, step)
        prog.leave("gpu")

    def read_all(say_every=True):
        """Every page's reading (quality mode, before the readers make room for sd-server): the PyTorch part of all
        pages, then PaddleOCR-VL (llama-server) for the pages that need it, then its server stops."""
        later = []
        for i, p in enumerate(pages, 1):
            if gpu_step(p, "read", phase="torch") == "server":
                later.append(p)
            if say_every and (i % 10 == 0 or i == n):
                say(f"  read {i}/{n}" + (f" ({len(later)} with Korean/Chinese text to read next)" if later else ""))
        if later:
            status.set("reading Korean/Chinese")
            gpu.handover()  # PyTorch -> llama-server
            for i, p in enumerate(later, 1):
                gpu_step(p, "read", phase="server")
                if i % 10 == 0 or i == len(later):
                    say(f"  Korean/Chinese read {i}/{len(later)}")
        gpu.drop_server()
        if later:
            gpu.handover()  # llama-server -> PyTorch

    lane = threading.Thread(target=translation_lane, daemon=True)
    overlap = not a.sequential and not local  # a local translator waits for the card
    if overlap:
        lane.start()
    try:
        if gpu is not None and gpu.flux is not None and art == "flux":
            # sd-server needs ~8.3 GB: read every page, then free the readers and erase every page
            status.set("reading")
            read_all()
            gpu.drop_readers()
            # room for sd-server beside PyTorch: its peak (~11 GB) plus the desktop (~1 GB). Measured: erasing
            # needs at most 2.4 GB of PyTorch memory, even on a 19.5 MP page
            gpu.cap(min(a.vram, max(3.0, gpu.total / 2**30 - 12.0)))
            status.set("erasing")
            for i, p in enumerate(pages, 1):
                gpu_step(p, "erase")
                ready.put(p["stem"])
                if i % 10 == 0 or i == n:
                    say(f"  erased {i}/{n}")
        else:
            # page by page, read then erased: each page goes to the translator at once, so DeepSeek works beside
            # the GPU. (Reading every page first made translation start only after all the reading, ~6.5 min
            # into a 107-page Chinese chapter, and end 158 s after the GPU; that order was there to switch between
            # ROCm and Vulkan only twice, and everything is ROCm now: FINDINGS, "Fast mode page by page again".)
            status.set("reading and erasing" if gpu is not None else "translating")
            for i, p in enumerate(pages, 1):
                if gpu is not None:
                    gpu_step(p, "read")
                    gpu_step(p, "erase")
                ready.put(p["stem"])
                if gpu is not None and (i % 10 == 0 or i == n):
                    say(f"  read and erased {i}/{n}")
            if gpu is not None:
                gpu.drop_server()  # PaddleOCR-VL's VRAM back before translating and lettering
        t_gpu_done = time.time()
        need_mt = local and any(s not in failed and not (prog.done(s, "translate") and s in script) for s in stems)
        if need_mt:  # the card is free: Hy-MT2 on a llama-server of the job's own
            status.set("starting the local translator")
            if gpu is not None:
                gpu.close()
            mt = LlamaServer(["-m", str(HYMT), "--jinja", "-ngl", "99", "-c", "8192"], job / "mt_server.log")
            t = time.time()
            try:
                mt.start()
                translate.URL = mt.url
            except Exception as e:
                say(f"  ! the local translator did not start ({type(e).__name__}); pages stay untranslated")
                print(f"local translator: {e}", flush=True)
            clock.add("net", "start translator", "-", t, time.time())
        if need_mt and mt.url is None:  # no translator: every page that still needs one stays as it was
            for s in stems:
                if not (prog.done(s, "translate") and s in script):
                    failed.setdefault(s, "translate: translator unavailable")
        status.set("translating")
        if not overlap:
            translation_lane()
        if overlap:
            lane.join()
    finally:
        if gpu is not None:
            gpu.close()

    # chapter size from the measuring pass, then the final pass
    rss = []

    def collect(futs, step):
        res = {}
        for stem, f in futs.items():
            try:
                r = f.result()
                clock.add("cpu", step, stem, *r["t"])
                rss.append(r.get("rss", 0))
                res[stem] = r
                if step == "letter final":
                    status.lettered.add(stem)
            except Exception as e:
                failed[stem] = failure(stem, step, e)
                print(f"{stem}: {step} FAILED ({failed[stem]}); the page stays untranslated", flush=True)
        return res

    from letter import chapter_sizes
    dims = {s: tuple(json.loads((job / "detect" / f"{s}.json").read_text())["size"]) for s in stems
            if (job / "detect" / f"{s}.json").exists()}

    def sizes_now():  # one dialogue size for the chapter, scaled for pages at another resolution
        return chapter_sizes({s: r["page_size"] for s, r in meas.items()}, {s: dims[s] for s in meas}) if meas else {}

    try:
        status.set("lettering")
        meas = collect(measures, "letter measure")
        ch = sizes_now()
        say(f"  chapter size {statistics.median(ch.values()) if ch else None} (median over pages)")

        def final(todo):
            futs = {s: pool.submit(letter_final, s, lettered(s), ch.get(s), meas[s]["measured"],
                                   str(final_path(by_stem[s])))
                    for s in todo if s in meas and s not in failed}
            return collect(futs, "letter final")

        done = final([s for s in stems if s in meas])
        checkpoint("letter:first-pass")
        say(f"  lettered {len(done)}/{n}")
        # balloons too small for their wording: shorter English (several requests at once), then letter again.
        # translation_final.json is the step's mark: a resumed job letters that script and never shortens twice
        if given is None and not shortened:
            tight = [s for s in done if any(l.get("tight") for l in done[s]["layout"])]
            if tight and local and mt is None:  # resumed after translating: shortening needs the server again
                mt = LlamaServer(["-m", str(HYMT), "--jinja", "-ngl", "99", "-c", "8192"], job / "mt_server.log")
                try:
                    mt.start()
                    translate.URL = mt.url
                except Exception as e:
                    print(f"local translator for shortening: {e}", flush=True)
                    tight = []

            status.set("shortening")

            def shorten(s):
                return clock.run("net", "shorten", s, translate.shorten_page, s, script[s], done[s]["layout"],
                                 edits.fixed_keys(script[s], fixes.get(s)))
            with ThreadPoolExecutor(4 if not a.sequential else 1) as ex:
                changed = [s for s, k in zip(tight, ex.map(shorten, tight)) if k]
            durable_write(final_f, json.dumps(script, ensure_ascii=False, indent=1))
            checkpoint("shorten:after")
            if changed:
                meas.update(collect({s: pool.submit(letter_measure, s, lettered(s), done[s]["measured"])
                                     for s in changed}, "letter measure"))
                ch_old, ch = ch, sizes_now()
                redo = [s for s in stems if s in meas] if ch != ch_old else changed
                say(f"  {len(changed)} pages shortened; chapter size {'changed' if ch != ch_old else 'unchanged'}; "
                    f"{len(redo)} pages lettered again")
                status.set("lettering again")
                done.update(final(redo))
    finally:
        if mt is not None:
            mt.close()
        pool.shutdown(wait=True)

    # the CBZ, written whole or not at all: every page in its original place; a failed page as it was
    status.set("writing")
    t = time.time()
    out_cbz.parent.mkdir(parents=True, exist_ok=True)
    tmp_cbz = out_cbz.with_name(out_cbz.name + ".part")
    kept = 0
    with zipfile.ZipFile(tmp_cbz, "w", zipfile.ZIP_STORED) as z:
        for p in pages:
            f = final_path(p)
            if p["stem"] in done and p["stem"] not in failed and f.exists():
                z.write(f, str(Path(p["name"]).with_suffix(f.suffix)))
            else:
                z.write(job / "source" / p["source"] if p.get("source") else
                        job / "pages" / p.get("file", f"{p['stem']}{p['ext']}"), p["name"])
                kept += 1
        for nm, data in unpack_others(a.inputs):
            z.writestr(nm, data)
    with open(tmp_cbz, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp_cbz, out_cbz)
    clock.add("main", "write cbz", "-", t, time.time())

    total = time.time() - clock.t0
    busy = {}
    for sp in clock.spans:
        busy.setdefault(sp["lane"], {}).setdefault(sp["step"], 0.0)
        busy[sp["lane"]][sp["step"]] += sp["end"] - sp["start"]
    vram = gpu.vram if gpu is not None else {}
    prof = gpu.prof if gpu is not None else {}
    summary = {"t0": clock.t0, "resumed": resumed, "retried": retried,
               "profile": {k: {"s": round(v[0], 1), "calls": v[1]} for k, v in sorted(prof.items())}, "lettering_rss_gb": max(rss, default=0),
               "vram_gb_by_step": gpu.vram_step if gpu is not None else {}, "vram_cap_gb": a.vram, "vram_gb": vram, "translator": a.translator,
               "pages": n, "failed": failed, "kept_untranslated": kept, "art": art, "flux_steps": opts["flux_steps"],
               "sequential": a.sequential,
               "workers": 0 if a.sequential else a.workers, "total_s": round(total, 1),
               "after_last_gpu_page_s": round(time.time() - t_gpu_done, 1),
               "busy_s": {ln: {k: round(v, 1) for k, v in st.items()} for ln, st in busy.items()},
               "usage": dict(translate.USAGE), "output": str(out_cbz)}
    durable_write(job / "timing.json", json.dumps({"summary": summary, "spans": clock.spans}, indent=1))
    durable_write(job / "progress" / "_complete", str(out_cbz))
    status.close()
    say(f"\n{n} pages in {total:.1f} s ({total / max(1, n):.1f} s/page){' (resumed)' if resumed else ''}; "
        f"{len(failed)} failed, {kept} kept untranslated; wrote {out_cbz}")
    if retried:
        from collections import Counter
        say("  retried with safer settings: " + ", ".join(f"{k} x{c}" for k, c in Counter(retried.values()).items()))
    if failed:  # step and error type only (no page names, no messages)
        from collections import Counter
        kinds = Counter(": ".join(v.split(": ")[:2]) for v in failed.values())
        say("  failures: " + ", ".join(f"{k} x{c}" for k, c in kinds.items()))
    for ln, st in summary["busy_s"].items():
        say(f"  {ln:<5} busy {sum(st.values()):7.1f} s  " + "  ".join(f"{k} {v:.1f}" for k, v in st.items()))
    say(f"  after the last GPU page: {summary['after_last_gpu_page_s']} s")
    if prof:
        say("  model time: " + ", ".join(f"{k} {v[0]:.1f} s/{v[1]}" for k, v in sorted(prof.items())))
    if vram:
        say(f"  PyTorch VRAM per page: peak {max(vram.values()):.1f} GB (cap {a.vram:.0f} GB), "
            f"median {statistics.median(vram.values()):.1f} GB")
    if translate.USAGE["requests"]:
        u = translate.USAGE
        say(f"  DeepSeek: {u['requests']} requests, {u['prompt']} prompt + {u['completion']} completion tokens")
    return 0 if not failed else 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
