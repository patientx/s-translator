"""Job runner: translates every CBZ dropped in an inbox folder, one job at a time, with nobody watching.

  <root>/inbox/     drop a .cbz or .zip here; optional settings for one job in <name>.json beside it
  <root>/outbox/    <name>.en.cbz (<name>.tr.cbz for "lang": "tr") and <name>.report.txt when its job finishes
  <root>/done/      the original (and its .json), moved here once its job finished
  <root>/failed/    the original, when its job couldn't finish after MAX_ATTEMPTS starts (see the report)
  <root>/work/      one folder per job (pipeline.py --job), kept so a stopped job can resume
  <root>/runner.json  default settings for every job; <root>/runner.log  what the runner did

A job stopped by a crash, a kill, a reboot or a hang resumes where it stopped the next time the runner starts
(pipeline.py --resume; a page that stopped the job twice in the same step is left out by the pipeline). The
runner waits while another program holds the GPU's memory, and writes the system log (sys_log.sh) beside every
job so a hang leaves evidence.

Settings (runner.json, then <name>.json; every key optional):
  {"mode": "fast" | "quality", "flux_steps": 4 | 3, "translator": "deepseek" | "hymt", "lang": "en" | "tr",
   "about": "one line about the series", "names": "/path/to/glossary.json", "private": true, "workers": 6, "vram": 10}
flux_steps (quality mode only): 3 is about a sixth quicker; a small drawing beside the text can smear (pipeline.py).
private (default true): page names and text stay out of the console and the report (see pipeline.py).

Usage: .venv/bin/python -I runner.py [--root DIR] [--once]     (--once: stop when the inbox is empty)
"""
import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from pipeline import InputRefused, check_inputs  # noqa: E402  (stdlib-only at import time)

PY = ROOT / ".venv" / "bin" / "python"
MAX_ATTEMPTS = 5            # starts per job before it is given up (resumes after crashes or reboots count)
GPU_BUSY_MB = 3000          # VRAM held by other programs above which a job waits (the desktop needs ~1 GB)
DEFAULTS = {"mode": "fast", "flux_steps": 4, "translator": "deepseek", "lang": "en", "about": "", "names": None, "private": True,
            "workers": None, "vram": 10}
STOP = {"now": False, "child": None}


def log(root, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(root / "runner.log", "a") as f:
        f.write(line + "\n")


def die_with_parent():
    import ctypes
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def write_whole(path, text):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def ready_inputs(inbox, seen):
    """CBZ/ZIP files in the inbox that have stopped growing (still being copied otherwise), oldest first.
    seen: {path: (size, mtime)} from the last look; a file counts once it is unchanged since then."""
    out = []
    for f in inbox.iterdir():
        try:
            if f.suffix.lower() not in (".cbz", ".zip") or not f.is_file():
                continue
            st = f.stat()
        except OSError:
            continue
        sig = (st.st_size, st.st_mtime)
        if seen.get(f) == sig and time.time() - st.st_mtime > 5:
            out.append((st.st_mtime, f))
        seen[f] = sig
    return [f for _, f in sorted(out, key=lambda item: item[0])]


def gpu_used_mb():
    for f in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_used")):
        try:
            return int(f.read_text()) // 2**20
        except (OSError, ValueError):
            pass
    return 0


class Stopped(Exception):
    pass


class GpuLock:
    """One translation on the GPU at a time, for the runner and the s-translator command (cli.py): a lock file
    shared by both, then a wait while another program holds the GPU's memory. stopped(): give up waiting."""
    def __init__(self, say, stopped=lambda: False):
        self.f, self.say, self.stopped = None, say, stopped

    def __enter__(self):
        d = Path.home() / "s-translator-jobs"
        d.mkdir(parents=True, exist_ok=True)
        self.f = open(d / "gpu.lock", "w")
        told = False
        while True:
            try:
                fcntl.flock(self.f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not told:
                    self.say("waiting: another translation (the runner or s-translator) is using the GPU")
                    told = True
                self.wait()
        told = False
        while (used := gpu_used_mb()) > GPU_BUSY_MB:
            if not told:
                self.say(f"waiting: another program holds {used / 1024:.1f} GB of the GPU's memory")
                told = True
            self.wait()
        return self

    def wait(self):
        if self.stopped():
            self.f.close()
            raise Stopped()
        time.sleep(2)

    def __exit__(self, *e):
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def settings(root, cbz):
    s = dict(DEFAULTS)
    for f in (root / "runner.json", cbz.with_suffix(".json")):
        if f.exists():
            try:
                s.update(json.loads(f.read_text()))
            except ValueError as e:
                raise ValueError(f"{f.name} is not valid JSON ({e})")
    return s


def job_id(cbz, private):
    """The job's folder name: the file's checksum (and, unless private, its name), so a re-added file resumes."""
    import hashlib
    h = hashlib.sha256()
    with open(cbz, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if private:
        return f"job-{h.hexdigest()[:12]}"
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in cbz.stem)[:40]
    return f"{stem}-{h.hexdigest()[:10]}"


def move_aside(src, folder):
    """An archive and its optional settings keep the same basename, even when renamed after a collision. The
    basename is new to the folder for every archive and settings name, so no file there takes another's settings;
    settings that another archive in the inbox still shares are copied, not moved."""
    folder.mkdir(exist_ok=True)
    side = src.with_suffix(".json") if src.suffix.lower() in (".cbz", ".zip") else None
    paired = side is not None and side.is_file()

    def taken(d):
        return d.exists() or any(d.with_suffix(x).exists() for x in (".cbz", ".zip", ".CBZ", ".ZIP", ".json"))

    dst, k = folder / src.name, 2
    while taken(dst):
        dst, k = folder / f"{src.stem} ({k}){src.suffix}", k + 1
    shared = paired and any(f.name != src.name and f.stem == src.stem and f.suffix.lower() in (".cbz", ".zip")
                            and f.is_file() for f in src.parent.iterdir())
    shutil.move(str(src), str(dst))
    if paired:
        (shutil.copy2 if shared else shutil.move)(str(side), str(dst.with_suffix(".json")))
    return dst


def report(root, cbz, work, out, code, s, attempts):
    """A plain-text report next to the output: what happened, per page by number, no page content."""
    mode = s["mode"] + (", FLUX in 3 steps" if s["mode"] == "quality" and s["flux_steps"] == 3 else "")
    lines = [f"{cbz.name}", f"settings: mode {mode}, translator {s['translator']}, private {s['private']}"]
    t = work / "timing.json"
    if t.exists():
        sm = json.loads(t.read_text())["summary"]
        pages = json.loads((work / "job.json").read_text())["pages"]
        num = {p["stem"]: i for i, p in enumerate(pages, 1)}
        lines += [f"pages: {sm['pages']}, translated: {sm['pages'] - sm['kept_untranslated']}, "
                  f"kept untranslated: {sm['kept_untranslated']}",
                  f"time of the last run: {sm['total_s'] / 60:.1f} min" + (" (resumed)" if sm.get("resumed") else ""),
                  f"starts of this job: {attempts}"]
        for stem, why in sorted(sm["failed"].items(), key=lambda kv: num.get(kv[0], 0)):
            why = ": ".join(why.split(": ")[:2]) if s["private"] else why
            lines.append(f"  page {num.get(stem, '?')}: kept untranslated ({why})")
    lines.append(f"output: {out.name}" if out.exists() else f"no output (pipeline exit {code})")
    rep = out.with_name(out.name[:-len(".en.cbz")] + ".report.txt")  # (".tr.cbz" is as long)
    write_whole(rep, "\n".join(lines) + "\n")
    return rep


def run_job(root, cbz):
    s = settings(root, cbz)
    jid = job_id(cbz, s["private"])
    work = root / "work" / jid
    work.mkdir(parents=True, exist_ok=True)
    att_f = work / "runner_attempts"
    attempts = (int(att_f.read_text() or 0) if att_f.exists() else 0) + 1
    write_whole(att_f, str(attempts))
    out_f = work / "output_name"  # chosen once, so a resumed job writes the same file
    if out_f.exists():
        out = root / "outbox" / out_f.read_text()
    else:
        out, k = root / "outbox" / f"{cbz.stem}.{s['lang']}.cbz", 2
        while out.exists():  # an earlier job's output of the same name stays
            out, k = root / "outbox" / f"{cbz.stem} ({k}).{s['lang']}.cbz", k + 1
        write_whole(out_f, out.name)
    if attempts > MAX_ATTEMPTS:
        log(root, f"{jid}: started {MAX_ATTEMPTS} times without finishing; given up")
        report(root, cbz, work / "job", out, "gave up", s, attempts - 1)
        move_aside(cbz, root / "failed")
        return
    cmd = [str(PY), "-I", str(ROOT / "pipeline.py"), str(cbz), "--job", str(work / "job"), "--resume",
           "-o", str(out), "--mode", s["mode"], "--translator", s["translator"], "--vram", str(s["vram"])]
    if s["mode"] == "quality" and s["flux_steps"] != 4:  # (ignored in fast mode: LaMa has no steps)
        cmd += ["--flux-steps", str(s["flux_steps"])]
    if s["lang"] != "en":
        cmd += ["--lang", s["lang"]]
    if s["about"]:
        cmd += [f"--about={s['about']}"]  # (as one argument: the text may start with -)
    if s["names"]:
        cmd += ["--names", s["names"]]
    if s["private"]:
        cmd += ["--private"]
    if s["workers"]:
        cmd += ["--workers", str(s["workers"])]
    log(root, f"{jid}: start {attempts} ({s['mode']}, {s['translator']})")
    sysl = subprocess.Popen(["bash", str(ROOT / "sys_log.sh"), str(work / f"sys{attempts}")],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, preexec_fn=die_with_parent)
    try:
        with open(work / "console.log", "a") as con:
            con.write(f"--- start {attempts} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            con.flush()
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=con, stderr=subprocess.STDOUT, preexec_fn=die_with_parent)
            STOP["child"] = p
            code = p.wait()
            STOP["child"] = None
            if code == 3:  # the job folder holds other settings (the .json changed): start this job over
                log(root, f"{jid}: settings changed since the job started; starting over")
                p = subprocess.Popen([c for c in cmd if c != "--resume"], cwd=ROOT, stdout=con,
                                     stderr=subprocess.STDOUT, preexec_fn=die_with_parent)
                STOP["child"] = p
                code = p.wait()
                STOP["child"] = None
    finally:
        (work / f"sys{attempts}").mkdir(parents=True, exist_ok=True)
        (work / f"sys{attempts}" / "stop").touch()
        try:
            sysl.wait(10)
        except subprocess.TimeoutExpired:
            sysl.kill()
    if STOP["now"]:
        log(root, f"{jid}: stopped (exit {code}); it resumes on the next start")
        return
    if code in (0, 1) and out.exists():
        rep = report(root, cbz, work / "job", out, code, s, attempts)
        log(root, f"{jid}: finished (exit {code})" + ("" if s["private"] else f" -> {out.name}, {rep.name}"))
        move_aside(cbz, root / "done")
    elif code == 5:  # over pipeline.LIMITS: retrying won't help
        log(root, f"{jid}: input refused (over the size limits); moved to failed/")
        move_aside(cbz, root / "failed")
    else:
        log(root, f"{jid}: stopped (exit {code}); next attempt resumes it")


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=str(Path.home() / "s-translator-jobs"))
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root).expanduser()
    for d in ("inbox", "outbox", "done", "failed", "work"):
        (root / d).mkdir(parents=True, exist_ok=True)
    lock = open(root / "runner.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"another runner is already using {root}")

    def stop(signum, frame):  # Ctrl-C or SIGTERM: end the current job cleanly; it resumes next time
        STOP["now"] = True
        if STOP["child"] is not None:
            STOP["child"].terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log(root, f"runner started on {root}")
    seen, waiting = {}, False
    while not STOP["now"]:
        todo = ready_inputs(root / "inbox", seen)
        if not todo:
            if a.once and not any(f.suffix.lower() in (".cbz", ".zip") and f.is_file()
                                  for f in (root / "inbox").iterdir()):
                break
            time.sleep(3)
            continue
        used = gpu_used_mb()
        if used > GPU_BUSY_MB:
            if not waiting:
                log(root, f"waiting: another program holds {used} MB of VRAM")
                waiting = True
            time.sleep(30)
            continue
        waiting = False
        cbz = todo[0]
        try:
            # the sizes first: testzip() would unpack a ZIP bomb in full (slowly, in small pieces)
            ok = zipfile.is_zipfile(cbz) and check_inputs([cbz]) is None and zipfile.ZipFile(cbz).testzip() is None
        except InputRefused as e:
            log(root, f"an inbox file was refused ({e}); moved to failed/")
            move_aside(cbz, root / "failed")
            continue
        except (OSError, zipfile.BadZipFile):
            ok = False
        if not ok:
            log(root, "an inbox file is not a readable CBZ/ZIP; moved to failed/")
            move_aside(cbz, root / "failed")
            continue
        try:
            # an s-translator command may be translating right now
            with GpuLock(lambda m: log(root, m), stopped=lambda: STOP["now"]):
                run_job(root, cbz)
        except Stopped:
            break
        except Exception as e:  # the runner keeps going; the job is tried again on the next pass
            log(root, f"runner error {type(e).__name__}: {e}")
            time.sleep(30)
    log(root, "runner stopped")


if __name__ == "__main__":
    main(sys.argv[1:])
