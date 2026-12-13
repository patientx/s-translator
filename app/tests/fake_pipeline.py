"""A stand-in for pipeline.py without models or the GPU, for the desktop app's test (tests/gui_test.py), which runs
the real cli.py with S_TRANSLATOR_PIPELINE pointing here. The same arguments and job folder as the pipeline:
job.json, the pages (pages/), "erased" pages (erase/<stem>.ours.png: greyed), "lettered" pages (final/: stamped
EN), progress marks and the lanes' current pages (pipeline.Progress), status.json (pipeline.Status), timing.json,
progress/_complete and the output CBZ, at a made-up pace. A stop (SIGTERM) kills it as it kills the pipeline;
--resume continues from the marks, and other translation settings or --retranslate keep the pages read and erased.

FAKE_S: seconds per page and step (default 0.15; erasing in quality mode takes 3x). FAKE_FAIL=N: page N fails at
erasing (kept untranslated, exit 1). FAKE_REFUSE=1: the input is refused (exit 5). FAKE_CRASH=N: the job dies with
exit N after the first page is read (a crash: cli.py says FAILED)."""
import argparse
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP))
from pipeline import (IMAGE_EXT, IMAGE_OPTS, Progress, Status, durable_write, forget_translation,  # noqa: E402
                      natural, sha256_of)


def pages_of(inputs):
    """[(name in the CBZ, a function returning its bytes)] in page order."""
    out = []
    for inp in map(Path, inputs):
        if inp.is_dir():
            for f in sorted((f for f in inp.iterdir() if f.suffix.lower() in IMAGE_EXT), key=lambda f: natural(f.name)):
                out.append((f.name, f.read_bytes))
        elif inp.suffix.lower() in (".cbz", ".zip"):
            z = zipfile.ZipFile(inp)
            for n in sorted((n for n in z.namelist() if Path(n).suffix.lower() in IMAGE_EXT), key=natural):
                out.append((n, lambda n=n, z=z: z.read(n)))
        else:
            out.append((inp.name, inp.read_bytes))
    return out


def final_path(job, p):
    return job / "final" / f"{p['stem']}{p['ext'] if p['ext'] in ('.jpg', '.jpeg', '.png') else '.png'}"


def grey(src, dst):
    """A stand-in for erasing: the page greyed (so the app's pages show a change)."""
    from PIL import Image, ImageOps
    im = ImageOps.grayscale(Image.open(src).convert("RGB"))
    im.point(lambda v: 128 + v // 2).convert("RGB").save(dst)


def stamp_en(src, dst):
    """A stand-in for lettering: the erased page with an "EN" banner."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.open(src).convert("RGB")
    d = ImageDraw.Draw(im)
    h = max(24, im.height // 12)
    d.rectangle((0, 0, im.width, h), fill=(39, 174, 96))
    try:
        font = ImageFont.load_default(size=int(h * 0.7))
    except TypeError:
        font = ImageFont.load_default()
    d.text((h // 3, h // 8), "EN (stand-in)", fill="white", font=font)
    im.save(dst, quality=90) if dst.suffix.lower() in (".jpg", ".jpeg") else im.save(dst)


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--job", required=True)
    ap.add_argument("--mode", choices=["fast", "quality"], default="fast")
    ap.add_argument("--flux-steps", type=int, choices=[3, 4], default=4)
    ap.add_argument("--translator", default="deepseek")
    ap.add_argument("--about", default="")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--names")
    ap.add_argument("--workers")
    ap.add_argument("--vram")
    for flag in ("--private", "--think", "--resume", "--retranslate"):
        ap.add_argument(flag, action="store_true")
    a = ap.parse_args(argv)
    job, out = Path(a.job), Path(a.out)
    opts = {"art": {"fast": "lama", "quality": "flux"}[a.mode],
            "flux_steps": a.flux_steps if a.mode == "quality" else None, "private": a.private,
            "translator": a.translator, "think": a.think, "about": a.about,
            "names": sha256_of([a.names]) if a.names else None,
            "lang": a.lang, "keep_latin": a.lang == "en"}
    sha = sha256_of(a.inputs)
    meta = None
    if a.resume and (job / "job.json").exists():
        meta = json.loads((job / "job.json").read_text())
        if meta["sha256"] != sha or any(meta["options"].get(k) != opts[k] for k in IMAGE_OPTS):
            print(f"{job} holds a job for another input, eraser, --flux-steps or --private setting", file=sys.stderr)
            sys.exit(3)
    if meta is None:
        if job.exists():
            shutil.rmtree(job)
        job.mkdir(parents=True)
        (job / ".pipeline-job").touch()
        if os.environ.get("FAKE_REFUSE"):
            print("INPUT REFUSED: the archive has 9999 files (limit 3000)", flush=True)
            sys.exit(5)
        pages = []
        (job / "pages").mkdir()
        for i, (n, data) in enumerate(pages_of(a.inputs), 1):
            ext = Path(n).suffix.lower()
            pages.append({"stem": f"p{i:03d}", "name": n, "ext": ext, "file": f"p{i:03d}{ext}"})
            (job / "pages" / pages[-1]["file"]).write_bytes(data())
        durable_write(job / "job.json", json.dumps({"sha256": sha, "options": opts, "pages": pages}))
    prog = Progress(job)
    if meta is not None:
        pages = meta["pages"]
        if a.retranslate or any(meta["options"].get(k) != v for k, v in opts.items()):
            print(f"translating again: the {forget_translation(job, prog)} pages read and erased are kept", flush=True)
            meta["options"] = opts
            durable_write(job / "job.json", json.dumps(meta))
        print(f"resuming: {sum(prog.done(p['stem'], 'read') for p in pages)}/{len(pages)} read", flush=True)
    n, s, fail = len(pages), float(os.environ.get("FAKE_S", 0.15)), int(os.environ.get("FAKE_FAIL", 0))
    failed = {}
    status = Status(job, prog, n, failed)
    t0 = time.time()
    status.set("reading and erasing")
    (job / "erase").mkdir(exist_ok=True)
    (job / "final").mkdir(exist_ok=True)
    for i, p in enumerate(pages, 1):
        if not prog.done(p["stem"], "read"):
            prog.enter("gpu", p["stem"], "read")
            time.sleep(s)
            prog.mark(p["stem"], "read")
            if os.environ.get("FAKE_CRASH"):
                print("Traceback (most recent call last): a made-up crash", flush=True)
                sys.exit(int(os.environ["FAKE_CRASH"]))
        if not prog.done(p["stem"], "erase"):
            prog.enter("gpu", p["stem"], "erase")
            time.sleep(s * (3 if a.mode == "quality" else 1))
            if i == fail:
                failed[p["stem"]] = "erase: RuntimeError"
                continue
            grey(job / "pages" / p["file"], job / "erase" / f"{p['stem']}.ours.png")
            prog.mark(p["stem"], "erase")
    prog.leave("gpu")
    status.set("translating")
    for p in pages:
        if p["stem"] not in failed and not prog.done(p["stem"], "translate"):
            prog.enter("net", p["stem"], "translate")
            time.sleep(s / 3)
            prog.mark(p["stem"], "translate")
    prog.leave("net")
    status.set("lettering")
    for p in pages:
        if p["stem"] not in failed:
            time.sleep(s / 3)
            stamp_en(job / "erase" / f"{p['stem']}.ours.png", final_path(job, p))
            status.lettered.add(p["stem"])
    status.set("writing")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    with zipfile.ZipFile(tmp, "w") as z:
        for p in pages:  # as the pipeline does: the lettered page, or the page as it was
            f = final_path(job, p)
            if p["stem"] not in failed and f.exists():
                z.write(f, str(Path(p["name"]).with_suffix(f.suffix)))
            else:
                z.write(job / "pages" / p["file"], p["name"])
    os.replace(tmp, out)
    total = time.time() - t0
    summary = {"pages": n, "failed": failed, "kept_untranslated": len(failed), "total_s": round(total, 1),
               "output": str(out)}
    durable_write(job / "timing.json", json.dumps({"summary": summary, "spans": []}))
    durable_write(prog.d / "_complete", str(out))
    status.close()
    print(f"{n} pages in {total:.1f} s; {len(failed)} failed; wrote {out}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
