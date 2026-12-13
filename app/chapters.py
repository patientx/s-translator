"""A front end's chapters and pages, without a toolkit (standard library only): a chapter in the list, its settings,
the command that translates it and what the command says while it runs (Chapter); its pages as far as they have
come (Page), read from the job folder as the pipeline leaves it (job_pages) or, without a job, from the input and
the .en.cbz (input_pages). Shared by the desktop app (gui_*.py) and the web app (web.py)."""
import fcntl
import json
import os
import re
import time
import zipfile
import zlib
from pathlib import Path

import cli  # (standard library only at import time, as pipeline.py and runner.py are)
from pipeline import natural

ROOT = Path(__file__).resolve().parent
LANG_NAMES = {"en": "English", "tr": "Turkish"}  # the languages a chapter can be translated into (cli.LANGS)
DEFAULT_OPTS = {"mode": "fast", "flux_steps": 4, "lang": "en", "offline": False, "think": False, "about": "", "names": "",
                "out_dir": "", "private": True, "discard": False}
QUEUED, RUNNING, STOPPING, STOPPED, DONE, EXISTS, FAILED, REFUSED = (
    "queued", "running", "stopping", "stopped", "done", "exists", "failed", "refused")
STATE_TEXT = {QUEUED: "Waiting", RUNNING: "Translating", STOPPING: "Stopping…", STOPPED: "Stopped", DONE: "Done",
              EXISTS: "Already translated", FAILED: "Failed", REFUSED: "Refused"}
# a state's badge: (the kind of colour, the mark before its text)
BADGE = {QUEUED: ("idle", "○"), RUNNING: ("run", "●"), STOPPING: ("warn", "●"), STOPPED: ("warn", "●"),
         DONE: ("good", "✓"), EXISTS: ("good", "✓"), FAILED: ("bad", "●"), REFUSED: ("bad", "●")}
PHASE_TEXT = {"starting": "Loading the models", "reading": "Reading", "reading Korean/Chinese": "Reading Korean/Chinese",
              "erasing": "Erasing", "reading and erasing": "Reading and erasing", "translating": "Translating",
              "starting the local translator": "Starting the local translator", "lettering": "Lettering",
              "shortening": "Shortening lines that don't fit", "lettering again": "Lettering again",
              "writing": "Writing the CBZ", "done": "Finishing"}
STEPS = ("Read", "Erase", "Translate", "Letter")  # a chapter's progress (Chapter.counts: pages, then these)
STAGES = ("original", "erased", "translated")  # a page's versions, oldest first
STAGE_TEXT = {"original": "Original", "erased": "Erased", "translated": "Translated"}
WORKING = {"read": "reading…", "erase": "erasing…", "translate": "translating…"}  # a lane's step on a page
# what reading a CBZ someone else made can raise: damaged (BadZipFile, zlib.error, EOFError), an encrypted entry
# (RuntimeError), a compression zipfile can't read (NotImplementedError), a missing entry (KeyError)
ZIP_ERRORS = (OSError, EOFError, KeyError, ValueError, RuntimeError, NotImplementedError, zipfile.BadZipFile,
              zlib.error)
KEEP_LOG = 300  # lines of the command's messages kept per chapter


def chips(o):
    """A chapter's settings as the short labels on its row."""
    return ([("Quality, 3 steps" if o["flux_steps"] == 3 else "Quality") if o["mode"] == "quality" else "Fast",
             "Hy-MT2 offline" if o["offline"] else "DeepSeek, thinking" if o["think"] else "DeepSeek"]
            + [f"→ {LANG_NAMES[o['lang']]}"] * (o["lang"] != "en")
            + ["About the series"] * bool(o["about"]) + ["Names glossary"] * bool(o["names"])
            + ["Private"] * bool(o["private"]) + ["Job deleted when done"] * bool(o["discard"]))


def deepseek_key():
    """Whether DeepSeek has its key: DEEPSEEK_API_KEY in the environment or the repo's .env, as translate.load_env()
    reads it. Only whether it is there: the value is never read into anything shown."""
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return True
    try:
        lines = (ROOT.parent / ".env").read_text(errors="replace").splitlines()
    except OSError:
        return False
    for line in lines:
        k, _, v = line.strip().partition("=")
        if k.strip().removeprefix("export ").strip() == "DEEPSEEK_API_KEY" and v.strip().strip("'\""):
            return True
    return False


def glossary_problem(text):
    """None if the names glossary at this path can be used (or none is given), else what is wrong with it."""
    if not text.strip():
        return None
    p = Path(text.strip()).expanduser()
    try:
        if not isinstance(json.loads(p.read_text()), dict):
            return "not a JSON object {\"source name\": \"English name\"}"
    except OSError as e:
        return e.strerror or str(e)
    except ValueError as e:
        return f"not valid JSON ({e})"
    return None


def tilde(path):
    """A path as shown: the home folder as ~."""
    home, p = str(Path.home()), str(path)
    return "~" + p[len(home):] if p == home or p.startswith(home + "/") else p


def time_left(s):
    return "less than a minute left" if s < 45 else f"about {max(1, round(s / 60))} min left"


class Page:
    """One page as far as it has come: its versions {stage: (path, zip member or None, stamp)} and what a lane is
    doing to it now (WORKING), if anything."""
    def __init__(self, number, name, versions, working=None, rewriting=False, stem=None):
        self.number, self.name, self.versions, self.working, self.stem = number, name, versions, working, stem
        self.rewriting = rewriting  # its lettered page is being written (again): not settled yet

    @property
    def newest(self):
        return next((s for s in reversed(STAGES) if s in self.versions), None)


def stamp(path):
    """(mtime, size) of a file, or None: a version's identity, so a page written again is loaded again."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def job_pages(job, running=True, settle=0.4):
    """A job folder's pages as the pipeline leaves them, or None before its job.json exists: the page as read
    (pages/), erased (erase/<stem>.ours.png, once the page's erase mark is written: its files are on disk then) and
    lettered (final/, once the file has been still for `settle` seconds: lettering writes it in place), and, while
    the job runs, the page each lane is on (progress/_current.<lane>; a stopped or killed job leaves these behind
    for --resume, so they mean nothing then)."""
    try:
        meta = json.loads((job / "job.json").read_text())
    except (OSError, ValueError):
        return None
    prog = job / "progress"
    try:
        marks = set(os.listdir(prog))
    except OSError:
        marks = set()
    try:
        final = {f.rsplit(".", 1)[0]: f for f in os.listdir(job / "final") if ".tmp." not in f}
    except OSError:
        final = {}
    working = {}
    for lane in ("gpu", "net") if running else ():
        try:
            step, stem = (prog / f"_current.{lane}").read_text().split(" ", 1)
        except (OSError, ValueError):
            continue
        working[stem.strip()] = WORKING.get(step)
    now, out = time.time_ns(), []
    for i, p in enumerate(meta.get("pages", []), 1):
        stem, v, rewriting = p["stem"], {}, False
        for stage, path, ready in (
                ("original", job / "pages" / p.get("file", f"{stem}{p.get('ext', '')}"), True),
                ("erased", job / "erase" / f"{stem}.ours.png", f"{stem}.erase" in marks),
                ("translated", job / "final" / final.get(stem, "-"), stem in final)):
            st = stamp(path) if ready else None
            if st and (stage != "translated" or now - st[0] >= settle * 1e9):
                v[stage] = (str(path), None, st)
            elif st:
                rewriting = True
        out.append(Page(i, p.get("name", ""), v, working.get(stem), rewriting, stem))
    return out


def carry(before, pages):
    """A lettered page being written again ("lettering again") keeps showing its last lettered version until the
    new one has settled, instead of falling back to the erased page for a moment."""
    if before is None or pages is None or len(before) != len(pages):
        return pages
    for old, new in zip(before, pages):
        if new.rewriting and "translated" not in new.versions and "translated" in old.versions:
            new.versions["translated"] = old.versions["translated"]
    return pages


def input_pages(paths, out):
    """A chapter's pages before its job exists, or after it is gone: the input's pages in the pipeline's order
    (pipeline.unpack()), each with its page from the .en.cbz when there is one."""
    found = []
    for inp in map(Path, paths):
        if inp.is_dir():
            found += [(str(f.relative_to(inp)), (str(f), None)) for f in inp.rglob("*")
                      if f.is_file() and f.suffix.lower() in cli.IMAGE_EXT]
        elif inp.suffix.lower() in (".cbz", ".zip"):
            try:
                with zipfile.ZipFile(inp) as z:
                    found += [(n, (str(inp), n)) for n in z.namelist() if not n.endswith("/")
                              and "__MACOSX" not in n and Path(n).suffix.lower() in cli.IMAGE_EXT]
            except ZIP_ERRORS:
                pass
        elif inp.is_file():
            found.append((inp.name, (str(inp), None)))
    done, done_st = {}, stamp(out)
    if done_st:
        try:
            with zipfile.ZipFile(out) as z:
                done = {str(Path(n).with_suffix("")): n for n in z.namelist() if Path(n).suffix.lower() in cli.IMAGE_EXT}
        except ZIP_ERRORS:
            pass
    pages = []
    for i, (name, (path, member)) in enumerate(sorted(found, key=lambda x: natural(x[0])), 1):
        v = {"original": (path, member, stamp(path))}
        if (k := str(Path(name).with_suffix(""))) in done:
            v["translated"] = (str(out), done[k], done_st)
        pages.append(Page(i, name, v))
    return pages


class Chapter:
    """One chapter in the list: what cli.scan() made of the inputs, the settings it gets, and where it stands."""
    SAVED = ("label", "paths", "stem", "folder", "opts", "state", "force", "note", "frac", "kept", "fixes", "log",
             "counts")

    def __init__(self, label, paths, stem, folder, opts, state=QUEUED, force=False, note="", frac=0.0, kept=0,
                 fixes=0, log=None, counts=None):
        self.label, self.paths, self.stem, self.folder = label, [str(p) for p in paths], stem, str(folder)
        self.opts = {**DEFAULT_OPTS, **opts}
        self.state, self.force, self.note, self.frac, self.kept, self.fixes = state, force, note, frac, kept, fixes
        self.counts = counts  # its last run's progress: [pages, read, erased, translated, lettered] (STEPS)
        self.log = list(log or [])
        self.job = self.job_future = self.st = self.pace = self.left = None
        self.job_failed = 0.0  # when finding its job folder last failed (the input missing or unreadable)
        self.scan = self.inputs_seen = None  # the last page scan (time, pages); the input's (time, key, pages)
        self.started, self.run = 0.0, {}

    @property
    def out(self):
        return cli.output_path(self.stem, Path(self.folder), out_dir=self.opts["out_dir"] or None,
                               lang=self.opts["lang"])

    def to_json(self):
        return {k: getattr(self, k) for k in self.SAVED} | {"log": self.log[-KEEP_LOG:]}

    @classmethod
    def from_json(cls, d):
        return cls(**{k: d[k] for k in cls.SAVED if k in d})

    def command(self, jobs):
        """The s-translator command for this chapter (option values as --opt=VALUE: a value may start with -)."""
        o = self.opts
        cmd = [str(cli.PY), "-I", str(ROOT / "cli.py"), *self.paths, f"--out={self.out}", f"--jobs-dir={jobs}"]
        cmd += ["--quality"] if o["mode"] == "quality" else []
        cmd += ["--flux-steps=3"] if o["mode"] == "quality" and o["flux_steps"] == 3 else []
        cmd += [f"--lang={o['lang']}"] if o["lang"] != "en" else []
        cmd += ["--offline"] if o["offline"] else ["--think"] if o["think"] else []
        cmd += [f"--about={o['about']}"] if o["about"] else []
        cmd += [f"--names={o['names']}"] if o["names"] else []
        cmd += ["--private"] if o["private"] else []
        cmd += ["--discard-job"] if o["discard"] else []
        cmd += ["--force"] if self.force else []
        return cmd

    # --- a run of the command, as its front end follows it
    def begin(self):
        """The command starts for this chapter: what the last run left is forgotten."""
        self.state, self.started, self.st, self.pace, self.left, self.frac = RUNNING, time.time(), None, None, None, 0.0
        self.counts = None
        self.note, self.run = "", {"kept_lines": [], "error_lines": []}
        self.job, self.job_future, self.scan = None, None, None

    def heard(self, line):
        """One message of the command (cli.py's say() lines; on stderr, a usage error): kept in the chapter's log,
        and what it says about the run in self.run."""
        self.log.append(line)
        del self.log[:-KEEP_LOG]
        s, run = line.strip(), self.run
        if s.startswith("waiting:"):
            run["waiting"] = s
        elif s.startswith("done:"):
            run["done"] = s
        elif s.startswith("REFUSED:"):
            run["refused"] = s.removeprefix("REFUSED:").strip().removesuffix("Nothing was translated.").strip(" .")
        elif s.startswith("FAILED"):
            m = re.match(r"FAILED \(pipeline exit (-?\d+)\)", s)
            run["failed"] = f"The pipeline stopped with an error (exit {m.group(1)})" if m else s
        elif s.startswith("skipped "):
            run["skipped"] = s
        elif re.match(r"page \d+: kept untranslated", s):
            run["kept_lines"].append(s)
        elif s.startswith("s-translator:") or s.startswith("usage:") or "error:" in s:
            run.setdefault("error", s.removeprefix("s-translator:").strip().rstrip(":"))
        elif "error" in run and line.startswith("  ") and "error_lines" in run:  # the list under "nothing was started"
            run["error_lines"].append(s)

    def progress(self, st):
        """One reading of this run's status.json (cli.read_status): the share done, the time left, the steps."""
        if self.st is None or st["t0"] != self.st["t0"]:  # (the command starts the pipeline over on exit 3)
            self.pace = cli.Pace(self.opts["mode"], self.opts["offline"], self.opts["think"])
        self.frac, self.left = self.pace.update(st)
        self.st = st
        self.counts = [st[k] for k in ("pages", "read", "erase", "translate", "lettered")]

    def ended(self, code, crashed=False, stopped=False):
        """The command has ended (its exit code; crashed: killed, or it never started; stopped: Stop was pressed):
        the chapter's state and the note under its name, from what the command said."""
        run = self.run
        if not crashed and code in (0, 1) and run.get("done") and self.out.exists():
            m = re.search(r"\((\d+) pages?, ([\d.]+) min(?:, (\d+) kept untranslated)?\)", run["done"])
            pages, mins, kept = (m.group(1), m.group(2), int(m.group(3) or 0)) if m else ("?", "?", 0)
            which = [re.sub(r"^page (\d+): kept untranslated \((.*)\)$", r"page \1 (\2)", ln)
                     for ln in run["kept_lines"]]
            self.note = f"{pages} page{'' if pages == '1' else 's'} in {mins} min, finished at " \
                        f"{time.strftime('%H:%M')}" + (
                f"; {kept} page{'s' if kept > 1 else ''} kept untranslated: " + ", ".join(which) if kept else "")
            self.state, self.force, self.frac, self.kept = DONE, False, 1.0, kept
        elif not crashed and code == 0 and run.get("skipped") and self.out.exists():
            self.state, self.note = EXISTS, ""
        elif not crashed and code == 2 and run.get("refused"):
            self.state, self.note = REFUSED, f"Refused: {run['refused']}. Nothing was translated."
        elif stopped or (not crashed and code == 130):
            self.state, self.note = STOPPED, "Resume continues where it stopped."  # (how far: the row's meter)
        else:
            if run.get("failed"):
                why = run["failed"]
            elif run.get("error"):
                why = run["error"][0].upper() + run["error"][1:] + (": " + "; ".join(run["error_lines"])
                                                                    if run["error_lines"] else "")
            else:
                why = f"The command ended with exit {code}" if not crashed else "The command was killed"
            self.state, self.note = FAILED, f"{why}. Try again continues where it stopped; Messages shows the details."

    def detail(self, active):
        """The line under the chapter's name: what it is doing, or how it ended (active: the list is being worked
        through)."""
        if self.state in (RUNNING, STOPPING):
            el = cli.fmt_min(time.time() - self.started)
            if self.st is None:
                w = self.run.get("waiting")
                return (w[0].upper() + w[1:] if w else "Starting") + f" · {el}"
            st = self.st
            if st["phase"] == "starting":
                return f"Loading the models · {el}"
            t = PHASE_TEXT.get(st["phase"], st["phase"])  # (the steps' counts: the row's meter)
            t += f" · {st['failed']} failed" if st["failed"] else ""
            t += f" · {el}"
            if self.left is not None and self.state == RUNNING and st["phase"] != "done":
                t += f" · {time_left(self.left)}"
            return t
        if self.state == QUEUED:
            return ("Waits for its turn" if active else "Press Translate to start") + \
                (" · translates again, reusing the pages read and erased if its job is kept" if self.force else "")
        if self.state in (DONE, EXISTS) and not self.out.exists():
            return "The translation was moved or deleted; Translate again makes it again"
        fixes = f" · {self.fixes} fix{'es' if self.fixes > 1 else ''} of yours" if self.fixes else ""
        if self.state == EXISTS:
            return (self.note or "Its translation is already there") + fixes
        return self.note + (fixes if self.state == DONE else "")

    def badge(self):
        """(the kind of colour, the mark, the text) of the state badge beside the chapter's name."""
        (kind, mark), text = BADGE[self.state], STATE_TEXT[self.state]
        if (self.state == RUNNING and self.st is not None) or (self.state == STOPPED and self.frac > 0):
            text += f" · {int(100 * min(1.0, self.frac))}%"
        elif self.state == DONE and self.kept:
            kind, mark = "warn", "●"
            text = f"Done · {self.kept} page{'s' if self.kept > 1 else ''} kept untranslated"
        return kind, mark, text


def job_busy(job):
    """Whether a pipeline run (or a re-letter) holds the job's lock (<job>.lock) right now."""
    try:
        with open(job.with_name(job.name + ".lock"), "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return True
            fcntl.flock(f, fcntl.LOCK_UN)
            return False
    except OSError:
        return False
