"""s-translator's web app: the chapter list, its settings, every chapter's progress and pages, the page viewer and
Edit text in a browser, made for a phone on the home network. It is off unless it is started, and other devices
reach it only with --lan.

Like the desktop app it is a front end over the s-translator command (cli.py): one cli.py process per chapter, one
at a time from its own list (~/s-translator-jobs/web/web.json), with the command's job folders
(~/s-translator-jobs/cli) and GPU lock, so the web app, the desktop app, the command and the runner take turns on
the GPU. Stop = SIGTERM to the command, Resume = the same command again; after a crash or a reboot unfinished
chapters come back stopped, and nothing starts on its own.

Chapters come from the browser (uploaded to ~/s-translator-jobs/web/uploads; the translation is read or downloaded
in the browser, and both go when the chapter is removed from the list) or from folders of this PC named with
--browse (the translation lands next to the chapter, as with the command; nothing of those is ever deleted).

Every browser gives the access code once (shown when the app starts; kept in access.json, mode 600, with the
browsers that gave it). Nothing but the app's own page is served without it. Plain HTTP: for the home network,
not for the internet. No request is logged; an error's traceback goes to web-errors.log (it can hold file names:
for the owner's media treat it like private.log).

Standard library only, plus Pillow from the venv for the pages as pictures.

usage: s-translator-web [--lan] [--port N] [--browse DIR ...] [--new-code]
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import hmac
import http.cookies
import http.server
import io
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
import urllib.parse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import cli  # noqa: E402
import edits  # noqa: E402
import qr  # noqa: E402
from chapters import (DEFAULT_OPTS, DONE, EXISTS, FAILED, LANG_NAMES, QUEUED, REFUSED, RUNNING, STAGES, STATE_TEXT,  # noqa: E402
                      STOPPED, STOPPING, ZIP_ERRORS, Chapter, carry, chips, deepseek_key, glossary_problem,
                      input_pages, job_busy, job_pages, stamp, tilde)
from pipeline import LIMITS, natural  # noqa: E402

HOME = Path.home() / "s-translator-jobs" / "web"
STATIC = ROOT / "web"
PORT = 8765
COOKIE = "s_translator"
STOP_KILL_S = 90   # the command waits up to 30 s for the pipeline after a stop; after this long it is killed
JOB_RETRY_S = 10   # a chapter whose job folder couldn't be found (input unreadable) is looked at again after this
SPARE_DISK = 2 * 2**30  # an upload is refused when it would leave less than this free
THUMB, COVER = (240, 340), (120, 170)  # a page in the Pages grid and a chapter's cover (twice their size on screen)
VIEW_WIDTHS = (800, 1200, 1600, 2400)  # the page viewer's pictures: the width the browser asks for
MAX_NAMES = 2000   # entries in a names glossary made in the browser
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
         ".jpeg": "image/jpeg", ".webp": "image/webp", ".bmp": "image/bmp",
         ".webmanifest": "application/manifest+json"}


class Refused(Exception):
    """A request that can't be done; its text is for the person at the browser."""
    def __init__(self, msg, code=409):
        super().__init__(msg)
        self.code = code


def write_whole(path, text, mode=0o644):
    """Written whole or not at all."""
    tmp = path.with_name(path.name + ".tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode), "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def plain(text, limit=500):
    """Text from a browser as one clean line: no control characters, and nothing that isn't text (a lone surrogate
    can't be saved, sent back or handed to a command)."""
    text = str(text).encode("utf-8", "ignore").decode()
    return " ".join("".join(c if c.isprintable() else " " for c in text).split())[:limit]


def safe_name(name, fallback="file"):
    """A file name from a browser as a plain name for this PC: no folders, no control characters, not hidden (no
    dots or spaces in front), not too long (its extension kept, when it is one)."""
    name = plain(unicodedata.normalize("NFC", str(name)).replace("\\", "/").rsplit("/", 1)[-1], 10**6)
    name = re.sub(r"^[\s.]+", "", name)
    stem, ext = os.path.splitext(name)
    if len(ext.encode()) > 16:
        stem, ext = name, ""
    while len((stem + ext).encode()) > 180 and stem:
        stem = stem[:-1]
    return (stem + ext) if stem else fallback + ext


class Access:
    """Who may use the web app: the access code (made once, kept until --new-code) and the browsers that gave it
    (a random cookie each, kept as its SHA-256). After FREE wrong codes in a row the next try has to wait, twice
    as long each time: a code can't be guessed by trying."""
    ALPHABET = "ABCDEFGHJKMNPQRSTVWXYZ23456789"  # no I, L, O, U, 0 or 1: nothing to misread
    FREE, WAIT_S, WAIT_MAX, KEEP = 5, 30, 3600, 40

    def __init__(self, file, new=False):
        self.file, self.lock, self.fails, self.until = Path(file), threading.Lock(), 0, 0.0
        try:
            data = json.loads(self.file.read_text())
            self.code, self.sessions = str(data["code"]), dict(data["sessions"])
        except (OSError, ValueError, KeyError, TypeError):
            new = True
        if new:
            self.code, self.sessions = "".join(secrets.choice(self.ALPHABET) for _ in range(8)), {}
            self.save()

    @property
    def shown(self):
        return f"{self.code[:4]}-{self.code[4:]}"

    def save(self):
        write_whole(self.file, json.dumps({"code": self.code, "sessions": self.sessions}), 0o600)

    @staticmethod
    def digest(token):
        return hashlib.sha256(token.encode()).hexdigest()

    def login(self, text):
        """(a new browser's token, 0) for the right code, else (None, seconds until the next try is looked at)."""
        with self.lock:
            now = time.time()
            if now < self.until:
                return None, int(self.until - now) + 1
            typed = re.sub(r"[^A-Z0-9]", "", str(text).upper())
            if hmac.compare_digest(typed.encode(), self.code.encode()):
                self.fails, token = 0, secrets.token_urlsafe(32)
                self.sessions[self.digest(token)] = int(now)
                for old in sorted(self.sessions, key=self.sessions.get)[:-self.KEEP]:
                    del self.sessions[old]
                self.save()
                return token, 0
            self.fails += 1
            if self.fails >= self.FREE:
                self.until = now + min(self.WAIT_MAX, self.WAIT_S * 2 ** (self.fails - self.FREE))
            return None, max(0, int(self.until - now))

    def knows(self, token):
        with self.lock:
            return bool(token) and self.digest(token) in self.sessions

    def forget(self, token):
        with self.lock:
            if self.sessions.pop(self.digest(token or ""), None) is not None:
                self.save()


class Pictures:
    """Page versions as JPEGs sized for a browser (thumbnails, covers, the viewer's pages), made when asked for and
    kept in memory by version, the least used going first when they pass `room` bytes."""
    def __init__(self, room=192 * 2**20):
        self.room, self.used, self.kept = room, 0, {}  # {(version, box): JPEG bytes}, the least used first
        self.lock, self.slots = threading.Lock(), threading.BoundedSemaphore(3)  # (three decoded pages at most)

    @staticmethod
    def data(src):
        """A page version's file as bytes, or None when it can't be read or is over the pipeline's size limit (an
        input the pipeline hasn't checked yet)."""
        path, member, _ = src
        try:
            if member is None:
                return Path(path).read_bytes() if os.path.getsize(path) <= LIMITS["file_mb"] * 2**20 else None
            with zipfile.ZipFile(path) as z:
                return z.read(member) if z.getinfo(member).file_size <= LIMITS["file_mb"] * 2**20 else None
        except ZIP_ERRORS:
            return None

    def open(self, src):
        from PIL import Image
        data = self.data(src)
        if data is None:
            return None
        try:
            im = Image.open(io.BytesIO(data))
            return im if im.width * im.height <= LIMITS["page_mp"] * 1e6 else None
        except Exception:  # (a file that is no picture: Pillow raises many kinds)
            return None

    def size(self, src):
        """(width, height) of a page version as a viewer shows it, or None."""
        im = self.open(src)
        if im is None:
            return None
        turned = im.getexif().get(0x0112, 1) in (5, 6, 7, 8)
        return [im.height, im.width] if turned else [im.width, im.height]

    def jpeg(self, src, box, quality=82):
        """The version scaled to fit box (never enlarged) as JPEG bytes, or None when it can't be read (yet)."""
        key = (src, box)
        with self.lock:
            if key in self.kept:
                self.kept[key] = self.kept.pop(key)
                return self.kept[key]
        with self.slots:
            out = self.make(src, box, quality)
        if out is not None:
            with self.lock:
                if key not in self.kept:
                    self.kept[key] = out
                    self.used += len(out)
                    while self.used > self.room and len(self.kept) > 1:
                        self.used -= len(self.kept.pop(next(iter(self.kept))))
        return out

    def make(self, src, box, quality):
        from PIL import Image, ImageOps
        im = self.open(src)
        if im is None:
            return None
        try:
            im.draft("RGB", box)  # (a JPEG is decoded small at once)
            im = ImageOps.exif_transpose(im)
            if im.mode.startswith("I;16"):  # deep greys, as pipeline.normalized() shows them
                im = im.convert("F").point(lambda v: v / 257.0).convert("L")
            elif im.mode in ("I", "F"):
                im = im.convert("F")
                lo, hi = im.getextrema()
                scale = 255.0 / (hi - lo) if hi > lo else 0.0
                im = im.point(lambda v: v * scale - lo * scale).convert("L")
            if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
                im = im.convert("RGBA")  # transparency on white, the paper
                im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            im.thumbnail(box, Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=quality)
            return buf.getvalue()
        except Exception:  # (a damaged picture: Pillow raises many kinds)
            return None


class WebChapter(Chapter):
    """A chapter in the web app's list: its id in addresses, and the folder its files were uploaded to (they are
    deleted with it), if they were."""
    SAVED = Chapter.SAVED + ("id", "upload")

    def __init__(self, *a, id=None, upload="", **k):
        super().__init__(*a, **k)
        self.id, self.upload = id or secrets.token_hex(5), upload
        self.cover = None  # its first page, (path, zip member, stamp), once looked for; (): it has none


class Library:
    """The web app's list of chapters and the one cli.py process that works through it: the desktop app's main
    window (gui_window.Main) without the window. Every method that reads or changes the list holds self.lock;
    the command's output is read by its own thread (run), its progress by the ticker."""
    def __init__(self, home, jobs, roots=()):
        self.home, self.jobs = Path(home).expanduser().resolve(), Path(jobs).expanduser().resolve()
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        for d in ("uploads", "glossaries"):
            (self.home / d).mkdir(parents=True, exist_ok=True)
        # (resolved, as cli.scan() resolves a chapter's paths: what is compared with them has to be too)
        self.uploads, self.own_names = (self.home / "uploads").resolve(), (self.home / "glossaries").resolve()
        self.state_file = self.home / "web.json"
        self.lock, self.helper_lock = threading.RLock(), threading.Lock()
        self.chapters, self.options, self.batches = [], dict(DEFAULT_OPTS), {}
        self.active = False      # the list is being worked through (Translate pressed, not stopped)
        self.current = self.proc = self.worker = None
        self.quitting, self.notice = False, ""
        self.key = (0.0, False)  # when DeepSeek's key was last looked for, and whether it was there
        # job folders' checksums, off the requests' threads: one worker for the chapters being looked at, and one
        # for the chapter being translated, so its progress never waits behind them
        self.pool = concurrent.futures.ThreadPoolExecutor(1)
        self.run_pool = concurrent.futures.ThreadPoolExecutor(1)
        self.load()
        threading.Thread(target=self.ticker, daemon=True).start()

    # --- kept between sessions
    def load(self):
        try:
            data = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            data = {}
        self.options = {**DEFAULT_OPTS, **{k: v for k, v in data.get("options", {}).items() if k in DEFAULT_OPTS}}
        if self.options.get("lang") not in LANG_NAMES:
            self.options["lang"] = "en"  # (a saved list from before --lang, or a hand-edited one)
        self.options["out_dir"] = ""
        for d in data.get("chapters", []):
            try:
                ch = WebChapter.from_json(d)
            except (TypeError, KeyError):
                continue
            if ch.state in (RUNNING, STOPPING):  # the app closed (or crashed) while it was being translated
                ch.state, ch.note = STOPPED, "Stopped when the web app closed. Resume continues where it stopped."
            self.chapters.append(ch)
        used = {Path(c.upload).name for c in self.chapters if c.upload}
        for d in self.uploads.iterdir():  # uploads no chapter was made of (the app closed first); by the folder's
            if d.name not in used:        # own name: a home that was moved keeps its chapters' uploads
                shutil.rmtree(d, ignore_errors=True) if d.is_dir() else d.unlink(missing_ok=True)
        self.follow_settings()
        self.save()

    def save(self):
        data = {"options": self.options, "chapters": [c.to_json() for c in self.chapters]}
        try:
            write_whole(self.state_file, json.dumps(data, indent=1))
        except OSError as e:
            self.notice = f"The list couldn't be saved: {e.strerror or e}"

    def by_id(self, cid):
        ch = next((c for c in self.chapters if c.id == cid), None)
        if ch is None:
            raise Refused("That chapter is no longer in the list", 404)
        return ch

    # --- the settings
    def has_key(self):
        if time.time() - self.key[0] > 5:
            self.key = (time.time(), deepseek_key())
        return self.key[1]

    def chapter_opts(self):
        """(the settings a chapter gets, None) or (None, what is wrong with them)."""
        o = dict(self.options)
        o["think"] = o["think"] and not o["offline"]
        o["flux_steps"] = o["flux_steps"] if o["mode"] == "quality" else 4
        if o["names"] and (bad := glossary_problem(o["names"])):
            return None, f"The names glossary can't be used: {bad}."
        return o, None

    def out_dir_for(self, folder, paths):
        """Where a chapter's translation goes: next to it (""); inside the folder, when the chapter is one of
        --browse's folders itself (next to it would be outside what the browser was given); in the web app's own
        folder when the place can't be written to."""
        own = next((r for r in self.roots if [str(r)] == [str(p) for p in paths]), None)
        there = own if own is not None else Path(folder)
        return (str(own) if own is not None else "") if os.access(there, os.W_OK) else str(self.home / "translated")

    def set_options(self, new):
        """The settings for new chapters, from the browser; they also go to every chapter not started yet."""
        o = dict(self.options)
        if new.get("mode") in ("fast", "quality"):
            o["mode"] = new["mode"]
        if new.get("flux_steps") in (3, 4):
            o["flux_steps"] = new["flux_steps"]
        if new.get("lang") in LANG_NAMES:
            o["lang"] = new["lang"]
        for k in ("offline", "think", "private", "discard"):
            if isinstance(new.get(k), bool):
                o[k] = new[k]
        if isinstance(new.get("about"), str):
            o["about"] = plain(new["about"])
        if "names" in new:
            o["names"] = str(self.glossary_file(new["names"])) if new["names"] else ""
        self.options = o
        self.follow_settings()
        self.save()

    def follow_settings(self):
        """The settings go to every chapter not started yet (waiting, or already translated before it was added, and
        never run here: launch() logs a start line), so what the settings show is what they run with; chapters that
        have run keep theirs (their job was made with them) until Use the current settings gives them these."""
        opts, wrong = self.chapter_opts()
        if wrong:
            return
        for ch in self.chapters:
            new = {**DEFAULT_OPTS, **opts, "out_dir": self.out_dir_for(ch.folder, ch.paths)}
            if ch.state not in (QUEUED, EXISTS) or ch.log or ch.opts == new:
                continue
            self.give_opts(ch, new)
            if not ch.force:
                ch.state = EXISTS if ch.out.exists() else QUEUED

    @staticmethod
    def give_opts(ch, opts):
        """The chapter takes these settings; other ones can give it another job folder (cli.job_dir: mode, FLUX's
        steps, private)."""
        if any(ch.opts[k] != opts[k] for k in ("mode", "flux_steps", "private")):
            ch.job, ch.job_future, ch.scan = None, None, None
        ch.opts = opts

    def apply(self, ch):
        """Use the current settings: for a chapter that has run (stopped or finished)."""
        opts, wrong = self.chapter_opts()
        if wrong:
            raise Refused(wrong)
        if ch.state in (RUNNING, STOPPING):
            raise Refused("It is being translated: stop it first")
        self.give_opts(ch, {**DEFAULT_OPTS, **opts, "out_dir": self.out_dir_for(ch.folder, ch.paths)})
        if ch.state in (DONE, EXISTS, REFUSED):
            ch.state, ch.force, ch.note = (EXISTS, False, "") if ch.out.exists() else (QUEUED, False, "")
        self.save()

    # --- names glossaries: the web app's own (made in the browser) and the examples in app/glossaries
    def glossaries(self):
        out = []
        for kind, d in (("own", self.own_names), ("app", ROOT / "glossaries")):
            for f in sorted(d.glob("*.json"), key=lambda f: natural(f.name)):
                out.append({"id": f"{kind}/{f.stem}", "name": f.stem, "own": kind == "own"})
        return out

    def glossary_file(self, gid):
        kind, _, name = str(gid).partition("/")
        d = {"own": self.own_names, "app": ROOT / "glossaries"}.get(kind)
        f = d / f"{name}.json" if d is not None and name == safe_name(name) and "/" not in name else None
        if f is None or not f.is_file():
            raise Refused("That glossary is gone", 404)
        return f

    def glossary_id(self, path):
        """A glossary file as the browser names it ("" for none; the path itself for a file from elsewhere)."""
        if not path:
            return ""
        p = Path(path)
        for kind, d in (("own", self.own_names), ("app", ROOT / "glossaries")):
            if p.parent == d and p.suffix == ".json":
                return f"{kind}/{p.stem}"
        return path

    def glossary(self, gid):
        f = self.glossary_file(gid)
        try:
            names = json.loads(f.read_text())
        except (OSError, ValueError):
            names = None
        if not isinstance(names, dict):
            raise Refused("That glossary can't be read")
        return {"id": gid, "name": f.stem, "own": f.parent == self.own_names,
                "names": {str(k): str(v) for k, v in names.items()}}

    def save_glossary(self, name, names):
        name = safe_name(str(name).removesuffix(".json"), "").strip()
        if not name or "/" in name:
            raise Refused("Give the glossary a name")
        if not isinstance(names, dict) or len(names) > MAX_NAMES or not all(
                isinstance(k, str) and isinstance(v, str) and plain(k) and plain(v) and len(k) + len(v) < 400
                for k, v in names.items()):
            raise Refused("A glossary is a list of names, each with its English (at most "
                          f"{MAX_NAMES}, none empty)")
        write_whole(self.own_names / f"{name}.json",
                    json.dumps({plain(k): plain(v) for k, v in names.items()}, ensure_ascii=False, indent=1))
        return f"own/{name}"

    def delete_glossary(self, gid):
        f = self.glossary_file(gid)
        if f.parent != self.own_names:
            raise Refused("The examples that come with s-translator stay")
        # chapters not started yet follow the settings, which let go of it; one that has run keeps its own
        using = [c.label for c in self.chapters if c.opts["names"] == str(f)
                 and (c.state not in (QUEUED, EXISTS) or c.log)]
        if using:
            raise Refused(f"Used by {', '.join(using[:3])}{'…' if len(using) > 3 else ''}, which "
                          f"{'has' if len(using) == 1 else 'have'} run with it: remove "
                          f"{'it' if len(using) == 1 else 'them'} from the list first, or give "
                          f"{'it' if len(using) == 1 else 'them'} the current settings")
        if self.options["names"] == str(f):
            self.options["names"] = ""
            self.follow_settings()
            self.save()
        f.unlink(missing_ok=True)

    # --- adding chapters
    def add_inputs(self, inputs, upload="", shown_from=None, browse_root=None):
        """Add chapters made of these inputs by cli.scan() (the command's rules); returns (how many were added,
        what there is to say). shown_from: a folder whose path is left out of what is said."""
        opts, wrong = self.chapter_opts()
        if wrong:
            return 0, [wrong]
        todo, skipped, problems = cli.scan(inputs, False)
        msgs, added = [m.replace("; --force translates it anyway", "") for m in skipped] + problems, 0
        for label, paths, stem, folder in todo:
            ch = WebChapter(label, paths, stem, folder, {**opts, "out_dir": self.out_dir_for(folder, paths)},
                            upload=upload)
            if browse_root is not None and ch.out.is_symlink() and not ch.out.resolve().is_relative_to(browse_root):
                msgs.append(f"{label}: its translation links outside the browsable folder")
                continue
            other = next((c for c in self.chapters if c.out == ch.out), None)
            if other is not None:
                msgs.append(f"{label}: already in the list" if other.paths == ch.paths else
                            f"{label}: would be saved as {ch.out.name}, like {other.label}")
                continue
            if ch.out.exists():
                ch.state = EXISTS
            self.chapters.append(ch)
            added += 1
        if shown_from is not None:
            msgs = [m.replace(str(shown_from) + "/", "") for m in msgs]
        self.save()
        self.next()  # while the list is being worked through, a new chapter joins it
        return added, msgs

    def new_batch(self):
        """A folder for one upload from a browser: archives, each a chapter, and page images, together one."""
        for old, b in list(self.batches.items()):  # an upload nobody finished or cancelled (a tab closed, a phone
            if time.time() - b["t"] > 6 * 3600:    # asleep): its files go after six hours without a new one
                self.drop_batch(old)
        if len(self.batches) > 20:
            raise Refused("Too many uploads at once: finish or cancel one first", 429)
        bid = secrets.token_hex(6)
        (self.uploads / bid).mkdir()
        self.batches[bid] = {"dir": self.uploads / bid, "files": 0, "t": time.time()}
        return bid

    def upload_path(self, bid, name, size):
        """Where an uploaded file goes, or Refused (what it is, its size, the disk's room)."""
        b = self.batches.get(bid)
        if b is None:
            raise Refused("That upload was cancelled", 404)
        name = safe_name(name)
        ext = Path(name).suffix.lower()
        if ext in (".cbz", ".zip"):
            d, limit = b["dir"], LIMITS["total_mb"]
        elif ext in cli.IMAGE_EXT:
            d, limit = b["dir"] / "pages", LIMITS["file_mb"]
        elif ext == ".pdf":
            raise Refused(f"{name}: PDF isn't supported yet (convert it to images or a CBZ)", 415)
        else:
            raise Refused(f"{name}: not a CBZ/ZIP or a page image ({', '.join(sorted(cli.IMAGE_EXT))})", 415)
        if size > limit * 2**20:
            raise Refused(f"{name}: over {limit} MB", 413)
        if b["files"] >= LIMITS["pages"]:
            raise Refused(f"More than {LIMITS['pages']} files in one upload", 413)
        if shutil.disk_usage(self.uploads).free < size + SPARE_DISK:
            raise Refused("The PC's disk is nearly full: nothing was uploaded", 507)
        d.mkdir(exist_ok=True)
        stem, k, f = Path(name).stem, 2, d / name
        while f.exists() or f.with_name(f.name + ".part").exists():  # (~k sorts after the name itself)
            f, k = d / f"{stem}~{k}{ext}", k + 1
        f.with_name(f.name + ".part").touch()  # (the name is taken from now on: this runs under the list's lock)
        b["files"], b["t"] = b["files"] + 1, time.time()
        return f

    def add_batch(self, bid, name):
        """The uploaded files become chapters: every archive one, the page images together one (named `name`)."""
        if bid not in self.batches:
            raise Refused("That upload was cancelled", 404)
        _, wrong = self.chapter_opts()
        if wrong:  # (said before anything is done with the files: nothing was added, nothing is deleted here)
            raise Refused(wrong)
        d = self.batches[bid]["dir"]
        if any(d.rglob("*.part")):
            raise Refused("An upload is still running: wait for it to finish")
        self.batches.pop(bid)
        inputs = sorted((f for f in d.iterdir() if f.is_file() and not f.name.endswith(".part")),
                        key=lambda f: natural(f.name))
        if (d / "pages").is_dir() and any((d / "pages").iterdir()):
            folder = d / (safe_name(name or "", "") or "pages")
            if folder.exists() or folder.suffix.lower() in (".cbz", ".zip"):
                folder = d / "pages"
            (d / "pages").rename(folder)
            inputs.append(folder)
        added, msgs = self.add_inputs([str(p) for p in inputs], upload=str(d), shown_from=d) if inputs else (0, [])
        used = {p for c in self.chapters if c.upload == str(d) for p in c.paths}
        for p in inputs:  # what no chapter was made of (not a chapter, or one already in the list)
            if str(p.resolve()) not in used:
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        if not used:
            shutil.rmtree(d, ignore_errors=True)
        return added, msgs

    def drop_batch(self, bid):
        b = self.batches.pop(bid, None)
        if b is not None:
            shutil.rmtree(b["dir"], ignore_errors=True)

    def inside(self, root, rel):
        """A path the browser names under one of --browse's folders, or Refused when it leads out of it."""
        try:
            base = self.roots[int(root)]
            if int(root) < 0:
                raise IndexError
            p = (base / str(rel).lstrip("/")).resolve()
        except (ValueError, IndexError, TypeError, OSError):  # (also a name no disk could hold)
            raise Refused("No such folder", 404)
        if p != base and base not in p.parents:
            raise Refused("No such folder", 404)
        return base, p

    def browse(self, root, rel):
        """One of --browse's folders as the browser shows it: its subfolders (with how many page images each
        holds), its CBZ/ZIP files and how many page images it holds itself."""
        if not self.roots:
            raise Refused("Start the web app with --browse FOLDER to add chapters from this PC", 404)
        if root in (None, ""):
            return {"roots": [{"root": i, "name": tilde(r)} for i, r in enumerate(self.roots)], "path": None}
        base, d = self.inside(root, rel or "")
        if not d.is_dir():
            raise Refused("No such folder", 404)

        def pages_in(folder):
            try:
                return sum(f.is_file() and Path(f.name).suffix.lower() in cli.IMAGE_EXT for f in os.scandir(folder))
            except OSError:
                return 0
        dirs, files = [], []
        try:
            entries = sorted(os.scandir(d), key=lambda e: natural(e.name))
        except OSError as e:
            raise Refused(f"That folder can't be read: {e.strerror or e}")
        for e in entries:
            if e.name.startswith(".") or (e.is_symlink() and base not in Path(e.path).resolve().parents) \
                    or e.name != e.name.encode("utf-8", "ignore").decode():
                continue  # (hidden, a link that leads out of the folder, or a name that isn't text: it can't be sent)
            if e.is_dir():
                dirs.append({"name": e.name, "pages": pages_in(e.path)})
            elif e.is_file() and Path(e.name).suffix.lower() in (".cbz", ".zip"):
                files.append({"name": e.name, "size": e.stat().st_size,
                              "translation": cli.is_translation(e.name)})
        rel = "" if d == base else str(d.relative_to(base))
        return {"root": int(root), "name": base.name or "/", "path": rel, "dirs": dirs[:2000], "files": files[:2000],
                "pages": pages_in(d), "single": len(self.roots) == 1}

    def add_browsed(self, root, rels):
        if not isinstance(rels, list) or not rels or len(rels) > 500:
            raise Refused("Choose the chapters to add")
        base = None
        inputs = []
        for rel in rels:
            base, p = self.inside(root, rel)
            if p.is_dir():
                try:
                    if any(f.is_file() and not f.resolve().is_relative_to(base) for f in p.rglob("*")):
                        raise Refused("That folder contains a file outside the browsable folder")
                except (OSError, RuntimeError):
                    raise Refused("That folder can't be read")
            if p == base and not any(f.suffix.lower() in cli.IMAGE_EXT for f in p.iterdir() if f.is_file()):
                raise Refused("That folder holds no page images")
            inputs.append(str(p))
        return self.add_inputs(inputs, shown_from=base, browse_root=base)

    # --- the list's work: one command at a time
    def start(self):
        self.active = True
        self.next()

    def next(self):
        if not self.active or self.current is not None or self.quitting:
            return
        ch = next((c for c in self.chapters if c.state == QUEUED), None)
        if ch is None:
            self.active = False
            return
        if not ch.opts["offline"] and not deepseek_key():  # (its pages would all be kept untranslated)
            self.active = False
            self.notice = ("DeepSeek has no key, so its translations would fail. Add DEEPSEEK_API_KEY=… to the .env "
                           "file in the repository on the PC, or give the chapters Hy-MT2 (offline).")
            return
        self.launch(ch)

    def launch(self, ch):
        cmd = ch.command(self.jobs)
        ch.begin()
        self.job_of(ch, self.run_pool)
        self.current = ch
        ch.heard(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} " + ("translating again" if ch.force else "started"))
        # the command is started by the thread that then reads it to its end: PR_SET_PDEATHSIG follows the thread
        self.worker = threading.Thread(target=self.run, args=(ch, cmd))
        self.worker.start()
        self.save()

    def run(self, ch, cmd):
        """The command for one chapter, from its start to its end (its own thread). It gets SIGTERM, its clean
        stop, if this app dies."""
        setpriv = shutil.which("setpriv")
        try:
            proc = subprocess.Popen(([setpriv, "--pdeathsig", "TERM", "--"] if setpriv else []) + cmd, cwd=ROOT,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except (OSError, ValueError) as e:  # (ValueError: an argument no command can take)
            with self.lock:
                ch.heard(f"the command could not start: {getattr(e, 'strerror', None) or e}")
                self.finished(ch, -1, True)
            return
        with self.lock:
            self.proc = proc
            if ch.state == STOPPING:  # (Stop came before the command had started)
                self.terminate(proc)
        for raw in proc.stdout:
            with self.lock:
                ch.heard(raw.decode(errors="replace").rstrip("\r\n"))
        code = proc.wait()
        with self.lock:
            self.finished(ch, code, code < 0)

    def finished(self, ch, code, crashed):
        stopped = ch.state == STOPPING
        ch.ended(code, crashed=crashed, stopped=stopped)
        if ch.scan is not None:
            ch.scan = (0, ch.scan[1])
        ch.heard(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {STATE_TEXT[ch.state].lower()}")
        self.current = self.proc = None
        if stopped:
            self.active = False  # Stop pauses the list; Translate or Resume goes on
        self.save()
        self.next()

    def tick(self):
        ch = self.current
        if ch is not None and self.job_of(ch, self.run_pool) is not None:
            st = cli.read_status(ch.job, ch.started - 1)  # this run's status.json, not one an earlier run left
            if st is not None:
                ch.progress(st)

    def ticker(self):
        while True:
            time.sleep(0.5)
            try:
                with self.lock:
                    self.tick()
            except Exception:
                log_error()

    @staticmethod
    def terminate(proc):
        proc.terminate()  # SIGTERM: the command stops the pipeline (its servers and workers go with it)
        t = threading.Timer(STOP_KILL_S, lambda: proc.poll() is None and proc.kill())
        t.daemon = True
        t.start()

    def stop(self):
        self.active = False
        ch = self.current
        if ch is not None and ch.state == RUNNING:
            ch.state = STOPPING
            if self.proc is not None:
                self.terminate(self.proc)

    def shutdown(self):
        """The app closes: the chapter being translated is stopped first (Resume continues it the next time)."""
        with self.lock:
            self.quitting = True
            self.stop()
            worker = self.worker
        if worker is not None:
            worker.join(STOP_KILL_S + 10)
        with self.lock:
            self.save()

    # --- a chapter's actions
    def act(self, ch, key):
        if key in ("again", "resume"):
            if ch.state not in ((DONE, EXISTS) if key == "again" else (STOPPED, FAILED)):
                raise Refused("That can't be done with this chapter now")
            if key == "again":
                ch.force = True
            ch.state, ch.note = QUEUED, ""
            self.active = True
            self.save()
            self.next()
        elif key == "stop":
            if ch is self.current:
                self.stop()
        elif key == "remove":
            self.remove(ch)
        elif key in ("up", "down"):
            i = self.chapters.index(ch)
            j = i + (-1 if key == "up" else 1)
            if 0 <= j < len(self.chapters):
                self.chapters[i], self.chapters[j] = self.chapters[j], self.chapters[i]
                self.save()
        elif key == "apply":
            self.apply(ch)

    def remove(self, ch):
        """The chapter leaves the list. An uploaded one takes its files along: the upload and its translation (they
        are this app's own copies); nothing else is ever deleted."""
        if ch.state in (RUNNING, STOPPING):
            raise Refused("It is being translated: stop it first")
        self.chapters.remove(ch)
        batch = Path(ch.upload).name if ch.upload else ""
        if re.fullmatch(r"[0-9a-f]{12}", batch):  # (only ever a folder of the app's own uploads, by its own name)
            d = self.uploads / batch
            for p in [*map(Path, ch.paths), ch.out]:
                if d in p.parents:
                    shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
            if not any(Path(c.upload).name == batch for c in self.chapters):
                shutil.rmtree(d, ignore_errors=True)
        self.save()

    def remove_finished(self):
        for ch in [c for c in self.chapters if c.state in (DONE, EXISTS, REFUSED)]:
            self.remove(ch)

    def job_of(self, ch, pool=None):
        """The chapter's job folder (cli.job_dir: from a checksum of the input, computed off this thread), or None
        while it is being computed, or when the input can't be read (tried again after JOB_RETRY_S)."""
        if ch.job is None:
            if ch.job_future is None:
                ch.job_future = (pool or self.pool).submit(cli.job_dir, self.jobs, ch.label,
                                                           [Path(p) for p in ch.paths],
                                                           cli.job_mode(ch.opts["mode"], ch.opts["flux_steps"]),
                                                           ch.opts["private"])
            elif ch.job_future.done():
                if ch.job_future.exception() is None:
                    ch.job, ch.job_failed = ch.job_future.result(), 0.0
                    ch.scan = None  # (a scan made before held the input's pages: the job's are there now)
                    if ch.state in (DONE, EXISTS):  # the fixes there now (a job deleted, another mode's job)
                        n = edits.count(ch.job) if (ch.job / "job.json").exists() else 0
                        if n != ch.fixes:
                            ch.fixes = n
                            self.save()
                elif not ch.job_failed:
                    ch.job_failed = time.time()
                elif time.time() - ch.job_failed > JOB_RETRY_S:  # the drive may be mounted, the copy finished
                    ch.job_future, ch.job_failed = None, 0.0
        return ch.job

    def console_log(self, ch):
        job = self.job_of(ch)
        f = job.parent / f"{job.name}.console.log" if job is not None else None
        return f if f is not None and f.exists() else None

    # --- the pages
    def scan_pages(self, ch, max_age=0.5):
        """The chapter's pages (Page): from its job folder while there is one, else from its input and .en.cbz
        (looked at again every 10 s, or when the .en.cbz changes). Scans are kept for max_age seconds."""
        now = time.time()
        t, pages = ch.scan or (0, None)
        if pages is not None and now - t < max_age:
            return pages
        job = self.job_of(ch)
        running = ch is self.current and ch.state in (RUNNING, STOPPING)
        pages = carry(pages, job_pages(job, running)) if job is not None else None
        if pages is None:
            key = (tuple(ch.paths), str(ch.out), stamp(ch.out))
            t_in, k_in, pages = ch.inputs_seen or (0, None, None)
            if pages is None or k_in != key or now - t_in > 10:
                pages = input_pages(ch.paths, ch.out)
                ch.inputs_seen = (now, key, pages)
        ch.scan = (now, pages)
        return pages

    def version(self, ch, number, stage):
        """A page version of a chapter, (path, zip member, stamp): only ever one the chapter's own scan found."""
        pages = self.scan_pages(ch)
        try:
            pg = pages[int(number) - 1]
        except (ValueError, IndexError):
            raise Refused("No such page", 404)
        if int(number) < 1 or stage not in pg.versions:
            raise Refused("That page isn't there (yet)", 404)
        return pg, pg.versions[stage]

    def editable(self, ch):
        """(the job folder, None) when the chapter's text can be changed, else (None, why not)."""
        if ch is self.current or ch.state not in (DONE, EXISTS):
            return None, "Only a finished chapter's text can be changed"
        job = self.job_of(ch)
        if job is None and ch.job_future is not None and not ch.job_future.done():
            return None, "Looking for the chapter's job…"
        if job is None or not (job / "job.json").exists() or not (job / "letter").is_dir():
            return None, ("Its job folder is gone (deleted when done, or after "
                          f"{cli.KEEP_DAYS} days), and lettering again needs it")
        if not ch.out.is_file():
            return None, f"{ch.out.name} was moved or deleted (Translate again makes it again)"
        return job, None

    def helper(self, args, stdin=None):
        """reletter.py in the venv (the letterer needs numpy and OpenCV), one at a time; its JSON, or Refused with
        what went wrong (an error's last line: no page text)."""
        with self.helper_lock:
            try:
                p = subprocess.run([str(cli.PY), "-I", str(ROOT / "reletter.py"), *map(str, args)], cwd=ROOT,
                                   input=stdin, capture_output=True, timeout=300)
            except (OSError, subprocess.TimeoutExpired) as e:
                raise Refused(f"That didn't work: {type(e).__name__}")
        try:
            result = json.loads(p.stdout) if p.returncode == 0 else None
        except ValueError:
            result = None
        if not isinstance(result, dict):
            last = [ln for ln in p.stderr.decode(errors="replace").splitlines() if ln.strip()][-1:] or ["no output"]
            raise Refused(f"That didn't work: {last[0][:200]}")
        return result

    def lettered(self, ch, number):
        """(job folder, stem, the lettered version) of a page whose text can be changed, or Refused with why not."""
        with self.lock:
            job, why = self.editable(ch)
            if job is None:
                raise Refused(why)
            pg, src = self.version(ch, number, "original")
            if pg.stem is None or "translated" not in pg.versions:
                raise Refused("This page has no lettered version")
            return job, pg.stem, pg.versions["translated"]

    def balloons(self, ch, number, pictures):
        job, stem, src = self.lettered(ch, number)
        if job_busy(job):  # (checked here: a busy job costs no helper process)
            raise Refused("The chapter is being translated (its job is in use): its balloons show once that has "
                          "finished.")
        return self.helper(["balloons", job, stem]) | {"size": pictures.size(src)}

    def letter(self, ch, number, changes, pictures):
        """Letter a page again with these changes ({"set": {key: {"text", "src"}}, "drop": [key]}): reletter.py
        writes them under the job's lock, never beside a pipeline run."""
        sets, drops = (changes or {}).get("set", {}), (changes or {}).get("drop", [])
        if not isinstance(sets, dict) or not isinstance(drops, list) or not (sets or drops) or not all(
                isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("text"), str) and v["text"].strip()
                and len(v["text"]) <= 2000 and isinstance(v.get("src"), str) for k, v in sets.items()) \
                or not all(isinstance(k, str) for k in drops):
            raise Refused("Nothing to letter: a balloon's English is missing", 400)
        job, stem, _ = self.lettered(ch, number)
        send = {"set": {k: {"text": v["text"].strip(), "src": v["src"]} for k, v in sets.items()}, "drop": drops}
        result = self.helper(["page", job, stem, ch.out], json.dumps(send, ensure_ascii=False).encode())
        with self.lock:
            ch.fixes = int(result.get("fixes", ch.fixes))
            if ch.scan is not None:  # the lettered page changed: look again (the last scan bridges the new file's
                ch.scan = (0, ch.scan[1])  # settling time, so the page stays "translated" meanwhile)
            self.save()
        return result | {"size": pictures.size(self.lettered(ch, number)[2])}

    # --- what the browser shows
    def view(self):
        """The list as the browser shows it: every chapter's row and the settings."""
        n = {s: sum(c.state == s for c in self.chapters) for s in STATE_TEXT}
        rows = []
        for ch in self.chapters:
            kind, mark, text = ch.badge()
            st, there = ch.state, ch.out.exists()
            metered = bool(ch.counts) and st in (RUNNING, STOPPING, STOPPED, FAILED)
            rows.append({
                "id": ch.id, "label": ch.label, "state": st, "badge": [kind, mark, text], "chips": chips(ch.opts),
                "out": ch.out.name, "where": "" if ch.upload else tilde(ch.out), "uploaded": bool(ch.upload),
                "detail": ch.detail(self.active), "frac": min(1.0, ch.frac),
                "counts": ch.counts if metered else None, "live": st == RUNNING,
                "bar": not metered and (st in (RUNNING, STOPPING) or (st in (STOPPED, FAILED) and ch.frac > 0)),
                "left": ch.left if st == RUNNING and ch.st is not None and ch.st["phase"] != "done" else None,
                "there": there, "started": ch.st is not None})
        o = dict(self.options)
        o["names"] = self.glossary_id(o["names"])
        _, wrong = self.chapter_opts()
        return {"chapters": rows, "options": o, "wrong": wrong, "key": self.has_key(),
                "glossaries": self.glossaries(), "browse": bool(self.roots), "active": self.active,
                "current": self.current.id if self.current is not None else None, "notice": self.notice,
                "waiting": n[QUEUED], "finished": n[DONE] + n[EXISTS] + n[REFUSED],
                "summary": " · ".join(f"{k} {w}" for k, w in (
                    (n[RUNNING] + n[STOPPING], "translating"), (n[QUEUED], "waiting"), (n[DONE] + n[EXISTS], "done"),
                    (n[STOPPED], "stopped"), (n[FAILED], "failed"), (n[REFUSED], "refused")) if k),
                "keep_days": cli.KEEP_DAYS, "limits": [LIMITS["total_mb"], LIMITS["file_mb"]]}

    def pages_view(self, ch):
        """A chapter's pages as the browser shows them: each page's state and the versions it has (a version's
        stamp goes into its picture's address, so a page written again is fetched again)."""
        job, why = self.editable(ch)  # (first: it may just have found the job folder, whose pages are then scanned)
        pages = self.scan_pages(ch)
        finished, private = ch.state in (DONE, EXISTS), ch.opts["private"]
        rows = []
        for pg in pages:
            kind = ("working" if pg.working else "untranslated" if finished and "translated" not in pg.versions
                    else pg.newest or "missing")
            rows.append({"n": pg.number, "name": "" if private else pg.name, "kind": kind,
                         "text": pg.working or kind,
                         "v": {s: "-".join(f"{x:x}" for x in src[2]) if src[2] else "0"
                               for s, src in pg.versions.items()},
                         "edit": job is not None and pg.stem is not None and "translated" in pg.versions})
        n = {k: sum(pg.newest == k for pg in pages) for k in STAGES}
        title = " · ".join([f"{len(pages)} page{'s' if len(pages) != 1 else ''}"] + [
            f"{n[k]} {k}" for k in ("translated", "erased") if n[k] and n[k] < len(pages)] + (
            ["all translated"] if pages and n["translated"] == len(pages) else []))
        return {"id": ch.id, "title": title, "pages": rows, "can_edit": job is not None, "why": why or "",
                "out": ch.out.name}

    def log_view(self, ch, full=False):
        """The command's messages for a chapter; full: the pipeline's own (the job's console log: with Private it
        holds page numbers and counts only), its last part."""
        if not full:
            return {"lines": list(ch.log), "full": self.console_log(ch) is not None}
        f = self.console_log(ch)
        if f is None:
            raise Refused("There is no log (yet)", 404)
        with open(f, "rb") as fh:
            fh.seek(max(0, f.stat().st_size - 200_000))
            return {"lines": fh.read().decode(errors="replace").splitlines()[-2000:], "full": True}


def log_error(home=None):
    """An exception nothing caught: its traceback to web-errors.log (it can hold file names), its kind to stderr."""
    text = traceback.format_exc()
    print(f"s-translator-web: {text.strip().splitlines()[-1].split(':')[0]} (the details are in web-errors.log)",
          file=sys.stderr, flush=True)
    try:
        f = (home or Handler.lib.home) / "web-errors.log"
        if f.exists() and f.stat().st_size > 2**20:  # (it starts over: an error that repeats can't fill the disk)
            os.replace(f, f.with_name(f.name + ".old"))
        with open(f, "a", errors="replace") as fh:
            fh.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')}\n{text[-8000:]}")
    except OSError:
        pass


class Handler(http.server.BaseHTTPRequestHandler):
    """One request from a browser. Everything under /api needs the browser's cookie (Access), and everything that
    changes something also the app's own header and origin: no other site's page can ask in the browser's name."""
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "s-translator", ""
    timeout = 120
    lib = access = pictures = None  # set by serve()
    HEADERS = (("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
               ("X-Frame-Options", "DENY"), ("Cross-Origin-Resource-Policy", "same-origin"))
    CSP = "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"

    def log_message(self, *a):  # nothing of a request is logged (file names, a mistyped code)
        pass

    def do_GET(self):
        self.route("GET")

    def do_HEAD(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_DELETE(self):
        self.route("DELETE")

    # --- answering
    def send(self, code, body=b"", ctype="application/json; charset=utf-8", headers=()):
        if 0 < self.unread <= 8 * 2**20:  # a body nobody read would be taken for the next request: a small one is
            self.unread -= len(self.rfile.read(self.unread))  # read away, so the browser gets to see this answer
        if self.unread:
            self.close_connection = True  # (a large one: the connection ends here)
        self.sent = True
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (*self.HEADERS, *headers):
            self.send_header(k, v)
        if not any(k == "Cache-Control" for k, _ in headers):
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def json(self, data, code=200, headers=()):
        self.send(code, json.dumps(data, ensure_ascii=False).encode("utf-8", "replace"), headers=headers)

    def fail(self, code, msg, **more):
        if getattr(self, "sent", False):
            self.close_connection = True
        else:
            self.json({"error": msg, **more}, code)

    def body(self, limit=2 * 2**20):
        if self.unread > limit:
            raise Refused("Too much was sent", 413)
        data = self.rfile.read(self.unread)
        self.unread -= len(data)
        return data

    def body_json(self):
        try:
            data = json.loads(self.body() or b"{}")
        except (ValueError, RecursionError):
            raise Refused("That isn't JSON", 400)
        if not isinstance(data, dict):
            raise Refused("That isn't a JSON object", 400)
        return data

    def token(self):
        try:
            c = http.cookies.SimpleCookie(self.headers.get("Cookie", ""))
        except http.cookies.CookieError:
            return ""
        return c[COOKIE].value if COOKIE in c else ""

    def own_request(self):
        """A request that changes something comes from the app's own page: its header (no other site's page can
        send one without asking first) and, where the browser says it, its origin."""
        origin = self.headers.get("Origin")
        try:
            if origin is not None and urllib.parse.urlsplit(origin).netloc != self.headers.get("Host", ""):
                return False
        except ValueError:  # (an origin that is no address)
            return False
        return self.headers.get("X-S-Translator") == "1"

    def route(self, method):
        self.sent = False
        try:
            self.unread = max(0, int(self.headers.get("Content-Length") or 0))
        except ValueError:
            self.unread = 0
        try:
            url = urllib.parse.urlsplit(self.path)
            path, self.query = urllib.parse.unquote(url.path), dict(urllib.parse.parse_qsl(url.query))
            if method == "GET" and not path.startswith("/api/"):
                return self.static(path)
            if method != "GET" and not self.own_request():
                return self.fail(403, "Not from the app's own page")
            if (method, path) == ("POST", "/api/login"):
                return self.login()
            if not self.access.knows(self.token()):
                return self.fail(401, "Give the access code")
            for m, pattern, fn in ROUTES:
                if m == method and (found := re.fullmatch(pattern, path)):
                    return fn(self, *found.groups())
            self.fail(404, "No such thing")
        except Refused as e:
            self.fail(e.code, str(e))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True  # (the browser went away)
        except Exception:
            log_error()
            self.fail(500, "Something went wrong on the PC (its web-errors.log has the details)")

    def static(self, path):
        """The app's own page and its files (nothing private: served without the code)."""
        name = "index.html" if path == "/" else path.removeprefix("/static/") if path.startswith("/static/") else ""
        f = ROOT / "icons" / "s-translator.svg" if name == "icon.svg" else STATIC / name
        ok = bool(name) and "/" not in name and not name.startswith(".") and len(name) < 64 and f.suffix in TYPES
        if not ok or not f.is_file():
            return self.send(404, b"Not found", "text/plain; charset=utf-8")
        st = f.stat()
        tag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
        headers = [("ETag", tag), ("Cache-Control", "no-cache")] + ([("Content-Security-Policy", self.CSP)]
                                                                     if name == "index.html" else [])
        if self.headers.get("If-None-Match") == tag:
            return self.send(304, b"", TYPES[f.suffix], headers)
        self.send(200, f.read_bytes(), TYPES[f.suffix], headers)

    # --- signing in
    def login(self):
        token, wait = self.access.login(self.body_json().get("code", ""))
        if token is None:
            return self.fail(429 if wait else 403, f"Too many wrong codes: try again in {cli.fmt_min(wait)}" if wait
                             else "That isn't the code", wait=wait)
        self.json({"ok": True}, headers=[("Set-Cookie", f"{COOKIE}={token}; Path=/; Max-Age=31536000; HttpOnly; "
                                          "SameSite=Strict")])

    def logout(self):
        self.access.forget(self.token())
        self.json({"ok": True}, headers=[("Set-Cookie", f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict")])

    # --- the list
    def held(self, fn, *a):
        """fn(*a) under the list's lock. Nothing is ever sent while it is held: a browser that has gone quiet in
        the middle of an answer must not stop the list for everyone else."""
        with self.lib.lock:
            return fn(*a)

    def state(self):
        self.json(self.held(self.lib.view))

    def said(self, msgs=(), **more):
        """A change was made: what there is to say about it, and the list as it is now."""
        self.json({"messages": list(msgs), **more, "state": self.held(self.lib.view)})

    def options(self):
        new = self.body_json()
        with self.lib.lock:
            self.lib.set_options(new)
        self.said()

    def start(self):
        with self.lib.lock:
            self.lib.notice = ""
            self.lib.start()
        self.said()

    def stop(self):
        with self.lib.lock:
            self.lib.stop()
        self.said()

    def clear(self):
        with self.lib.lock:
            self.lib.remove_finished()
        self.said()

    def notice(self):
        with self.lib.lock:
            self.lib.notice = ""
        self.said()

    def chapter_act(self, cid, key):
        with self.lib.lock:
            self.lib.act(self.lib.by_id(cid), key)
        self.said()

    # --- adding
    def batch_new(self):
        self.json({"batch": self.held(self.lib.new_batch)})

    def batch_file(self, bid):
        """One uploaded file, straight to the disk (its size is known before its first byte is read)."""
        size = self.unread
        if "Content-Length" not in self.headers:
            raise Refused("The file's size wasn't sent", 411)
        with self.lib.lock:
            f = self.lib.upload_path(bid, self.query.get("name", ""), size)
        part = f.with_name(f.name + ".part")
        try:
            with open(part, "wb") as out:
                while self.unread:
                    chunk = self.rfile.read(min(self.unread, 1 << 20))
                    if not chunk:
                        raise ConnectionResetError
                    out.write(chunk)
                    self.unread -= len(chunk)
            os.replace(part, f)
        finally:
            part.unlink(missing_ok=True)
        self.json({"name": f.name})

    def batch_add(self, bid):
        name = self.body_json().get("name", "")
        with self.lib.lock:
            added, msgs = self.lib.add_batch(bid, name if isinstance(name, str) else "")
        self.said(msgs, added=added)

    def batch_drop(self, bid):
        with self.lib.lock:
            self.lib.drop_batch(bid)
        self.json({"ok": True})

    def browse(self):  # (the folders are the same for as long as the app runs: no lock while a disk is read)
        self.json(self.lib.browse(self.query.get("root"), self.query.get("path", "")))

    def add(self):
        data = self.body_json()
        with self.lib.lock:
            added, msgs = self.lib.add_browsed(data.get("root"), data.get("paths"))
        self.said(msgs, added=added)

    # --- a chapter's pages
    def pages(self, cid):
        self.json(self.held(lambda: self.lib.pages_view(self.lib.by_id(cid))))

    def picture(self, data, versioned):
        if data is None:
            return self.fail(404, "That page can't be read (yet)")
        self.send(200, data, "image/jpeg", [("Cache-Control", "private, max-age=31536000, immutable" if versioned
                                             else "no-cache")])

    def cover(self, cid):
        with self.lib.lock:
            ch = self.lib.by_id(cid)
        if ch.cover is None:  # the chapter's first page as the pipeline orders them, found once
            pages = input_pages(ch.paths, Path("/nonexistent.en.cbz"))
            ch.cover = pages[0].versions["original"] if pages else ()
        self.picture(self.pictures.jpeg(ch.cover, COVER, 80) if ch.cover else None, False)

    def page(self, cid, kind, number, stage):
        with self.lib.lock:
            _, src = self.lib.version(self.lib.by_id(cid), number, stage)
        versioned = "v" in self.query
        if kind == "thumb":
            return self.picture(self.pictures.jpeg(src, THUMB, 78), versioned)
        if kind == "view":
            w = next((x for x in VIEW_WIDTHS if str(x) == self.query.get("w")), VIEW_WIDTHS[1])
            return self.picture(self.pictures.jpeg(src, (w, 65000), 85), versioned)
        data = self.pictures.data(src)  # the file itself, at full size
        ctype = TYPES.get(Path(src[1] or src[0]).suffix.lower(), "")
        if data is None or not ctype.startswith("image/") or ctype == "image/svg+xml":
            return self.fail(404, "That page can't be read (yet)")
        self.send(200, data, ctype, [("Cache-Control", "private, max-age=31536000, immutable" if versioned
                                      else "no-cache")])

    def log(self, cid):
        self.json(self.held(lambda: self.lib.log_view(self.lib.by_id(cid), self.query.get("full") == "1")))

    def download(self, cid):
        """The chapter's .en.cbz (.tr.cbz), as a file to keep."""
        with self.lib.lock:
            out = self.lib.by_id(cid).out
        try:
            fh = open(out, "rb")
        except OSError:
            return self.fail(404, "The translation isn't there (moved or deleted)")
        with fh:
            size = os.fstat(fh.fileno()).st_size
            plain = "".join(c if c.isascii() and (c.isalnum() or c in " ._-()") else "_" for c in out.name)
            self.sent = True
            self.send_response(200)
            for k, v in (("Content-Type", "application/vnd.comicbook+zip"), ("Content-Length", str(size)),
                         ("Content-Disposition", f"attachment; filename=\"{plain}\"; filename*=UTF-8''"
                          + urllib.parse.quote(out.name)), ("Cache-Control", "no-store"), *self.HEADERS):
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                shutil.copyfileobj(fh, self.wfile, 1 << 20)

    # --- Edit text
    def balloons(self, cid, number):
        with self.lib.lock:
            ch = self.lib.by_id(cid)
        self.json(self.lib.balloons(ch, number, self.pictures))

    def letter(self, cid, number):
        changes = self.body_json()
        with self.lib.lock:
            ch = self.lib.by_id(cid)
        self.json(self.lib.letter(ch, number, changes, self.pictures))

    # --- names glossaries
    def glossary(self, gid):
        self.json(self.held(self.lib.glossary, gid))

    def glossary_save(self):
        data = self.body_json()
        with self.lib.lock:
            gid = self.lib.save_glossary(data.get("name", ""), data.get("names"))
            if data.get("use"):
                self.lib.set_options({"names": gid})
        self.said(id=gid)

    def glossary_drop(self, gid):
        with self.lib.lock:
            self.lib.delete_glossary(gid)
        self.said()


ID = r"([0-9a-f]{1,32})"
ROUTES = [
    ("GET", r"/api/state", Handler.state), ("POST", r"/api/logout", Handler.logout),
    ("POST", r"/api/options", Handler.options), ("POST", r"/api/start", Handler.start),
    ("POST", r"/api/stop", Handler.stop), ("POST", r"/api/clear", Handler.clear),
    ("POST", r"/api/notice", Handler.notice),
    ("POST", r"/api/batch", Handler.batch_new), ("POST", rf"/api/batch/{ID}/file", Handler.batch_file),
    ("POST", rf"/api/batch/{ID}/add", Handler.batch_add), ("DELETE", rf"/api/batch/{ID}", Handler.batch_drop),
    ("GET", r"/api/browse", Handler.browse), ("POST", r"/api/add", Handler.add),
    ("POST", rf"/api/chapter/{ID}/(again|resume|stop|remove|up|down|apply)", Handler.chapter_act),
    ("GET", rf"/api/chapter/{ID}/pages", Handler.pages), ("GET", rf"/api/chapter/{ID}/cover", Handler.cover),
    ("GET", rf"/api/chapter/{ID}/(thumb|view|full)/(\d{{1,5}})/(original|erased|translated)", Handler.page),
    ("GET", rf"/api/chapter/{ID}/log", Handler.log), ("GET", rf"/api/chapter/{ID}/download", Handler.download),
    ("GET", rf"/api/chapter/{ID}/balloons/(\d{{1,5}})", Handler.balloons),
    ("POST", rf"/api/chapter/{ID}/letter/(\d{{1,5}})", Handler.letter),
    ("GET", r"/api/glossary/((?:own|app)/[^/]+)", Handler.glossary), ("POST", r"/api/glossary", Handler.glossary_save),
    ("DELETE", r"/api/glossary/((?:own|app)/[^/]+)", Handler.glossary_drop),
]


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request, client_address):
        """A browser that went away in the middle of a request is nothing to report, and no request is put on the
        terminal (socketserver would print its address and a traceback); an error of the app's own goes to
        web-errors.log."""
        if not isinstance(sys.exc_info()[1], OSError):
            log_error()


def addresses():
    """This PC's addresses on its networks, [(address, interface)], the default route's first."""
    try:
        out = subprocess.run(["ip", "-4", "-o", "addr", "show", "scope", "global"], capture_output=True, text=True,
                             timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        out = ""
    found = [(m.group(2), m.group(1)) for m in re.finditer(r"^\d+:\s+(\S+)\s+inet\s+([\d.]+)/", out, re.M)
             if not m.group(1).startswith(("docker", "br-", "virbr", "veth", "podman", "cni"))]
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))  # (nothing is sent: this only asks the system which address leads out)
        first = s.getsockname()[0]
    except OSError:
        first = None
    finally:
        s.close()
    if first and first not in [a for a, _ in found]:
        found.insert(0, (first, ""))
    return sorted(found, key=lambda x: x[0] != first)


def serve(home, jobs, host, port, roots=(), new_code=False):
    """The web app on host:port: (the server, its Library, its Access). serve_forever() is the caller's."""
    home = Path(home).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    server = Server((host, port), Handler)  # (first: a port that can't be used changes nothing)
    Handler.access = Access(home / "access.json", new_code)
    Handler.lib = Library(home, jobs, roots)
    Handler.pictures = Pictures()
    return server, Handler.lib, Handler.access


def main(argv):
    ap = argparse.ArgumentParser(prog="s-translator-web", description=__doc__.split("\n\n")[0],
                                 epilog="The access code is asked once per browser. Plain HTTP: for your home "
                                        "network, not for the internet.")
    ap.add_argument("--lan", action="store_true",
                    help="let the other devices on your network in (a phone, a tablet); without it only this PC can "
                         "open the app")
    ap.add_argument("--port", type=int, default=PORT, help="the port (default: %(default)s)")
    ap.add_argument("--host", metavar="ADDRESS", help="listen on this address only (instead of --lan's all of them)")
    ap.add_argument("--browse", metavar="DIR", action="append", default=[],
                    help="a folder of this PC whose chapters can be added from the browser (repeatable); their "
                         "translations land next to them. Without it chapters are uploaded from the browser")
    ap.add_argument("--new-code", action="store_true",
                    help="make a new access code; every browser has to give it again")
    ap.add_argument("--no-qr", action="store_true", help="don't draw the address as a QR code")
    ap.add_argument("--home", default=str(HOME),
                    help="the list, the uploads and the access code (default: %(default)s)")
    ap.add_argument("--jobs-dir", default="~/s-translator-jobs/cli",
                    help="where the jobs are kept, as with s-translator (default: %(default)s)")
    a = ap.parse_args(argv)
    for d in a.browse:
        if not Path(d).expanduser().is_dir():
            ap.error(f"--browse {d}: not a folder")
    home = Path(a.home).expanduser().resolve()
    home.mkdir(parents=True, exist_ok=True)
    held = open(home / "web.lock", "w")
    try:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f"s-translator-web is already running on {tilde(home)}")
    host = a.host or ("0.0.0.0" if a.lan else "127.0.0.1")
    try:
        server, lib, access = serve(home, a.jobs_dir, host, a.port, a.browse, a.new_code)
    except OSError as e:
        sys.exit(f"s-translator-web: port {a.port} can't be used ({e.strerror or e}); choose another with --port")
    local = host in ("127.0.0.1", "localhost")
    lan = [] if local else ([(a.host, "")] if a.host and a.host != "0.0.0.0" else addresses())
    print("s-translator web app")
    if not a.host or local or a.host == "0.0.0.0":
        print(f"  on this PC       http://127.0.0.1:{a.port}/#code={access.shown}")
    for addr, nic in lan:
        print(f"  on your network  http://{addr}:{a.port}" + (f"   ({nic})" if nic else ""))
    print(f"  access code      {access.shown}   (asked once per browser; --new-code makes another)")
    if local:
        print("  Only this PC can open it. --lan lets the other devices on your network in.")
    elif lan and not a.no_qr and sys.stdout.isatty():
        print("\n  A phone's camera opens it (the code is in the picture):\n")
        print("\n".join("  " + ln for ln in qr.terminal(f"http://{lan[0][0]}:{a.port}/#code={access.shown}")))
    if a.browse:
        print("  chapters of this PC: " + ", ".join(tilde(r) for r in lib.roots))
    print("Ctrl-C stops it (a chapter being translated is stopped first; Resume continues it).", flush=True)
    stop = threading.Event()

    def closing(*_):  # (at once: Ctrl-C reaches the command too, and nothing may start after it)
        lib.quitting = True
        stop.set()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, closing)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while not stop.wait(1):
        pass
    if lib.current is not None:
        print("\nstopping the translation, then closing…", flush=True)
    lib.shutdown()
    server.shutdown()
    # the list is saved: don't stay around until a checksum still being computed in a worker thread finishes
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1:])
