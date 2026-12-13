"""Lettering: typeset translated text into the erased pages.

Usage: .venv/bin/python -I letter.py [stem ...]          (default: every page in sample_script.json)
Needs out/erase/<stem>.ours.png (erased page), out/detect/<stem>.{json,masks.npz,glyphs.png},
out/crops/<stem>/boxes.json and sample_script.json.
Writes out/letter/<stem>.png, <stem>.side.jpg (original | lettered) and <stem>.layout.json.
"""
import json
import re
import os
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
sys.path.insert(0, str(ROOT))  # -I drops the script dir from sys.path
PAGES = Path(os.environ.get("PAGES_DIR") or ROOT.parent / "samples" / "demo" / "full")
DET = OUT_ROOT / "detect"
ERASE = OUT_ROOT / "erase"
CROPS = OUT_ROOT / "crops"
OUT = Path(os.environ.get("LETTER_OUT") or OUT_ROOT / "letter")  # LETTER_OUT: write elsewhere (e.g. a translation run)
FONT = os.environ.get("LETTER_FONT") or str(ROOT / "fonts" / "ComicNeue-Bold.ttf")             # dialogue
FONT_EMPH = os.environ.get("LETTER_FONT_EMPH") or str(ROOT / "fonts" / "ComicNeue-BoldItalic.ttf")  # *emphasis*
# symbols the comic font lacks (♪ ♥ ♡ ★ ☆ ※ arrows ♀ ♂...): drawn in this font, glued to their word
FONT_SYMBOLS = os.environ.get("LETTER_FONT_SYMBOLS") or str(ROOT / "fonts" / "DejaVuSans-Bold.ttf")

# --- target languages (translate.LANGS): the lettering's casing, hyphenation and font follow the script's "lang"
LANGS = ("en", "tr")
LANG = "en"
# Comic Neue has no ğ Ğ İ: Turkish is set in a comic font that has every Turkish letter (LETTER_FONT still wins)
FONT_FOR = {"tr": str(ROOT / "fonts" / "ComicRelief-Bold.ttf")}
FONT_EMPH_FOR = {"tr": str(ROOT / "fonts" / "ComicRelief-Bold.ttf")}  # (no italic with the letters: emphasis is not slanted)
TR_VOWELS = frozenset("aeıioöuü")


def set_language(lang):
    """The language the next pages are lettered in (a worker process calls this for every page it letters)."""
    global LANG
    LANG = lang if lang in LANGS else "en"


def lettering_font():
    return os.environ.get("LETTER_FONT") or FONT_FOR.get(LANG) or FONT


def emphasis_font():
    return os.environ.get("LETTER_FONT_EMPH") or FONT_EMPH_FOR.get(LANG) or FONT_EMPH


def to_upper(w):
    """Capitals for the lettering. Turkish has two letters i: i -> İ and ı -> I (Python's upper() gives I for both)."""
    return w.replace("i", "\u0130").replace("\u0131", "I").upper() if LANG == "tr" else w.upper()


def to_lower(w):
    return w.replace("I", "\u0131").replace("\u0130", "i").lower() if LANG == "tr" else w.lower()


class TurkishHyphen:
    """Pyphen has no Turkish dictionary; Turkish syllables follow a rule: a consonant between two vowels starts the
    next syllable, of several the last one does, and two vowels side by side are split. inserted(word) -> "ar-ka-daş"
    like Pyphen's; a piece is never shorter than 2 letters."""
    @staticmethod
    def inserted(w):
        if not w.isalpha():
            return w
        v = [i for i, c in enumerate(w) if c in TR_VOWELS]
        cuts = [b - 1 if b - a > 1 else b for a, b in zip(v, v[1:])]
        cuts = [c for c in cuts if 2 <= c <= len(w) - 2]
        return "-".join(w[a:b] for a, b in zip([0] + cuts, cuts + [len(w)]))


LEADING = 1.06        # line height / font size (comic lettering is set tight)
SIZE_PER_SRC = 0.88   # English font size relative to the source character size
MIN_SIZE = 10        # smallest lettering size on a page of ~1100 px or more; smaller pages scale it down (>= 6 px),
                     # since a reader zooms a small page up: 6 px on a 340 px page is 36 px on a 2000 px screen


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def erode(m, r):
    return cv2.erode(m.astype(np.uint8), disk(r)) > 0 if r > 0 else m.copy()


def dilate(m, r):
    return cv2.dilate(m.astype(np.uint8), disk(r)) > 0 if r > 0 else m.copy()


def dilate_local(m, r):
    """dilate(m, r), computed only in the window around m's pixels (r + 1 px margin): the same mask, without
    running over a whole large page for one block."""
    out = np.zeros(m.shape, bool)
    bb = mask_box(m)
    if bb is None:
        return out
    y0, y1 = max(0, bb[0] - r - 1), min(m.shape[0], bb[1] + r + 1)
    x0, x1 = max(0, bb[2] - r - 1), min(m.shape[1], bb[3] + r + 1)
    out[y0:y1, x0:x1] = dilate(m[y0:y1, x0:x1], r)
    return out


def mask_box(m):
    """(y0, y1, x0, x1) of a mask's True pixels (ends exclusive), or None if it has none."""
    rows = np.flatnonzero(m.any(1))
    if not len(rows):
        return None
    cols = np.flatnonzero(m.any(0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def mask_centre(m):
    """(mean row, mean column) of a mask's True pixels, or None. The same numbers as np.nonzero(m) and .mean()
    over the whole page (the sums are exact integers, divided once), found inside the mask's bounding box."""
    bb = mask_box(m)
    if bb is None:
        return None
    ys, xs = np.nonzero(m[bb[0]:bb[1], bb[2]:bb[3]])
    n = len(ys)
    return (int(ys.sum()) + n * bb[0]) / n, (int(xs.sum()) + n * bb[2]) / n


def window(shape, boxes, pad):
    """The rectangle (y0, y1, x0, x1) around all boxes (y0, y1, x0, x1), grown by pad and clipped to the page.
    Per-balloon steps run in such a window instead of over the whole page: with a margin of zeros (pad) around
    the masks they work on, the result inside is the same as over the whole page, and outside it is empty."""
    return (max(0, min(b[0] for b in boxes) - pad), min(shape[0], max(b[1] for b in boxes) + pad),
            max(0, min(b[2] for b in boxes) - pad), min(shape[1], max(b[3] for b in boxes) + pad))


def lum(c):
    c = np.asarray(c, np.float32)
    return 0.299 * c[..., 0] + 0.587 * c[..., 1] + 0.114 * c[..., 2]


# ------------------------------------------------------------------ measuring the original
def text_tilt(glyph_box: np.ndarray) -> float:
    """Slant of a text block in degrees (counter-clockwise positive). Projection-profile skew detection: the
    glyphs are rotated through candidate angles; at the true slant the lines (or columns) line up, so the
    projection across them is sharpest. A slant is reported only if it is clearly sharper than upright."""
    ys, xs = np.nonzero(glyph_box)
    if len(xs) < 400:
        return 0.0
    if len(xs) > 6000:
        k = np.random.default_rng(0).choice(len(xs), 6000, replace=False)
        xs, ys = xs[k], ys[k]
    x, y = xs - xs.mean(), -(ys - ys.mean())  # y up: counter-clockwise positive

    def sharp(a, axis):
        r = math.radians(a)
        v = (-x * math.sin(r) + y * math.cos(r)) if axis == "h" else (x * math.cos(r) + y * math.sin(r))
        h, _ = np.histogram(v, bins=np.arange(v.min() - 2, v.max() + 3, 2.0))
        return float((h.astype(np.float64) ** 2).sum())

    best = (0.0, 0.0, "h")
    for axis in ("h", "v"):
        base = sharp(0.0, axis)
        for a in range(-35, 36):
            sc = sharp(float(a), axis) / max(base, 1e-9)
            if sc > best[0]:
                best = (sc, float(a), axis)
    sc, a, axis = best
    if sc < 1.25 or abs(a) < 4 or abs(a) >= 34:  # at the edge of the search range the estimate is unreliable
        return 0.0
    return a


def spike_count(mask: np.ndarray) -> int:
    """Number of deep notches in a balloon outline (convexity defects deeper than 6% of its size). A burst
    ("shout") balloon has many spikes; oval, double, chained and thought balloons have few or shallow ones."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0
    c = max(cs, key=cv2.contourArea)
    if len(c) < 10:
        return 0
    hull = cv2.convexHull(c, returnPoints=False)
    try:
        d = cv2.convexityDefects(c, hull)
    except cv2.error:
        return 0
    if d is None:
        return 0
    size = math.sqrt(max(1.0, cv2.contourArea(c)))
    return int((d.reshape(-1, 4)[:, 3] / 256.0 > 0.06 * size).sum())


def spiky_shape(mask: np.ndarray) -> bool:
    return spike_count(mask) >= 6


def jp_char_size(glyph_box: np.ndarray) -> float | None:
    """Size of the source characters from the glyph mask inside the block: widths of the columns (vertical
    text) or heights of the lines (horizontal text). Thin furigana columns/lines are ignored."""
    if glyph_box.sum() < 20:
        return None
    h, w = glyph_box.shape
    vertical = h > w * 1.15
    proj = glyph_box.any(0) if vertical else glyph_box.any(1)
    runs, start = [], None
    for i, v in enumerate(list(proj) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append(i - start)
            start = None
    runs = [r for r in runs if r >= 4]
    if not runs:
        return None
    big = max(runs)
    runs = [r for r in runs if r >= 0.55 * big]  # drop furigana
    return float(np.median(runs))


# ------------------------------------------------------------------ layout
def runs_through(row: np.ndarray, cx: int):
    """Interval [a, b) of True pixels in a mask row that contains column cx (or the nearest run).
    Found from the run boundaries of the row's True positions (it walked pixel by pixel in Python before: half
    the letterer's time on a large page)."""
    xs = np.flatnonzero(row)
    if len(xs) == 0:
        return None
    if not row[cx]:
        cx = int(xs[np.argmin(np.abs(xs - cx))])
    i = int(np.searchsorted(xs, cx))           # xs[i] == cx
    ends = np.flatnonzero(np.diff(xs) != 1)    # k: a run ends at xs[k]
    j = int(np.searchsorted(ends, i))          # runs that end before index i
    a = xs[ends[j - 1] + 1] if j > 0 else xs[0]
    b = xs[ends[j]] if j < len(ends) else xs[-1]
    return int(a), int(b) + 1


_RUNS = {}  # (id(R), cx) -> {row: interval}; an entry goes when its R is freed (an id can then be reused)


def row_run(R, r, cx):
    """runs_through(R[r], cx), remembered per region and centre: fitting tries many sizes and line counts in the
    same region, so the same rows come back again and again (967k calls on a large page)."""
    key = (id(R), cx)
    tab = _RUNS.get(key)
    if tab is None:
        import weakref
        tab = _RUNS[key] = {}
        weakref.finalize(R, _RUNS.pop, key, None)
    if r not in tab:
        tab[r] = runs_through(R[r], cx)
    return tab[r]


def line_intervals(R, y_top, n, lh, cap, cx):
    """For n lines starting at y_top: the horizontal interval each line can use (intersection over the rows the
    capitals actually occupy, so curved bubble edges are respected)."""
    out = []
    H = R.shape[0]
    for i in range(n):
        base = y_top + i * lh + (lh + cap) / 2  # baseline that vertically centres the capitals in the line slot
        r0, r1 = int(math.floor(base - cap - 0.15 * cap)), int(math.ceil(base + 0.15 * cap))
        if r0 < 0 or r1 >= H:
            return None
        a, b = 0, R.shape[1]
        for r in range(r0, r1 + 1):
            iv = row_run(R, r, cx)
            if iv is None:
                return None
            a, b = max(a, iv[0]), min(b, iv[1])
            if b - a <= 0:
                return None
        out.append((a, b, base))
    return out


def break_lines(widths, tokens, space, hyph_w):
    """Balanced line breaking over tokens (text, width, space_before). A line may end inside a word only at a
    hyphenation point (token with space_before False), which costs a penalty and adds a hyphen.
    Splits tokens into len(widths) non-empty lines that each fit their own width; minimises raggedness.
    Returns (list of (i, j) token ranges, cost) or None."""
    n, m = len(widths), len(tokens)
    if m < n:
        return None
    INF = float("inf")
    tw = [t[1] for t in tokens]
    sp = [t[2] for t in tokens]

    def length(i, j):
        L = sum(tw[i:j]) + space * sum(1 for k in range(i + 1, j) if sp[k])
        if j < m and sp[j] is False:
            L += hyph_w
        return L

    best = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[-1] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for k in range(1, n + 1):
        W = widths[k - 1]
        for j in range(k, m - (n - k) + 1):
            for i in range(k - 1, j):
                if best[k - 1][i] == INF:
                    continue
                L = length(i, j)
                if L > W:
                    continue
                if j < m and sp[j] == "":
                    continue  # a symbol glued to its word ("SIR♪") never starts a line
                c = (1 - L / W) ** 2
                if j < m and sp[j] is False:
                    c += 0.9  # hyphenated break: only when nothing better fits
                elif j < m and sp[j] is None:
                    prev = tokens[j - 1][0]  # after a dash: natural; after a hyphen: fine; after a leading "...": last resort
                    c += 0.1 if prev.endswith("\u2014") else 0.3 if prev.endswith("-") else 0.9
                if k == n and n > 1 and L < 0.3 * W:
                    c += 0.6  # orphan on the last line
                if best[k - 1][i] + c < best[k][j]:
                    best[k][j], back[k][j] = best[k - 1][i] + c, i
    if best[n][m] == INF:
        return None
    lines, j = [], m
    for k in range(n, 0, -1):
        i = back[k][j]
        lines.append((i, j))
        j = i
    return lines[::-1], best[n][m]


def typography(text: str) -> str:
    """Comic-lettering typography: curly quotes and apostrophes, em dashes."""
    import re
    # punctuation a translator may carry over from the source: the comic font has no glyphs for it
    t = re.sub(r"(\u2026|\.\.\.)\u3002", r"\1", text)  # "…。" -> "…" (real dots like "......" stay as they are)
    t = t.translate(str.maketrans({"\u3002": ".", "\u3001": ",", "\uff01": "!", "\uff1f": "?", "\uff1a": ":",
                                      "\uff1b": ";", "\uff0c": ",", "\uff08": "(", "\uff09": ")", "\u300c": '"',
                                      "\u300d": '"', "\u300e": '"', "\u300f": '"', "\uff5e": "~", "\u301c": "~",
                                      "\u30fb": "\u00b7", "\u3000": " "}))
    t = t.replace("--", "\u2014")
    t = re.sub(r"(?<=\w)'(?=\w)", "\u2019", t)          # don't, it's
    t = re.sub(r"(^|[\s(\[\u2014])'", "\\1\u2018", t)    # opening single quote
    t = t.replace("'", "\u2019")                          # closing single quote / trailing apostrophe
    out, open_q = [], True
    for ch in t:
        if ch == '"':
            out.append("\u201c" if open_q else "\u201d")
            open_q = not open_q
        else:
            out.append(ch)
    return "".join(out)


def parse_words(text: str):
    """Text -> [(WORD, style)] in capitals. *word* or *several words* marks emphasis (style "e")."""
    import re
    words, emph = [], False
    t = re.sub(r"\*([.,!?\u2026:;\u201d\u2019)]+)", r"\1*", typography(text))  # "*word*." -> "*word.*"
    for w in t.split():
        start, end = w.startswith("*"), w.endswith("*") and len(w) > 1
        w2 = w.strip("*")
        style = "e" if (emph or start) else "n"
        if start and not end:
            emph = True
        if end and not start:
            emph = False
            style = "e"
        if w2:
            words.append((to_upper(w2), style))
    return words


_CHARS = {}
INVISIBLE = {0x200B, 0x200C, 0x200D, 0x2060, 0xFE0E, 0xFE0F, 0xFEFF}  # zero-width marks and emoji selectors


def font_chars(path):
    """The code points a font file has glyphs for (cached)."""
    if path not in _CHARS:
        from fontTools.ttLib import TTFont
        try:
            _CHARS[path] = frozenset(TTFont(path, fontNumber=0, lazy=True).getBestCmap())
        except Exception:
            _CHARS[path] = frozenset()
    return _CHARS[path]


def drawable_runs(text, path):
    """text -> [(run, "m" | "s")]: runs the lettering font (path) draws, and runs only the symbol font has.
    A character neither has is replaced by its compatibility form (NFKC: a full-width letter, a circled digit)
    when the lettering font has that, else dropped. So nothing is ever drawn as a missing-glyph box."""
    import unicodedata
    main = font_chars(path)
    sym = font_chars(FONT_SYMBOLS) if os.path.exists(FONT_SYMBOLS) else frozenset()
    runs, dropped = [], []
    for ch in text:
        if ord(ch) in INVISIBLE:
            continue
        if ord(ch) in main:
            kind, c = "m", ch
        elif ord(ch) in sym:
            kind, c = "s", ch
        else:
            c = unicodedata.normalize("NFKC", ch)
            if not c or not all(ord(x) in main for x in c):
                dropped.append(f"U+{ord(ch):04X}")
                continue
            kind = "m"
        if runs and runs[-1][1] == kind:
            runs[-1][0] += c
        else:
            runs.append([c, kind])
    if dropped:
        print(f"  ! characters no font has, left out: {' '.join(dropped)}")
    return [(t, k) for t, k in runs]


def tokenize(words, font, hyphenate, font_e=None):
    """Words [(word, style)] -> tokens (text, width, space_before, style). space_before is True (a space), False
    (a hyphenation point: a break there adds "-") or None (a break point that needs no hyphen: after a leading
    "...", after an em dash or a written hyphen). With hyphenate, words of 9+ letters are split at their hyphenation points
    (pyphen, en_US) so a line can break inside them."""
    toks = []
    dic = None
    fsym = None
    if hyphenate:
        if LANG == "tr":
            dic = TurkishHyphen()
        else:
            import pyphen
            dic = pyphen.Pyphen(lang="en_US")
    for w, style in words:
        start = len(toks)
        f = font_e if (style == "e" and font_e is not None) else font
        parts = [w]
        if dic is not None and sum(c.isalpha() for c in w) >= 9:  # never hyphenate short words
            parts = dic.inserted(to_lower(w)).split("-")
            # restore the original (upper) case fragment by fragment
            out, k = [], 0
            for prt in parts:
                out.append(w[k:k + len(prt)])
                k += len(prt)
            parts = out if "".join(out) == w else [w]
        if hyphenate == 2 and sum(c.isalpha() for c in w) >= 8:  # emergency, long words only (narrow balloons)
            fine = []
            for prt in parts:
                while len(prt) > 4:
                    fine.append(prt[:3])
                    prt = prt[3:]
                fine.append(prt)
            parts = fine
        for k, prt in enumerate(parts):
            # natural break points that need no hyphen: "...HUH?" -> "..." | "HUH?", "WAIT—WHAT" -> "WAIT—" | "WHAT"
            lead = r"(?<=^\.\.\.)(?=\w)|(?<=^\u2026)(?=\w)|" if len(words) == 1 else ""  # "..." alone: one-word blocks only
            sub = [q for q in re.split(lead + r"(?<=\u2014)(?=\w)|(?<=\w-)(?=\w)", prt) if q]
            for m_, q in enumerate(sub):
                sp0 = (k == 0) if m_ == 0 else None
                for t_, kind in drawable_runs(q, f.path):
                    if kind == "m":
                        toks.append((t_, f.getlength(t_), sp0, style))
                    else:
                        if fsym is None:
                            fsym = ImageFont.truetype(FONT_SYMBOLS, int(font.size))
                        toks.append((t_, fsym.getlength(t_), sp0, "s"))
                    sp0 = ""  # the next run of this piece is glued on: no space, no line break
        if start < len(toks):
            toks[start] = toks[start][:2] + (True,) + toks[start][3:]  # the word's first drawn run follows a space
    return toks


def fit(R, words, size, cx, cy, hyphenate=False):
    """Best layout of words inside region R, or None."""
    font = ImageFont.truetype(lettering_font(), size)
    fonts = {"n": font, "e": font}
    if os.path.exists(emphasis_font()):
        fonts["e"] = ImageFont.truetype(emphasis_font(), size)
    if os.path.exists(FONT_SYMBOLS):
        fonts["s"] = ImageFont.truetype(FONT_SYMBOLS, size)
    space = font.getlength(" ")
    hyph_w = font.getlength("-")
    toks = tokenize(words, font, hyphenate, fonts["e"])
    cap = -font.getbbox("H", anchor="ls")[1]
    lh = size * LEADING
    ys = np.flatnonzero(R.any(1))
    if len(ys) == 0:
        return None
    rh = ys[-1] - ys[0] + 1
    best = None
    for n in range(1, len(toks) + 1):
        if n * lh > rh:
            break
        for off in (0.0, -0.06, 0.06, -0.12, 0.12):
            y_top = cy - n * lh / 2 + off * rh
            iv = line_intervals(R, y_top, n, lh, cap, cx)
            if iv is None:
                continue
            res = break_lines([b - a for a, b, _ in iv], toks, space, hyph_w)
            if res is None:
                continue
            lines, cost = res
            cost += 0.8 * abs(off)  # prefer the optical centre
            if best is None or cost < best[0]:
                txt = []
                for k, (i, j) in enumerate(lines):
                    segs, x = [], 0.0  # [(text, style, x offset)]: runs of one style, spaces between words
                    for q in range(i, j):
                        t, w, sp, st = toks[q]
                        if q > i and sp:
                            x += space
                        if segs and segs[-1][1] == st and not (q > i and sp):
                            segs[-1] = (segs[-1][0] + t, st, segs[-1][2])   # continue a hyphenated word
                        elif segs and segs[-1][1] == st:
                            segs[-1] = (segs[-1][0] + " " + t, st, segs[-1][2])
                        else:
                            segs.append((t, st, x))
                        x += w
                    if j < len(toks) and toks[j][2] is False:
                        segs[-1] = (segs[-1][0] + "-", segs[-1][1], segs[-1][2])
                        x += hyph_w
                    # recompute exact width per segment (kerning/spaces measured in each segment's font)
                    x = segs[-1][2] + fonts[segs[-1][1]].getlength(segs[-1][0])
                    txt.append((segs, iv[k], x))
                best = (cost, n, txt)
        if best is not None and n > best[1] + 2:
            break
    if best is None:
        return None
    return {"size": size, "lines": best[2], "font": font, "fonts": fonts}


# ------------------------------------------------------------------ page
def load_blocks(stem, script):
    """Text blocks of a page. Boxes are grouped automatically (group.py: one block per utterance); each block
    takes the script text of the crops it contains. With LETTER_GROUPS=hand the script's own grouping is used."""
    boxes = {b["file"]: b["box"] for b in json.loads((CROPS / stem / "boxes.json").read_text())}
    if os.environ.get("LETTER_GROUPS") == "hand":
        groups = [{"files": blk["files"]} for blk in script["blocks"]]
    else:
        from group import group_blocks
        groups = group_blocks(stem)
    f2b = {}
    for k, blk in enumerate(script["blocks"]):
        for f in blk["files"]:
            f2b.setdefault(f, k)
    # a script block whose crops fall into several groups belongs to one of them only (the group holding most of
    # its crops, the first in reading order on a tie); otherwise its text would be lettered twice
    hold = {}
    for gi, g in enumerate(groups):
        for f in g["files"]:
            if f in f2b:
                hold.setdefault(f2b[f], {}).setdefault(gi, 0)
                hold[f2b[f]][gi] += 1
    home = {k: max(c, key=lambda gi: (c[gi], -gi)) for k, c in hold.items()}
    # crops the script says the eraser kept (a sound effect in a group with a name tag): still on the page as
    # drawn, so the group's English goes where its other crops were, not across both
    kept = {f for blk in script.get("skipped", []) if "kept by the eraser" in blk.get("skip", "") for f in blk["files"]}
    blocks = []
    for gi, g in enumerate(groups):
        ks = []
        for f in g["files"]:
            k = f2b.get(f)
            if k is not None and k not in ks and home[k] == gi:
                ks.append(k)
        if not ks:
            if any(f in f2b for f in g["files"]):
                print(f"  ! {stem}: group {g['files']} has no text of its own (its script block went to another group)")
            continue  # no text for this block (not in the script: e.g. the other half of a spread)
        files = [f for f in g["files"] if f not in kept] or g["files"]
        bs = [boxes[f] for f in files]
        x0, y0 = min(b[0] for b in bs), min(b[1] for b in bs)
        x1, y1 = max(b[2] for b in bs), max(b[3] for b in bs)
        blocks.append({"box": [max(0, int(x0)), max(0, int(y0)), int(math.ceil(x1)), int(math.ceil(y1))],
                       "text": " ".join(script["blocks"][k]["text"] for k in ks), "files": files})
    return blocks


def source_char_size(stem, files, boxes):
    """Size of the source characters from the OCR: the block's area over its number of characters (a cell per
    character, with room between lines or columns). Unlike the glyph-mask measure it holds up on low-resolution
    pages, where the mask merges neighbouring columns into one blob. None without routed OCR for the page."""
    f = CROPS / stem / "ocr_routed.json"
    if not f.exists():
        return None
    r = json.loads(f.read_text())

    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    def inter(a, b):
        return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    keep = []  # a crop inside a bigger crop of the same block repeats its text
    for x in sorted((x for x in files if x in r), key=lambda x: -area(boxes[x])):
        if not any(inter(boxes[x], boxes[k]) >= 0.85 * area(boxes[x]) for k in keep):
            keep.append(x)
    n = sum(len("".join(r[x]["text"].split())) for x in keep)
    if n == 0:
        return None
    a = area([min(boxes[x][0] for x in keep), min(boxes[x][1] for x in keep),
              max(boxes[x][2] for x in keep), max(boxes[x][3] for x in keep)])
    return math.sqrt(a / (1.4 * n))


def letter_page(stem, script, page_size_override=None, measured=None, measure_only=False):
    """Letter one page. measured: a dict shared by the two passes of a chapter run, holding each block's largest
    fitting size (the expensive search) so the second pass reuses it. measure_only: stop once the page size is
    known and return (None, page_size); page_size is None when no block fits."""
    if script.get("lang", "en") not in LANGS:  # the comic fonts have no CJK glyphs: every balloon would keep its source
        raise ValueError(f"{stem}: only {', '.join(LANGS)} can be lettered, this script is {script['lang']!r}")
    set_language(script.get("lang", "en"))
    det = json.loads((DET / f"{stem}.json").read_text())
    orig = np.asarray(Image.open(PAGES / det["page"]).convert("RGB"))
    erased = np.asarray(Image.open(ERASE / f"{stem}.ours.png").convert("RGB"))
    glyph = np.asarray(Image.open(DET / f"{stem}.glyphs.png")) > 0
    npz = np.load(DET / f"{stem}.masks.npz")
    H, W = glyph.shape
    min_size = min(MIN_SIZE, max(6, int(H / 110)))
    bubbles = [npz[x["mask_id"]].astype(bool) for x in det["koharu"] if x["cls"] == "bubble" and "mask_id" in x]
    panels = [x["box"] for x in det["koharu"] if x["cls"] == "panel"]
    ogk_bubbles = [x["box"] for x in det["ogkalu"] if x["cls"] == "bubble"]
    blocks = load_blocks(stem, script)
    boxes_all = {x["file"]: x["box"] for x in json.loads((CROPS / stem / "boxes.json").read_text())}

    # 1) which bubble each block belongs to; measure the source characters and colours
    for b in blocks:
        x0, y0, x1, y1 = b["box"]
        area = max(1, (x1 - x0) * (y1 - y0))
        scores = [bm[y0:y1, x0:x1].sum() / area for bm in bubbles]
        k = int(np.argmax(scores)) if scores else -1
        b["bubble"] = k if k >= 0 and scores[k] >= 0.45 else None
        gb = glyph[y0:y1, x0:x1]
        b["jp"] = jp_char_size(gb)
        core = erode(gb, 1) if erode(gb, 1).sum() > 20 else gb
        px = orig[y0:y1, x0:x1][core]
        b["color"] = np.median(px, 0) if len(px) else np.array([20, 20, 20], np.float32)
        ring = dilate(gb, 4) & ~dilate(gb, 1)
        b["ring"] = np.median(orig[y0:y1, x0:x1][ring], 0) if ring.any() else None
        if b["ring"] is not None and len(px) >= 20:
            # at low resolution the glyph mask covers whole letter shapes, so the median mixes the strokes with the
            # background between them (white caption letters on a black band came out grey). The text colour is
            # then the glyph pixels farthest from the surroundings; crisp masks (median ~ those pixels) keep theirs.
            dist = np.abs(px.astype(np.float32) - b["ring"]).max(1)
            far = np.median(px[dist >= np.percentile(dist, 60)], 0)
            # ...but hollow lettering (white letters drawn with a black outline, common in sound effects) has its
            # contrasting pixels at the edge of the mask, not in its core: there the median is closer to the truth
            sub = orig[y0:y1, x0:x1].astype(np.float32)
            edge, core2 = gb & ~erode(gb, 2), erode(gb, 2)
            thr = 0.5 * float(dist.max())

            def far_share(m):
                return float((np.abs(sub[m] - b["ring"]).max(1) > thr).mean()) if m.any() else 0.0
            hollow = far_share(edge) > far_share(core2) + 0.25
            if not hollow and abs(lum(b["color"]) - lum(b["ring"])) < 0.6 * abs(lum(far) - lum(b["ring"])):
                b["color"] = far
        b["tilt"] = text_tilt(gb)

    sizes = [SIZE_PER_SRC * b["jp"] for b in blocks if b["jp"]]
    base = float(np.median(sizes)) if sizes else H / 55
    for b in blocks:
        # signs, titles and big shouts: source letters much larger than the page's text. They may be set larger
        # than dialogue and do not count towards the page's dialogue size. Two independent estimates must agree,
        # since each fails in its own way: area per OCR character (too big when the OCR under-reads a dense block)
        # and area per glyph shape in the mask (too big when the mask merges letters, at low resolution).
        cs = source_char_size(stem, b["files"], boxes_all)
        x0, y0, x1, y1 = b["box"]
        n_cc, _, st_cc, _ = cv2.connectedComponentsWithStats(glyph[y0:y1, x0:x1].astype(np.uint8))
        shapes = int((st_cc[1:, cv2.CC_STAT_AREA] >= 8).sum())
        cs_cc = math.sqrt((x1 - x0) * (y1 - y0) / (1.4 * shapes)) if shapes else None
        b["src"] = SIZE_PER_SRC * min(cs, cs_cc) if cs and cs_cc else None
        b["big"] = bool(b["src"] and b["src"] >= 1.6 * base)

    # space allocation: every page pixel belongs to the nearest text block (by distance to its original box),
    # so expanded regions of neighbouring blocks can never overlap
    # (running minimum: same result as an argmin over a stack of all distance maps, ties to the earlier block,
    # but memory for one map instead of one per block)
    owner, best_d = None, None
    for i, b in enumerate(blocks):
        mk = np.ones((H, W), np.uint8)
        x0, y0, x1, y1 = b["box"]
        mk[y0:y1, x0:x1] = 0
        d = cv2.distanceTransform(mk, cv2.DIST_L2, 3)
        if owner is None:
            owner, best_d = np.zeros((H, W), np.int64), d
        else:
            closer = d < best_d
            owner[closer] = i
            best_d = np.where(closer, d, best_d)

    # bubbles the detector missed: in the erased page, the plain area around the text enclosed by a drawn
    # outline (flood region bounded by edges) is a balloon if it is compact and uniform in colour
    gray = cv2.cvtColor(erased, cv2.COLOR_RGB2GRAY)
    edges = cv2.dilate(cv2.Canny(gray, 40, 120), disk(1)) > 0

    page_cc = {}

    def traced_balloon(b):
        x0, y0, x1, y1 = b["box"]
        area_box = (x1 - x0) * (y1 - y0)
        # the second detector (ogkalu) often finds balloons the first one missed. Inside its box the balloon
        # is traced with the box as a wall, because balloons that run into the white gutter between panels
        # would otherwise leak into the whole page margin. Compact CJK text is much smaller than its balloon,
        # so the traced shape may be as large as that box. Without a hint, a balloon hugs its text.
        cxt, cyt = (x0 + x1) / 2, (y0 + y1) / 2
        hint = [q for q in ogk_bubbles if q[0] <= cxt <= q[2] and q[1] <= cyt <= q[3]]
        q = min(hint, key=lambda q: (q[2] - q[0]) * (q[3] - q[1])) if hint else None
        # the work is done in a window C that holds the traced shape with 12 px to spare (the closing below
        # reaches 10 px), which gives the same shape as tracing over the whole page
        if q is not None:
            qw, qh = q[2] - q[0], q[3] - q[1]
            wy0, wy1 = max(0, int(q[1] - 0.03 * qh)), min(H, int(q[3] + 0.03 * qh))
            wx0, wx1 = max(0, int(q[0] - 0.03 * qw)), min(W, int(q[2] + 0.03 * qw))
            if wy1 <= wy0 or wx1 <= wx0:
                return None
            C = window((H, W), [(wy0, wy1, wx0, wx1)], 12)
            free = np.zeros((C[1] - C[0], C[3] - C[2]), bool)  # free pixels inside the wall only
            free[wy0 - C[0]:wy1 - C[0], wx0 - C[2]:wx1 - C[2]] = ~edges[wy0:wy1, wx0:wx1]
            n, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        else:
            if "lab" not in page_cc:  # without a wall every block traces in the same page-wide components
                page_cc["lab"] = cv2.connectedComponents((~edges).astype(np.uint8), connectivity=4)[1]
            C, lab = (0, H, 0, W), page_cc["lab"]
        inner = lab[max(y0, C[0]) - C[0]:min(y1, C[1]) - C[0], max(x0, C[2]) - C[2]:min(x1, C[3]) - C[2]]
        vals, cnt = np.unique(inner[inner > 0], return_counts=True)
        if len(vals) == 0:
            return None
        comp = lab == vals[np.argmax(cnt)]
        if q is None:  # the shape's own window
            cb = mask_box(comp)
            C2 = window((H, W), [cb], 12)
            comp = comp[C2[0]:C2[1], C2[2]:C2[3]]
            C = C2
        limit = 1.3 * qw * qh if q is not None else 3 * area_box

        def sized(comp):
            """A shape of a balloon's size that stays clear of the page's edge: its box in C, else None."""
            cy0, cy1, cx0, cx1 = mask_box(comp)
            # the inside is at least 80% of the text's box, or half of it for a balloon several letters across: a
            # balloon its text fills (vertical text in a thought cloud) has an inside smaller than the detector's
            # box, which reaches into the outline (0.67-0.73, ~150 px across, measured 2026-11-07). Small name
            # labels trace to 0.51-0.66 of their box but are only one letter high and are better set as free text
            lo = 0.5 if min(cy1 - cy0, cx1 - cx0) >= 4 * base else 0.8
            if not (lo * area_box <= comp.sum() <= limit):
                return None
            if cy0 + C[0] == 0 or cx0 + C[2] == 0 or cy1 + C[0] == H or cx1 + C[2] == W:
                return None
            return cy0, cy1, cx0, cx1
        if sized(comp) is None:
            return None
        sub = erased[C[0]:C[1], C[2]:C[3]]
        if float(lum(sub[comp]).std()) > 18:  # art, not a balloon interior...
            # ...or a balloon with a soft edge: with no outline for the edges to follow, the flood took the picture
            # around it too (a white cloud on a pale sky; its English was then set as free text, wider than the
            # balloon). Inside the second detector's box the balloon is the area of the erased text's own colour
            # around the text: the same shape for any tolerance from 8 to 30 on that page
            if q is None:
                return None
            col = np.median(erased[y0:y1, x0:x1].reshape(-1, 3), 0).astype(np.int16)
            like = np.zeros(comp.shape, bool)
            like[wy0 - C[0]:wy1 - C[0], wx0 - C[2]:wx1 - C[2]] = \
                np.abs(erased[wy0:wy1, wx0:wx1].astype(np.int16) - col).max(2) < 16
            lab = cv2.connectedComponents(like.astype(np.uint8), connectivity=4)[1]
            inner = lab[max(y0, C[0]) - C[0]:min(y1, C[1]) - C[0], max(x0, C[2]) - C[2]:min(x1, C[3]) - C[2]]
            vals, cnt = np.unique(inner[inner > 0], return_counts=True)
            if len(vals) == 0:
                return None
            comp = lab == vals[np.argmax(cnt)]
            if sized(comp) is None:
                return None
        g = glyph[y0:y1, x0:x1]
        if g.sum() > 20:
            gy0, gy1, gx0, gx1 = max(y0, C[0]), min(y1, C[1]), max(x0, C[2]), min(x1, C[3])
            near = dilate(comp, 3)[gy0 - C[0]:gy1 - C[0], gx0 - C[2]:gx1 - C[2]]
            if (near & glyph[gy0:gy1, gx0:gx1]).sum() < 0.85 * g.sum():
                return None  # the shape does not enclose this text: a patch of the drawing, not its balloon
        filled = np.zeros((H, W), bool)
        filled[C[0]:C[1], C[2]:C[3]] = cv2.morphologyEx(comp.astype(np.uint8), cv2.MORPH_CLOSE, disk(5)) > 0
        return filled

    # 2) the region each block may use
    def caption_box(b, pan):
        """The flat, non-paper area a free block's text sits in (its erased box is one uniform colour, not
        white): the rectangle of that colour around the text, inside the block's panel and clear of other
        text still on the page, minus a margin; else None."""
        x0, y0, x1, y1 = b["box"]
        sub = erased[y0:y1, x0:x1].reshape(-1, 3).astype(np.int16)
        if len(sub) < 20:
            return None
        col = np.median(sub, 0)
        if lum(col) > 200 or (np.abs(sub - col).max(1) < 25).mean() < 0.9:
            return None  # paper, or not one colour (art): the box-based region stays
        like = (np.abs(erased.astype(np.int16) - col.astype(np.int16)).max(2) < 25)
        there = glyph & ~like  # source text that is still on the erased page: never read, or kept (a sound effect)
        if pan:
            p = min(pan, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
            lim = np.zeros_like(like)
            lim[max(0, int(p[1])):int(p[3]), max(0, int(p[0])):int(p[2])] = True
            like &= lim
        n, lab = cv2.connectedComponents(like.astype(np.uint8), connectivity=4)
        ids, cnt = np.unique(lab[y0:y1, x0:x1], return_counts=True)
        cnt, ids = cnt[ids > 0], ids[ids > 0]
        if not len(ids):
            return None
        band = binary_fill_holes(lab == ids[np.argmax(cnt)])
        if band.sum() > 0.25 * H * W:
            return None  # the colour is all over the page: where the band ends can't be told from it
        # the band or panel itself is the rectangle of that colour around the text: as wide as the colour runs
        # beside the text, then up and down while a row is still all that colour. The colour often runs on into
        # the artwork (a black subtitle strip under a dark picture), and that is not the text's area: with it the
        # margin was taken from the whole shape (49 px for a 64 px strip) and the lines were centred on its
        # middle, so the English was set up in the picture, or nothing fitted and the source text stayed
        full = 0.97
        col_ok = band[y0:y1].mean(0) >= full
        # ...a break of about a character is not where the band ends: a thin line beside a subtitle, a patch the
        # eraser left at the text's end (on 240 subtitle lines the breaks were 1-2 px, 25 px, or over 200 px)
        gap = int(round(1.5 * (b["jp"] or min(x1 - x0, y1 - y0))))
        col_ok = cv2.morphologyEx(col_ok.astype(np.uint8)[None, :], cv2.MORPH_CLOSE,
                                  np.ones((1, gap + 1), np.uint8))[0] > 0
        # ...but other text still on the page is: a second sentence in the same strip that was never read (the
        # English was centred in the strip, on top of it), a sound the eraser kept. Its letters are holes in the
        # band's colour, so the band itself does not show them. A line of text is the glyph pixels left on the
        # erased page that run on for more than that character and a half, along a row or down a column; less
        # is the patch at the text's end again
        text = np.zeros_like(band)
        for kernel in (np.ones((1, gap + 1), np.uint8), np.ones((gap + 1, 1), np.uint8)):
            run = cv2.morphologyEx(there.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
            text |= cv2.morphologyEx(run, cv2.MORPH_OPEN, kernel) > 0
        col_ok &= ~text[y0:y1].any(0)
        a, c = x0, x1
        while a > 0 and col_ok[a - 1]:
            a -= 1
        while c < W and col_ok[c]:
            c += 1
        row_ok = (band[:, a:c].mean(1) >= full) & ~text[:, a:c].any(1)
        t, u = y0, y1
        while t > 0 and row_ok[t - 1]:
            t -= 1
        while u < H and row_ok[u]:
            u += 1
        if (u - t) * (c - a) < 2 * max(1, (x1 - x0) * (y1 - y0)):
            return None  # hardly more than the text's own box
        rect = np.zeros_like(band)
        rect[t:u, a:c] = True  # the whole rectangle: a stray pixel or a thin mark in it does not split the lines
        return erode(rect, max(4, int(round(0.12 * min(u - t, c - a)))))

    near = {}

    def near_bubbles():
        """Every balloon grown by 20 px, once per page (the union's dilation is the union of the dilations)."""
        if "m" not in near:
            u = np.zeros(bubbles[0].shape, bool)
            for bb in bubbles:  # one at a time: stacking them all would take n x the page in RAM
                u |= bb
            near["m"] = dilate(u, 20)
        return near["m"]

    def free_region(i, b):
        # free text: Japanese columns are tall and narrow; English needs width. Grow the box sideways
        # within its panel and its share of the page, away from every balloon.
        x0, y0, x1, y1 = b["box"]
        w, h = x1 - x0, y1 - y0
        cxb = (x0 + x1) / 2
        nw = max(w * 1.6, min(1.15 * h, 3.5 * w), 2.2 * h if w > h else 0)  # English needs width
        nx0, nx1 = int(cxb - nw / 2), int(cxb + nw / 2)
        ny0, ny1 = int(y0 - 0.03 * h), int(y1 + 0.03 * h)
        pan = [p for p in panels if p[0] <= cxb <= p[2] and p[1] <= (y0 + y1) / 2 <= p[3]]
        if pan:
            p = min(pan, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
            nx0, ny0 = max(nx0, int(p[0]) + 8), max(ny0, int(p[1]) + 8)
            nx1, ny1 = min(nx1, int(p[2]) - 8), min(ny1, int(p[3]) - 8)
        R = np.zeros((H, W), bool)
        R[max(0, ny0):min(H, ny1), max(0, nx0):min(W, nx1)] = True
        R[y0:y1, x0:x1] = True
        if bubbles:
            R &= ~near_bubbles()
        R &= owner == i
        # a caption box (a black band, a coloured panel: one flat colour that isn't paper) is the block's area:
        # the detector's box only covers the source letters ("そう" in a band as wide as the panel)
        cb = caption_box(b, pan)
        if cb is not None and (cb & (owner == i)).sum() > R.sum():
            return cb & (owner == i)
        # on plain paper, keep clear of drawings (ink that survived erasing); over art the outline handles it
        sub = erased[R]
        if len(sub) and lum(np.median(sub, 0)) > 215 and float(lum(sub).std()) < 40:
            ink = (gray < 150) & R
            R2 = R & ~dilate(ink, 7)
            if R2.sum() >= 0.5 * R.sum():  # if drawings fill the area, use it anyway (with an outline)
                R = R2
        return R

    from scipy.ndimage import binary_fill_holes
    bub_box = {}
    for i, b in enumerate(blocks):
        bm = bubbles[b["bubble"]] if b["bubble"] is not None else traced_balloon(b)
        if b["bubble"] is not None:
            if b["bubble"] not in bub_box:
                bub_box[b["bubble"]] = mask_box(bm)
            bb = bub_box[b["bubble"]]
        elif bm is not None:
            bb = mask_box(bm)
        if bm is not None:
            # margin from the balloon's own thickness where the text sits (its inscribed radius there), not from
            # the mask's bounding box, which a tail or a connector to the next balloon can make much larger.
            # For an ordinary oval this equals the old 7% of the short side.
            # (Each step below runs in a window around the balloon and its text; see window().)
            x0_, y0_, x1_, y1_ = b["box"]
            if y1_ > y0_ and x1_ > x0_:
                bx = (y0_, y1_, x0_, x1_)
                D = window((H, W), [bb, bx], 2)  # the 5x5 distance mask steps up to 2 px: a 2 px margin of zeros
                dt = cv2.distanceTransform(bm[D[0]:D[1], D[2]:D[3]].astype(np.uint8), cv2.DIST_L2, 5)
                r_in = float(dt[max(y0_, D[0]) - D[0]:min(y1_, D[1]) - D[0],
                                max(x0_, D[2]) - D[2]:min(x1_, D[3]) - D[2]].max())
            else:
                r_in = 0.0
            m_box = 0.07 * min(bb[1] - bb[0], bb[3] - bb[2])
            m = max(4, int(round(min(m_box, 0.14 * r_in) if r_in > 0 else m_box)))
            if b["bubble"] is not None:
                # the detector's mask can stop short of the balloon's own text (a balloon opening into the page
                # margin, an "!" left out as a hole): the balloon contains the area its text occupied (now
                # erased to the balloon colour) and has no holes
                x0, y0, x1, y1 = b["box"]
                bx = (y0, min(y1, H), x0, min(x1, W))
                V = window((H, W), [bb, (bx[0] - m - 4, bx[1] + m + 4, bx[2] - m - 4, bx[3] + m + 4)], 1)
                bmw = bm[V[0]:V[1], V[2]:V[3]]
                gt = np.zeros_like(bmw)
                gt[bx[0] - V[0]:bx[1] - V[0], bx[2] - V[2]:bx[3] - V[2]] = glyph[bx[0]:bx[1], bx[2]:bx[3]]
                inner = bmw & ~dilate(gt, 3)
                if inner.sum() > 50 and gt.any():
                    ew = erased[V[0]:V[1], V[2]:V[3]]
                    col = np.median(ew[inner], 0).astype(np.float32)
                    like = np.abs(ew.astype(np.float32) - col).max(2) < 30
                    # grow only through balloon-coloured pixels connected to the detected shape: never across
                    # the outline into a neighbouring balloon
                    cand = (bmw | (dilate(gt, m + 4) & like)).astype(np.uint8)
                    n2, lab2 = cv2.connectedComponents(cand, connectivity=4)
                    keep = np.unique(lab2[bmw])
                    bm = np.zeros((H, W), bool)
                    bm[V[0]:V[1], V[2]:V[3]] = binary_fill_holes(np.isin(lab2, keep[keep > 0]))
                    bb = mask_box(bm)
                # ...and can miss part of the balloon itself (a lobe that runs into the page margin): the traced
                # interior (flood fill inside the second detector's box) completes it when the two agree
                tb = traced_balloon(b)
                if tb is not None and (tb & bm).sum() >= 0.6 * tb.sum():
                    bm = bm | tb
                    bb = mask_box(bm)
            E = window((H, W), [bb], m + 2)  # erosion by m: a margin of zeros wider than m
            b["R"] = np.zeros((H, W), bool)
            b["R"][E[0]:E[1], E[2]:E[3]] = erode(bm[E[0]:E[1], E[2]:E[3]], m) & (owner[E[0]:E[1], E[2]:E[3]] == i)
            b["kind"] = "bubble" if b["bubble"] is not None else "traced"
        else:
            b["R"] = free_region(i, b)
            b["kind"] = "free"
        # shouting: a burst balloon, or a short exclamation; it is set bigger and bolder
        b["spikes"] = spike_count(bm) if bm is not None else 0
        b["spiky"] = b["spikes"] >= 6
        t = b["text"]
        b["loud"] = any(q in t for q in ("!!", "?!", "!?", "！！", "？！")) and len(t.split()) <= 8
        b["shout"] = b["spiky"] or b["loud"]
        # slanted text (signs, captions set at an angle): fit it in a straightened frame, draw it back slanted
        b["R_page"], b["rot"] = b["R"], None
        letters = sum(ch.isalpha() for ch in b["text"])
        if b["kind"] == "free" and 4 <= abs(b["tilt"]) <= 35 and letters >= 4:
            x0, y0, x1, y1 = b["box"]
            c0 = ((x0 + x1) / 2, (y0 + y1) / 2)
            Mr = cv2.getRotationMatrix2D(c0, -b["tilt"], 1.0)
            b["R"] = cv2.warpAffine(b["R"].astype(np.uint8), Mr, (W, H), flags=cv2.INTER_NEAREST) > 0
            b["rot"] = (c0, b["tilt"])

    # 3) sizing in two passes: largest size each block can take, then one page size for all of them
    def do_fit(b, size, lv):
        return fit(b["R"], b["words"], size, b["cx"], b["cy"], hyphenate=lv)

    def max_size(b, lv, hi, lo=None):
        lo = min_size if lo is None else lo
        c = mask_centre(b["R"])
        if c is None:
            return None
        b["cy"], b["cx"] = c[0], int(round(c[1]))
        for sz in range(int(round(hi)), lo - 1, -1):
            if do_fit(b, sz, lv):
                return sz
        return None

    hi = base * 1.3

    def hi_b(b):
        h = hi * (1.6 if b.get("shout") else 1.0)  # a shout may fill its burst balloon
        return max(h, min(0.85 * b["src"], 2.5 * base)) if b.get("big") else h
    for i, b in enumerate(blocks):
        b["words"] = parse_words(b["text"])
        key = f"{b['box']}|{b['text']}"
        if measured is not None and key in measured:  # same region and text: the same result as the search
            b["max"] = measured[key]
            c = mask_centre(b["R"])
            if c is not None:
                b["cy"], b["cx"] = c[0], int(round(c[1]))
            continue
        b["max"] = max_size(b, 0, hi_b(b))
        if measured is not None:
            measured[key] = b["max"]
    dialogue = [b["max"] for b in blocks if b["max"] and 3 <= len(b["words"]) <= 40 and not b["big"]]
    # one size for the page's dialogue: what a typical balloon allows. With fewer than three dialogue blocks a
    # single tight balloon would set it for everything, so the source lettering size (base) votes as a prior
    pool = dialogue + [base] * max(0, 3 - len(dialogue))
    page_size = float(np.percentile(pool, 50))
    page_size = min(page_size, base * 1.25)
    if measure_only:
        return None, (page_size if any(b["max"] for b in blocks) else None)
    if page_size_override:  # chapter-wide size: every page of a chapter is set at the same size
        page_size = float(page_size_override)
    target = page_size * 1.06
    for b in blocks:
        b["hyph"] = 0
        m0 = b["max"]
        if m0 is not None and m0 >= 0.85 * page_size:
            continue  # fits at (near) page size without hyphens: never hyphenate
        for lv in (1, 2):  # dictionary hyphens first; 3-letter chunks only if still nothing fits
            m = max_size(b, lv, target, (m0 or min_size - 1) + 2)
            if m is not None:
                b["max"], b["hyph"] = m, lv
                break
            if m0 is not None:
                break  # level 2 is only for blocks that do not fit at all
    for i, b in enumerate(blocks):
        if b["max"] is None and b["kind"] != "free":  # nothing fits in the balloon even with hyphens
            b["R"], b["kind"], b["hyph"] = free_region(i, b), "free", 0
            b["R_page"], b["rot"] = b["R"], None  # background and outline are judged on the region actually used
            b["max"] = max_size(b, 0, hi_b(b))

    def final_layout(b, size):
        for lv in sorted({b["hyph"], 2}):
            lay = do_fit(b, size, lv)
            if lay:
                return lay
        return None

    layout = []
    canvas = Image.fromarray(erased.copy())
    draw = ImageDraw.Draw(canvas)

    def keep_source(b):
        """No English fits this block: put its original text back (the pixels the eraser changed around it)
        rather than leave an erased, empty balloon."""
        x0, y0, x1, y1 = b["box"]
        X0, Y0, X1, Y1 = max(0, x0 - 6), max(0, y0 - 6), min(W, x1 + 6), min(H, y1 + 6)
        o, e = orig[Y0:Y1, X0:X1], erased[Y0:Y1, X0:X1]
        changed = np.abs(o.astype(np.int16) - e.astype(np.int16)).max(-1) > 0
        patch = np.asarray(canvas)[Y0:Y1, X0:X1].copy()
        patch[changed] = o[changed]
        canvas.paste(Image.fromarray(patch), (X0, Y0))
        layout.append({"box": b["box"], "kind": "source-kept", "size": 0, "max": None, "base": round(base, 1),
                       "page_size": round(page_size, 1), "lines": [], "outline": None,
                       "crossing": 0, "shout": False, "spikes": 0, "tilt": 0, "tight": False, "color": [],
                       "src_size": None})
    for i, b in enumerate(blocks):
        if b["max"] is None:
            ys_, xs_ = np.nonzero(b["R"])
            dims = (int(np.ptp(xs_)) + 1, int(np.ptp(ys_)) + 1, int(b["R"].sum())) if len(ys_) else (0, 0, 0)
            print(f"  ! no fit: {b['text'][:40]!r} kind={b['kind']} region w,h,px={dims}; original text kept")
            keep_source(b)
            continue
        size = int(min(b["max"], round(page_size * (1.6 if b["spiky"] else 1.25 if b["shout"] else 1.06))))
        src = b["src"]
        if src and src >= 1.6 * page_size:
            # a sign, a title or a big shout: its source letters are much larger than the dialogue's, so the English
            # follows them instead of the page's dialogue size (still never beyond what fits)
            size = int(min(b["max"], max(size, round(min(0.85 * src, 2.5 * page_size)))))
        lay = final_layout(b, size)
        if lay is None and size != b["max"]:  # the final size was never tested on its own; the max is known to fit
            size = b["max"]
            lay = final_layout(b, size)
        if lay is None and b["kind"] != "free":  # its text is already erased: set it next to the balloon, not nowhere
            b["R"], b["kind"], b["hyph"] = free_region(i, b), "free", 0
            b["R_page"], b["rot"] = b["R"], None
            m = max_size(b, 0, hi_b(b))
            if m is not None:
                b["max"] = m
                size = int(min(m, round(page_size * (1.6 if b["spiky"] else 1.25 if b["shout"] else 1.06))))
                lay = final_layout(b, size) or (final_layout(b, m) if m != size else None)
                size = size if lay is None or lay["size"] == size else m
        if lay is None:
            print(f"  ! no layout at {size} px: {b['text'][:40]!r} kind={b['kind']}; original text kept")
            keep_source(b)
            continue
        cx = b["cx"]
        # colours: keep the original text colour; outline if the original had one or the text is over art
        tc = tuple(int(v) for v in b["color"])
        bgpx = erased[b["R_page"]]
        bg = np.median(bgpx, 0)
        busy = float(lum(bgpx).std())
        outline = None
        if b["ring"] is not None and abs(lum(b["ring"]) - lum(tc)) > 80 and abs(lum(b["ring"]) - lum(bg)) > 18:
            outline = tuple(int(v) for v in b["ring"])
        elif b["kind"] == "free" and (busy > 22 or abs(lum(bg) - lum(tc)) < 90):
            outline = (255, 255, 255) if lum(tc) < 128 else (0, 0, 0)
        # where will the letters land? if drawn lines (panel art, speed lines, screentone) pass behind them,
        # give the text a white (or black) halo so it stays readable, the way scanlators do
        pos = []  # (text, x, y, font): runs of text on their baselines
        # one centre axis for all lines (as a letterer sets them): the balloon centre, shifted just enough that
        # every line fits centred on it; only if no common axis exists is each line clamped on its own
        lo = max(a + lw / 2 for _, (a, bb, _), lw in lay["lines"])
        hi_ax = min(bb - lw / 2 for _, (a, bb, _), lw in lay["lines"])
        axis = min(max(cx, lo), hi_ax) if lo <= hi_ax else cx
        for segs, (a, bb, base_y), lw in lay["lines"]:
            xl = min(max(axis - lw / 2, a), bb - lw)  # line centred on the axis, inside its interval
            for t, st, off in segs:
                pos.append((t, xl + off, base_y, lay["fonts"][st]))
        foot = Image.new("L", (W, H), 0)
        fd = ImageDraw.Draw(foot)
        for text, x, y, fnt in pos:
            fd.text((x, y), text, font=fnt, fill=255, anchor="ls")
        if b["rot"]:  # footprint back in page coordinates
            foot = foot.rotate(b["rot"][1], center=b["rot"][0], resample=Image.NEAREST)
        text_box = foot.getbbox()  # where the letters are on the page (the desktop app outlines it in Edit text)
        foot = dilate_local(np.asarray(foot) > 0, max(2, size // 6))
        under = erased[foot]
        crossing = int((np.abs(lum(under) - lum(bg)) > 60).sum()) if len(under) else 0  # line-art pixels
        if outline is None and crossing > max(12, 0.002 * len(under)):
            outline = (255, 255, 255) if lum(tc) < 128 else (0, 0, 0)
        if outline:
            sw = max(2, int(round((0.16 if b["kind"] == "free" else 0.13) * size)))
            fill_stroke = outline
        else:
            # slight embolden for large sizes (1 px from ~34 px), more for shouts; small text stays crisp
            sw = max(1, int(round(0.03 * size))) if b["shout"] else int(0.03 * size)
            fill_stroke = tc
        if b["rot"]:
            layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            for text, x, y, fnt in pos:
                ld.text((x, y), text, font=fnt, fill=tc + (255,), anchor="ls",
                        stroke_width=sw, stroke_fill=tuple(fill_stroke) + (255,))
            layer = layer.rotate(b["rot"][1], center=b["rot"][0], resample=Image.BICUBIC)
            canvas.paste(layer, (0, 0), layer)
        else:
            for text, x, y, fnt in pos:
                draw.text((x, y), text, font=fnt, fill=tc, anchor="ls",
                          stroke_width=sw, stroke_fill=fill_stroke)
        layout.append({"box": b["box"], "kind": b["kind"], "size": size, "max": b["max"],
                       "base": round(base, 1), "page_size": round(page_size, 1),
                       "lines": [q[0] for q in pos], "outline": outline,
                       "crossing": crossing, "shout": b["shout"], "spikes": b["spikes"], "tilt": round(b["tilt"], 1) if b["rot"] else 0,
                       # the balloon is too small for this wording: the translator is asked for a shorter line
                       "tight": bool(size < 0.75 * page_size),
                       "color": [int(v) for v in tc], "src_size": round(src, 1) if src else None,
                       # the English as set, with its outline: "box" is the source text's
                       "text_box": [max(0, text_box[0] - sw), max(0, text_box[1] - sw), min(W, text_box[2] + sw),
                                    min(H, text_box[3] + sw)] if text_box else None})
    return canvas, layout


def chapter_sizes(sizes, dims):
    """One dialogue size for a chapter (letter.py --chapter, pipeline.py). sizes: {page: its own dialogue size,
    or None when no block fits}; dims: {page: (width, height)}. Returns {page: size} for every page, {} when no
    page has a size. The size is the median of the pages' sizes, in pixels. A page at another resolution (a
    colour insert scanned larger, a credits page) gets it scaled to that resolution, so a 3500 px page doesn't
    force its size onto 1200 px pages. A page counts as the chapter's resolution when its width or its height
    is within 3% of the most common one (spreads and webtoon strips of any length keep the pixel size);
    otherwise it scales by the geometric mean of the two ratios. A chapter of one resolution gets exactly the
    plain median."""
    from collections import Counter
    W0 = Counter(w for w, _ in dims.values()).most_common(1)[0][0]
    H0 = Counter(h for _, h in dims.values()).most_common(1)[0][0]

    def scale(k):
        w, h = dims[k]
        return 1.0 if abs(w / W0 - 1) <= 0.03 or abs(h / H0 - 1) <= 0.03 else math.sqrt(w / W0 * h / H0)
    sc = {k: scale(k) for k in sizes}
    known = {k: round(v, 1) for k, v in sizes.items() if v is not None}
    if not known:
        return {}
    ch = float(np.median([v / sc[k] for k, v in known.items()]))
    return {k: ch if sc[k] == 1.0 else round(ch * sc[k], 1) for k in sizes}


def main(stems):
    OUT.mkdir(parents=True, exist_ok=True)
    script = json.loads(Path(os.environ.get("LETTER_SCRIPT") or ROOT / "sample_script.json").read_text())  # LETTER_SCRIPT: e.g. a translation
    chapter = "--chapter" in stems  # treat all given pages as one chapter: one text size for all of them
    stems = [x for x in stems if x != "--chapter"]
    keys = stems or [k for k in script if not k.startswith("_")]
    override = {}
    measured = {key: {} for key in keys}  # per page: largest fitting sizes, found once and reused
    if chapter:
        sizes, dims = {}, {}
        for key in keys:
            entry = script[key]
            stem = entry.get("stem", key)
            _, sizes[key] = letter_page(stem, entry, measured=measured[key], measure_only=True)
            dims[key] = tuple(json.loads((DET / f"{stem}.json").read_text())["size"])
        override = chapter_sizes(sizes, dims)
        if override:
            print(f"chapter size {', '.join(f'{k}={v:.1f}' for k, v in override.items())}  "
                  f"(pages' own: {', '.join(f'{k}={v:.1f}' for k, v in sizes.items() if v is not None)})")
    for key in keys:
        entry = script[key]
        stem = entry.get("stem", key)        # "page@variant" keys letter the same page with another script (@long)
        img, layout = letter_page(stem, entry, override.get(key), measured=measured[key])
        det = json.loads((DET / f"{stem}.json").read_text())
        orig = Image.open(PAGES / det["page"]).convert("RGB")
        crop = entry.get("crop")
        stem = key.replace("@", ".")
        if crop:
            img, orig = img.crop(crop), orig.crop(crop)
        img.save(OUT / f"{stem}.png")
        side = Image.new("RGB", (orig.width * 2 + 20, orig.height), "white")
        side.paste(orig, (0, 0))
        side.paste(img, (orig.width + 20, 0))
        side.save(OUT / f"{stem}.side.jpg", quality=92)
        (OUT / f"{stem}.layout.json").write_text(json.dumps(layout, indent=1))
        sizes = sorted({l["size"] for l in layout})
        print(f"{stem}: {len(layout)} blocks, sizes {sizes}, page size {layout[0]['page_size'] if layout else '-'}, "
              f"kinds {[l['kind'] for l in layout]}")
        for l in layout:
            if l["tight"]:
                print(f"  tight: {' / '.join(l['lines'])!r} at {l['size']} px (page {l['page_size']}) -> needs a shorter line")


if __name__ == "__main__":
    main(sys.argv[1:])
