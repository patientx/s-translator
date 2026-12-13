"""Translate pages into English (or Turkish: --lang tr). Two backends (--backend, default hymt):
  hymt      Hy-MT2-7B (Tencent, translation-only, local) on llama-server (http://127.0.0.1:8083, env MT_URL)
  deepseek  DeepSeek API (model from MODEL, key from DEEPSEEK_API_KEY; both read from the repo's .env, real
            environment variables win). An LLM, so it gets a translator brief, both OCR readings of a balloon
            (to repair OCR errors) and the context as JSON. DS_THINK=1 turns on thinking mode (slower).

One request per page: the page's text blocks (automatic grouping, routed OCR) go in as a JSON object
{"1": ..., "2": ...} in reading order, with background information (an optional line about the series and the
English of the previous page) and an optional name list (Hy-MT2's terminology mode). If the reply is not the
same JSON, each block is translated on its own instead. Sound effects and text already in English that the
eraser kept are not translated.

Names within a chapter (DeepSeek): a page's reply also lists the names it used, {source name: English}; they go
into the page's entry ("names"), and a later page whose text holds one of them gets it with the name list, so a
name keeps the English it got first (a city was "Kemo" on page 1 and "Kokomona" from page 3, with a page between
that doesn't mention it).

Usage:
  translate.py --out out/translate/<run>.json [--backend hymt|deepseek] [--lang en|tr] [--glossary names.json] [--about "..."] stem ...
  translate.py --shorten out/translate/<run>.json <letter output dir>
      re-translates the blocks the letterer flagged "tight" with a character budget (shorter wording)
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_ROOT = Path(os.environ.get("BENCH_OUT") or ROOT / "out")  # BENCH_OUT: a pipeline job's own folder
sys.path.insert(0, str(ROOT))
CROPS = OUT_ROOT / "crops"
ERASE = OUT_ROOT / "erase"
URL = os.environ.get("MT_URL", "http://127.0.0.1:8083")
PARAMS = {"temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05, "seed": 0}  # model card values
BACKEND = {"name": "hymt"}
# the target languages: code -> the name the prompts use. Adding one means a line here, an entry in DS_LANG and in
# letter.LANGS (its font and hyphenation); the English prompts are the ones the benchmarks measured: they stay as they were.
LANGS = {"en": "English", "tr": "Turkish"}
TARGET = {"lang": "en"}


def target_name():
    return LANGS[TARGET["lang"]]
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def fix_cjk(stem, blocks, glossary, about, previous, names=None):
    """A translation that still holds Chinese, Japanese or Korean characters (Hy-MT2 once wrote "born with this体质")
    would be lettered as missing-glyph boxes: the block is translated again on its own, and if characters remain
    they are removed and the block is flagged."""
    for i, b in enumerate(blocks):
        t = b.get("text")
        if not t or b.get("passthrough") or not CJK.search(t):
            continue
        try:
            if BACKEND["name"] == "deepseek":
                new = ds_translate(stem, blocks, {"1": i}, glossary, about, previous, names)[0].get("1", t)
            else:
                new = chat(terminology(glossary, b["src"]) + f"Translate the following text into {target_name()}. Note that you "
                           "should only output the translated result without any additional explanation:\n\n" + b["src"])
        except RuntimeError:
            new = t
        if CJK.search(new):
            new = re.sub(r"\s{2,}", " ", CJK.sub("", new)).strip()
            b["cjk_removed"] = True
        print(f"{stem}: CJK characters in the {target_name()} of {b['files']}: {t!r} -> {new!r}", flush=True)
        b["text"] = new
USAGE = {"requests": 0, "prompt": 0, "cache_hit": 0, "completion": 0, "seconds": 0.0}


def load_env():
    """KEY=value lines of the repo's .env (never printed); variables already in the environment win."""
    f = ROOT.parent / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip("'\""))


DS_TEMPLATE = """You translate manga, manhwa and manhua into <<L>> at the quality of a professional release.
You get one page as JSON: the text of each speech balloon or caption in reading order (read by OCR), sometimes
a second OCR reading, plus context. Answer with JSON only: {"1": "<<L>>", "2": "<<L>>", ..., "names": {...}}
with exactly the same keys as "balloons", and "names".

How to translate:
<<HOW>>
- Balloons have a fixed size: prefer concise wording to literal, wordy renderings. Never merge or split
  balloons; every key gets its own line.
- The source comes from OCR and can contain misread or doubled characters and missing spaces. "alt", when
  given, is a second engine's reading of the same balloon: use both readings and the context to work out what
  was really written. Fix obvious OCR errors silently; never translate an OCR error literally.
- Names: use "name_list" exactly when given: it holds the reader's own names and the ones used earlier in this
  chapter. Otherwise romanize consistently (Hepburn for Japanese, Revised Romanization for Korean, pinyin for
  Chinese), given name first, and keep the same <<L>> for a name or term as on the previous page. Drop
  honorifics unless they carry meaning.
- "names": the proper names in this page's balloons (people, places, groups, named techniques and things), as
  {"the name as the source writes it, without honorific": "the <<L>> you used for it"}; {} when there is none.
<<SOUNDS>>
- Mark a stressed word with *asterisks* only when the source clearly stresses it.
- Keep "..." for trailing or hesitant speech and "!?" where the source has it. No quotation marks around a
  whole balloon. No notes or explanations.<<EXTRA>>"""

DS_LANG = {
    "en": {"how": """- Natural, idiomatic spoken English, the way a good published comic translation reads. Match each speaker's
  tone (casual, polite, rough, childish) and keep jokes and wordplay working in English.""",
           "sounds": """- Short sounds and interjections in balloons become natural English ones (e.g. Ah, Huh?, Eek!, Phew...).""",
           "extra": ""},
    "tr": {"how": """- Natural, idiomatic spoken Turkish (günlük konuşma Türkçesi), the way a good published Turkish comic
  translation reads. Match each speaker's tone (casual, polite, rough, childish) and keep jokes and wordplay
  working in Turkish. Turkish runs longer than the source: choose short, punchy wording.""",
           "sounds": """- Short sounds and interjections in balloons become natural Turkish ones (e.g. Ah, Hı?, Ay!, Off, Oha, Eyvah...).""",
           "extra": """
- Spelling: always use the real Turkish letters (ç ğ ı İ ö ş ü); never replace them with ASCII look-alikes. Write
  the question particle mi/mı/mu/mü as a separate word. Put an apostrophe between a proper name and its suffix
  (Rin'in, Tokyo'ya).
- Address: pick "sen" or "siz" from how the speakers relate (age, rank, closeness) and keep it the same for the same
  pair of speakers. Use the subject-less verb forms Turkish naturally has; don't add "o"/"ben" the way English would.
- The source may also be English: translate it into Turkish the same way. Leave no English or source-language
  words in a line, except names."""},
}


def ds_system():
    d = DS_LANG[TARGET["lang"]]
    return (DS_TEMPLATE.replace("<<HOW>>", d["how"]).replace("<<SOUNDS>>", d["sounds"])
            .replace("<<EXTRA>>", d["extra"]).replace("<<L>>", target_name()))


def ds_chat(messages, max_tokens=8192, tries=4):
    """One DeepSeek completion in JSON mode -> parsed object. Connection errors, timeouts, 429/5xx and blank
    replies (JSON mode returns blanks when its output was not valid JSON) are retried; other 4xx fail at once."""
    load_env()
    body = {"model": os.environ.get("MODEL", "deepseek-flash"), "messages": messages, "max_tokens": max_tokens,
            "stream": False, "response_format": {"type": "json_object"},
            "thinking": {"type": "enabled" if os.environ.get("DS_THINK") else "disabled"}}
    if os.environ.get("DS_THINK"):
        body["reasoning_effort"] = os.environ.get("DS_EFFORT", "high")
    last = None
    for k in range(tries):
        t = time.time()
        try:
            req = urllib.request.Request("https://api.deepseek.com/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"]})
            with urllib.request.urlopen(req, timeout=600) as r:
                j = json.load(r)
            u = j.get("usage", {})
            USAGE["requests"] += 1
            USAGE["prompt"] += u.get("prompt_tokens", 0)
            USAGE["cache_hit"] += u.get("prompt_cache_hit_tokens", 0)
            USAGE["completion"] += u.get("completion_tokens", 0)
            USAGE["seconds"] += time.time() - t
            content = (j["choices"][0]["message"].get("content") or "").strip()
            if content:
                reply = json.loads(content)
                if isinstance(reply, dict):
                    return reply
                last = "reply is not a JSON object"
            else:
                last = "blank reply"
        except urllib.error.HTTPError as e:
            if e.code != 429 and 400 <= e.code < 500:
                raise RuntimeError(f"DeepSeek rejected the request (HTTP {e.code}): "
                                   f"{e.read().decode(errors='replace')[:200]}") from None
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError,
                KeyError, IndexError, TypeError, AttributeError) as e:
            last = e
        if k < tries - 1:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"DeepSeek request failed {tries} times: {last}")


def name_list(names, glossary, text):
    """What a page gets as "name_list": the owner's list whole and, of the names earlier pages used, only the ones
    in this page's text; the owner's English wins. (Sent whole, the earlier names coloured the rest: after
    Japanese pages, a Chinese page's 天羽山 came out as "Tenba Mountain" in 5 runs of 5.)"""
    return {**{k: v for k, v in (names or {}).items() if k in text}, **glossary}


def says(line, name):
    """Whether an English line holds a name as a word of its own ("Rin", not the middle of "During")."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", line, re.I) is not None


def used_names(found, text, english):
    """The names a reply lists, {source name: English}, kept only where both are on the page: the name in the text
    that was sent and its English in a balloon. Whatever else comes back (a guess, a name the English left out,
    a whole sentence, no list at all) is dropped: later pages get the list as the spelling to use."""
    if not isinstance(found, dict):
        return {}
    said = " ".join(english.values())
    out = {}
    for k, v in found.items():
        if not (isinstance(k, str) and isinstance(v, str)):
            continue
        k, v = k.strip(), v.strip()
        if k and v and len(k) <= 24 and len(v) <= 48 and CJK.search(k) and k in text and says(said, v):
            out[k] = v
    return out


def remember(names, entry):
    """Adds a translated page's names to the chapter's list (in place): a name keeps the English it got first."""
    for k, v in (entry.get("names") or {}).items():
        names.setdefault(k, v)


def ds_translate(stem, blocks, todo, glossary, about, previous, names=None):
    """The whole page in one request; the reply must have exactly the page's keys, else it is asked again once.
    -> the English by key, and the page's names (used_names). names: the chapter's names so far."""
    page = {}
    for k, i in todo.items():
        b = blocks[i]
        page[k] = {"text": b["src"]}
        if b.get("alt") and b["alt"] != b["src"]:
            page[k]["alt"] = b["alt"]
    text = " ".join(v for p in page.values() for v in p.values())
    user = {"series": about or None, "name_list": name_list(names, glossary or {}, text),
            "previous_page": previous or [], "balloons": page}
    msgs = [{"role": "system", "content": ds_system()},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}]
    for _ in range(2):
        d = ds_chat(msgs)
        out = {k: d[k].strip() for k in todo if isinstance(d.get(k), str) and d[k].strip()}
        if len(out) == len(todo):
            break
    else:
        print(f"{stem}: DeepSeek left out balloons {[k for k in todo if k not in out]}", flush=True)
    return out, used_names(d.get("names"), text, out)


def chat(prompt, max_tokens=2048, tries=3):
    """One completion. A dropped connection, a timeout, a server error (5xx) or a malformed reply is retried (the
    server may be restarting); a rejected request (4xx, e.g. too long for the context) fails at once, since
    sending it again cannot help."""
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, **PARAMS}
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise RuntimeError(f"translation request rejected (HTTP {e.code}): "
                                   f"{e.read().decode(errors='replace')[:200]}") from None
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, KeyError, IndexError) as e:
            last = e
        if k < tries - 1:
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"translation request failed {tries} times: {last}")


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def block_text(files, boxes, routed):
    """Text of one block. The detector often returns a box and a near-copy of it, or a box spanning several
    smaller ones: a member that lies inside a bigger member is dropped (its text is already in the bigger
    box's reading). The rest is joined in reading order."""
    keep = []
    for f in sorted(files, key=lambda f: -area(boxes[f])):
        if not any(inter(boxes[f], boxes[k]) >= 0.85 * area(boxes[f]) for k in keep):
            keep.append(f)
    keep = [f for f in files if f in keep]
    # the block's language is the majority of its members that are not English: a Latin "OK!" or a stray
    # reading in one member must not make a Japanese balloon count as English (ties: first in reading order)
    langs = [routed[f]["lang"] for f in keep if routed[f]["lang"] != "en"]
    lang = Counter(langs).most_common(1)[0][0] if langs else "en"
    sep = "" if lang in ("ja", "zh") else " "
    return sep.join(routed[f]["text"] for f in keep if routed[f]["text"]), lang, keep


def terminology(glossary, text):
    pairs = [(k, v) for k, v in glossary.items() if k in text]
    if not pairs:
        return ""
    return "Reference the following translations:\n" + "\n".join(f"{k} translates to {v}" for k, v in pairs) + "\n\n"


def parse_json_reply(reply, keys):
    m = re.search(r"\{.*\}", reply, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if set(d) != set(keys) or not all(isinstance(v, str) and v.strip() for v in d.values()):
        return None
    return {k: d[k].strip() for k in keys}


def translate_page(stem, glossary, about, previous, names=None):
    """One page's entry for the script. names: the chapter's names so far (remember()); the names this page used
    come back in the entry's "names" (DeepSeek only)."""
    from group import group_blocks
    boxes = {b["file"]: b["box"] for b in json.loads((CROPS / stem / "boxes.json").read_text())}
    routed = json.loads((CROPS / stem / "ocr_routed.json").read_text())
    # the eraser decides what disappears from the page; whatever it erased must get text back. Text it kept
    # (sound effects over art, English) is not translated; English it erased is lettered again as it is.
    regf = ERASE / f"{stem}.regions.json"
    regs = json.loads(regf.read_text()) if regf.exists() else []
    kept = [r["box"] for r in regs if r["method"] in ("keep-sfx", "skip-english")]
    erased = [r["box"] for r in regs if r["method"] not in ("keep-sfx", "skip-english")]
    blocks, todo, found = [], {}, {}
    def is_kept(f):
        return any(inter(boxes[f], k) > 0.5 * area(boxes[f]) for k in kept)
    for g in group_blocks(stem):
        src, lang, used = block_text(g["files"], boxes, routed)
        stay = [f for f in used if is_kept(f)]
        if stay and len(stay) < len(used):
            # the grouping joined text the eraser kept with text it erased (a name tag beside a sound effect):
            # the kept part stays as drawn, in a block of its own; the erased part still gets its English
            # (the whole block used to be skipped, and the tag stayed empty)
            s_src, s_lang, _ = block_text([f for f in g["files"] if is_kept(f)], boxes, routed)
            blocks.append({"files": [f for f in g["files"] if is_kept(f)], "src": s_src, "lang": s_lang,
                           "skip": "kept by the eraser (sound effect or English)"})
            g = {**g, "files": [f for f in g["files"] if not is_kept(f)]}
            src, lang, used = block_text(g["files"], boxes, routed)
        b = {"files": g["files"], "src": src, "lang": lang}
        alt = ("" if lang in ("ja", "zh") else " ").join(routed[f].get("alt", "") for f in used if routed[f].get("alt"))
        if alt:
            b["alt"] = alt  # a second OCR engine's reading (used by the DeepSeek backend to repair OCR errors)
        if any(is_kept(f) for f in used):
            b["skip"] = "kept by the eraser (sound effect or English)"
        elif not src.strip():
            b["skip"] = "no text"
        elif lang == "en" and TARGET["lang"] == "en":
            if any(inter(boxes[f], k) > 0.5 * area(boxes[f]) for f in used for k in erased):
                b["text"], b["passthrough"] = src, True  # erased English: put it back unchanged
            else:
                b["skip"] = "already English"
        else:
            todo[str(len(todo) + 1)] = len(blocks)
        blocks.append(b)
    if todo and BACKEND["name"] == "deepseek":
        t = time.time()
        try:
            out, found = ds_translate(stem, blocks, todo, glossary, about, previous, names)
        except RuntimeError as e:
            print(f"{stem}: DeepSeek failed ({e})", flush=True)
            out = {}
        for k, i in todo.items():
            if k in out:
                blocks[i]["text"] = out[k]
            else:
                blocks[i]["skip"] = "translation failed"
        print(f"{stem:<20} {len(todo):>2} blocks translated (deepseek) in {time.time() - t:.1f}s", flush=True)
    elif todo:
        src_json = json.dumps({k: blocks[i]["src"] for k, i in todo.items()}, ensure_ascii=False, indent=1)
        all_src = " ".join(blocks[i]["src"] for i in todo.values())
        bg = (about + "\n" if about else "") + ("Previous page:\n" + "\n".join(previous) if previous else "")
        prompt = terminology(glossary, all_src)
        if bg.strip():
            prompt += f"[Background Information]\n{bg.strip()}\n\n"
        prompt += (f"Please translate the following text into {target_name()}" +
                   (", taking the provided background information into consideration" if bg.strip() else "") +
                   ". Keep the JSON structure and keys exactly as they are; translate only the values.\n\n"
                   f"[Source Text]\n{src_json}")
        t = time.time()
        try:
            out = parse_json_reply(chat(prompt), list(todo))
        except RuntimeError as e:  # e.g. a dense page too long for the context: each block alone is short
            print(f"{stem}: page request failed ({e}); translating one block at a time", flush=True)
            out = None
        mode = "page"
        if out is None:  # one block at a time (slower, always well-formed), with the same background
            mode = "per block"
            out, done = {}, []
            for k, i in todo.items():
                s = blocks[i]["src"]
                ctx = [x for x in (about, ("Previous page:\n" + "\n".join(previous)) if previous else "") if x]
                if done:  # this page's earlier blocks keep names and terms consistent within the page
                    ctx.append("Earlier on this page:\n" + "\n".join(done[-6:]))
                q = terminology(glossary, s)
                if ctx:
                    q += ("[Background Information]\n" + "\n".join(ctx) + "\n\nPlease translate the following text "
                          f"into {target_name()}, taking the provided background information into consideration. Note that you "
                          "should only output the translated result without any additional explanation.\n\n"
                          "[Source Text]\n" + s)
                else:
                    q += (f"Translate the following text into {target_name()}. Note that you should only output the translated "
                          "result without any additional explanation:\n\n" + s)
                try:
                    out[k] = chat(q)
                    done.append(out[k])
                except RuntimeError as e:  # one block lost, not the page
                    blocks[i]["skip"] = f"translation failed: {e}"
                    print(f"{stem}: block {blocks[i]['files']} failed ({e})", flush=True)
        for k, i in todo.items():
            if k in out:
                blocks[i]["text"] = out[k]
        print(f"{stem:<20} {len(todo):>2} blocks translated ({mode}) in {time.time() - t:.1f}s", flush=True)
    fix_cjk(stem, blocks, glossary, about, previous, names)
    name = (os.environ.get("MODEL", "deepseek-flash") + (" thinking" if os.environ.get("DS_THINK") else "")
            if BACKEND["name"] == "deepseek" else "Hy-MT2-7B")
    entry = {"lang": TARGET["lang"], "source": f"machine translation ({name}) of {stem}", "translator": name,
             "blocks": [b for b in blocks if "text" in b], "skipped": [b for b in blocks if "skip" in b]}
    if found:
        entry["names"] = found
    return entry


def shorten(script_path, layout_dir):
    """The letterer flags a block "tight" when its balloon is too small for the wording (set below 0.75x the page
    size). Such a block is translated again in Hy-MT2's style mode with a character budget: the length that
    would fit at about the page size (area scales with the square of the size)."""
    script = json.loads(Path(script_path).read_text())
    n = 0
    for stem, entry in script.items():
        TARGET["lang"] = entry.get("lang") if entry.get("lang") in LANGS else TARGET["lang"]
        lf = Path(layout_dir) / f"{stem}.layout.json"
        if lf.exists():
            n += shorten_page(stem, entry, json.loads(lf.read_text()))
    Path(script_path).write_text(json.dumps(script, ensure_ascii=False, indent=1))
    print(f"{n} blocks shortened")
    if USAGE["requests"]:
        print(f"DeepSeek: {USAGE['requests']} requests, {USAGE['prompt']} prompt tokens, {USAGE['completion']} completion tokens")


def shorten_page(stem, entry, layout, keep=()):
    """shorten() for one page: changes entry's blocks in place, returns how many got shorter. keep: the keys
    (edits.key) of blocks the owner fixed by hand, left as they are. The page's names (entry["names"]) stay: a
    shorter line that lost one is not taken (a spell's name once became "Gravitatio... something!")."""
    from edits import key as edit_key
    n = 0
    boxes = {b["file"]: b["box"] for b in json.loads((CROPS / stem / "boxes.json").read_text())}
    for lay in layout:
        if not lay.get("tight"):
            continue
        for b in entry["blocks"]:
            bb = [boxes[f] for f in b["files"]]
            ub = [int(min(x[0] for x in bb)), int(min(x[1] for x in bb)), int(max(x[2] for x in bb) + 0.999),
                  int(max(x[3] for x in bb) + 0.999)]
            if all(abs(u - v) <= 1 for u, v in zip(ub, lay["box"])):
                break
        else:
            continue
        old = b["text"]
        if keep and edit_key(b) in keep:
            continue  # the owner's own words (edits.py)
        if b.get("passthrough") or len(old.split()) <= 2:
            continue  # a word or two ("...Huh?", "Domo...") cannot get shorter, only worse
        cap = max(8, int(len(old) * (lay["size"] / (0.85 * lay["page_size"])) ** 2))
        named = [v for v in dict.fromkeys((entry.get("names") or {}).values()) if says(old, v)]
        rest = old
        for v in named:
            rest = re.sub(re.escape(v), " ", rest, flags=re.I)
        if named and not re.search(r"\w", rest):
            continue  # nothing but the name ("Gravitatio Onus Scutum!"): there is nothing to take away
        try:
            if entry.get("translator", "Hy-MT2-7B") == "Hy-MT2-7B":
                new = chat(f"Please translate the following text into {target_name()}. Note that the translation style "
                           f"must strictly conform to [short, natural spoken {target_name()} for a comic speech balloon, "
                           f"at most {cap} characters]:\n\n{b['src']}")
            else:  # an LLM can rephrase its own English directly
                ask = {"source": b["src"], f"current_{target_name().lower()}": old, "max_characters": cap}
                if named:
                    ask["names"] = named
                new = ds_chat([{"role": "system", "content": f"You shorten {target_name()} text for a comic speech balloon "
                                "that is too small for it. Keep the meaning, the speaker's tone and any *emphasis*. "
                                "Keep every name in \"names\" whole, spelled as it is. "
                                "Answer with JSON only: {\"text\": \"...\"}."},
                               {"role": "user", "content": json.dumps(ask, ensure_ascii=False)}]
                              ).get("text", old)
                new = (new.strip() or old) if isinstance(new, str) else old
                if not all(says(new, v) for v in named):
                    print(f"{stem}: the shorter line lost a name: {old!r} stays, not {new!r}")
                    continue
        except RuntimeError as e:  # keep the longer line rather than lose the run
            print(f"{stem}: shortening failed ({e})")
            continue
        if len(new) < len(old):
            b.setdefault("longer", old)
            b["text"] = new
            n += 1
        print(f"{stem}: tight at {lay['size']} px (page {lay['page_size']}), budget {cap}: {old!r} -> {new!r}")
    return n


def main(argv):
    if argv and argv[0] == "--shorten":
        return shorten(argv[1], argv[2])
    out, glossary, about, stems = None, {}, "", []
    it = iter(argv)
    for a in it:
        if a == "--out":
            out = Path(next(it))
        elif a == "--glossary":
            glossary = json.loads(Path(next(it)).read_text())
        elif a == "--about":
            about = next(it)
        elif a == "--backend":
            BACKEND["name"] = next(it)
        elif a == "--lang":
            TARGET["lang"] = next(it)
            if TARGET["lang"] not in LANGS:
                sys.exit(f"--lang: one of {', '.join(LANGS)}")
        else:
            stems.append(a)
    script, previous, names = {}, [], {}
    out.parent.mkdir(parents=True, exist_ok=True)
    for stem in stems:
        try:
            script[stem] = translate_page(stem, glossary, about, previous, names)
            previous = [b["text"] for b in script[stem]["blocks"]][-12:]
            remember(names, script[stem])
        except Exception as e:  # one bad page must not cost the others: record it and go on
            print(f"{stem}: translation FAILED ({type(e).__name__}: {e})", flush=True)
            script[stem] = {"lang": TARGET["lang"], "error": f"{type(e).__name__}: {e}", "blocks": [], "skipped": []}
        out.write_text(json.dumps(script, ensure_ascii=False, indent=1))  # after every page: nothing is lost
    print("wrote", out)
    if USAGE["requests"]:
        print(f"DeepSeek: {USAGE['requests']} requests, {USAGE['prompt']} prompt tokens ({USAGE['cache_hit']} cached), "
              f"{USAGE['completion']} completion tokens, {USAGE['seconds']:.1f} s in requests")


if __name__ == "__main__":
    main(sys.argv[1:])
