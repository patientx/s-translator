"""Turkish as the target language (no GPU, no network, ~1 s): the prompts, the casing and hyphenation of the
lettering, the options a front end sends, and that the English prompt is the one that was measured."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import chapters
import letter
import translate


def check(ok, what):
    assert ok, what
    print("  ok  ", what)


translate.TARGET["lang"] = "en"
en = translate.ds_system()
check("into English at the quality" in en and "Turkish" not in en, "English prompt has no Turkish in it")
translate.TARGET["lang"] = "tr"
tr = translate.ds_system()
check("into Turkish at the quality" in tr and "<<" not in tr and "ğ" in tr, "Turkish prompt is filled in")
check(translate.target_name() == "Turkish", "target_name follows TARGET")
translate.TARGET["lang"] = "en"

letter.set_language("tr")
check(letter.to_upper("işık ığdır") == "İŞIK IĞDIR", "Turkish capitals: i -> İ, ı -> I")
check(letter.to_lower("İŞIK") == "işık", "Turkish lower case")
check(letter.TurkishHyphen.inserted("arkadaşlarımızdan") == "ar-ka-daş-la-rı-mız-dan", "syllables")
check(letter.TurkishHyphen.inserted("türkçe") == "türk-çe", "three consonants: two stay")
check("ComicRelief" in letter.lettering_font(), "Turkish uses a font with every Turkish letter")
from fontTools.ttLib import TTFont
cmap = TTFont(letter.lettering_font()).getBestCmap()
check(all(ord(c) in cmap for c in "çÇğĞıİöÖşŞüÜ"), "that font has ç ğ ı İ ö ş ü, capital and small")
letter.set_language("en")
check(letter.to_upper("it") == "IT" and "ComicNeue" in letter.lettering_font(), "English is as it was")

o = {**chapters.DEFAULT_OPTS, "lang": "tr"}
check("--lang=tr" in chapters.Chapter("x", [Path("/tmp/x.cbz")], "x", "/tmp", o).command("/tmp/jobs"), "command has --lang")
check(chapters.Chapter("x", [Path("/tmp/x.cbz")], "x", "/tmp", o).out.name == "x.tr.cbz", "output is x.tr.cbz")
check("--lang=en" not in chapters.Chapter("x", [Path("/tmp/x.cbz")], "x", "/tmp", {}).command("/tmp/jobs"), "English adds nothing")
check("→ Turkish" in chapters.chips(o), "chip")
print("all passed")
