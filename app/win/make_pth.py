"""Writes the venv's s_translator.pth: the shim first, then ComfyUI's site-packages (torch) behind the venv's own."""
import os
import sys
import sysconfig
from pathlib import Path

win = Path(__file__).resolve().parent
base = Path(os.environ["COMFY_SITE"])
if not (base / "torch").is_dir():
    sys.exit(f"no torch in {base}")
pth = Path(sysconfig.get_paths()["purelib"]) / "s_translator.pth"
pth.write_text(f"{win}\nimport winshim\nimport site; site.addsitedir({str(base)!r})\n", encoding="utf-8")
print(f"wrote {pth}")
