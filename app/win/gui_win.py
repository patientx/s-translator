"""Starts app/gui.py on Windows: QProcess gets the same python fix-up as subprocess, and Stop really stops."""
import runpy
import sys
from pathlib import Path, PurePosixPath

from PyQt6.QtCore import QProcess

_start = QProcess.start


def start(self, program, arguments=None, *a):
    arguments = [str(x) for x in (arguments or [])]
    if str(program).replace("/", "\\").lower().endswith("\\.venv\\bin\\python"):
        program, arguments = sys.executable, ["-X", "utf8", *arguments]
    _start(self, str(program), arguments, *a)


QProcess.start = start
QProcess.terminate = QProcess.kill  # console processes ignore the polite request

app = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(app))
import gui_look  # noqa: E402

# backslashes in a style sheet's url() make Qt reject the whole sheet
gui_look.ICONS_DIR = PurePosixPath(gui_look.ICONS_DIR.as_posix())

gui = app / "gui.py"
sys.argv[0] = str(gui)
runpy.run_path(str(gui), run_name="__main__")
