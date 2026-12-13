"""Downloads the Windows ROCm build of stable-diffusion.cpp (sd-server) into app/.tools/servers/sd-server."""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

dest = Path(__file__).resolve().parents[1] / ".tools" / "servers" / "sd-server"
if (dest / "sd-server.exe").exists():
    sys.exit(print("sd-server already there") or 0)
api = "https://api.github.com/repos/leejet/stable-diffusion.cpp/releases?per_page=10"
with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "s-translator"}), timeout=60) as r:
    releases = json.load(r)
for rel in releases:
    hits = [a for a in rel["assets"]
            if "win" in a["name"].lower() and "rocm" in a["name"].lower() and a["name"].endswith(".zip")]
    if not hits:
        continue
    a = hits[-1]
    print(f"downloading {a['name']} ({rel['tag_name']})")
    with urllib.request.urlopen(a["browser_download_url"], timeout=600) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(dest)
    if not (dest / "sd-server.exe").exists():
        sys.exit(f"sd-server.exe is not at the top of the zip; move it (and its DLLs) into {dest}")
    sys.exit(0)
sys.exit("no Windows ROCm zip found in the last releases; get one from "
         "https://github.com/leejet/stable-diffusion.cpp/releases")
