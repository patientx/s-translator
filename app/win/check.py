import os
import subprocess
from pathlib import Path

import torch
from rocm_env import server_env

print("torch", torch.__version__, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")
for mod in ("torchvision", "transformers", "rfdetr", "segmentation_models_pytorch", "onnxruntime", "cv2",
            "PyQt6.QtWidgets", "manga_ocr_cpt"):
    try:
        __import__(mod)
        print("ok      ", mod)
    except Exception as e:
        print("FAILED  ", mod, "-", e)
for var in ("LLAMA_SERVER", "SD_SERVER"):
    exe = os.environ[var]
    if not Path(exe).exists():
        print("MISSING ", exe)
        continue
    p = subprocess.run([exe, "--help"], env=server_env(exe), capture_output=True)
    print("ok      " if p.returncode == 0 else f"FAILED ({p.returncode & 0xffffffff:#x})", exe)
