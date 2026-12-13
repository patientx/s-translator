@echo off
rem Usage: setup_windows.bat [base] [quality] [offline]      (default: base = fast mode + DeepSeek, 3.6 GB)
setlocal
cd /d "%~dp0"
call env_windows.bat
set "GROUPS_=%*"
if "%GROUPS_%"=="" set "GROUPS_=base"
set "UV=%~dp0app\.tools\uv.exe"

if not exist "%COMFY_SITE%\torch" echo ERROR: no torch in %COMFY_SITE% & exit /b 1
where git >nul 2>&1 || (echo ERROR: git not found & exit /b 1)

if not exist app\.tools mkdir app\.tools
if not exist "%UV%" (
    curl -fL -o app\.tools\uv.zip https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-pc-windows-msvc.zip || exit /b 1
    tar -xf app\.tools\uv.zip -C app\.tools || exit /b 1
    del app\.tools\uv.zip
)
if not exist "%VPY%" "%UV%" venv --seed --python 3.12 --python-preference only-managed app\.venv || exit /b 1
"%VPY%" app\win\make_pth.py || exit /b 1

rem --no-deps: the list is complete, and torch/torchvision stay ComfyUI's
"%VPY%" -m pip install --no-deps -r app\win\requirements-win.txt || exit /b 1

"%VPY%" -X utf8 app\fetch_models.py %GROUPS_% || exit /b 1
"%VPY%" -m pip install --no-deps -e app\models\_src_manga-ocr-CPT || exit /b 1

echo %GROUPS_% | findstr /i "quality all" >nul && "%VPY%" -X utf8 app\win\get_sd.py

"%VPY%" -I -X utf8 app\win\check.py
