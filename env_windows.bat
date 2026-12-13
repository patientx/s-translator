@echo off
rem Paths - change these if yours differ
set "COMFY=D:\comfyui-rocm"
set "LLAMA_SERVER=D:\llama-hip\llama-server.exe"

set "COMFY_SITE=%COMFY%\python_env\Lib\site-packages"
set "SD_SERVER=%~dp0app\.tools\servers\sd-server\sd-server.exe"
set "VPY=%~dp0app\.venv\Scripts\python.exe"
set "PATH=%COMFY_SITE%\_rocm_sdk_devel\bin;%COMFY_SITE%\_rocm_sdk_core\bin;%PATH%"
set "HIP_PATH=%COMFY_SITE%\_rocm_sdk_devel"
set "ROCM_PATH=%HIP_PATH%"
set "PYTHONNOUSERSITE=1"

rem RDNA2 attention backends, as comfyui-rocm.bat
set TORCH_BACKENDS_CUDA_FLASH_SDP_ENABLED=0
set TORCH_BACKENDS_CUDA_MEM_EFF_SDP_ENABLED=0
set TORCH_BACKENDS_CUDA_MATH_SDP_ENABLED=1
