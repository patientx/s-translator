@echo off
setlocal
call "%~dp0env_windows.bat"
"%VPY%" -I -X utf8 "%~dp0app\win\gui_win.py" %*
