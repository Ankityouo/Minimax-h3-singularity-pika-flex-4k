@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel%==0 (
    py "%~dp0install.py" %*
    goto :done
)

where python >nul 2>&1
if %errorlevel%==0 (
    python "%~dp0install.py" %*
    goto :done
)

REM Fallback: check ComfyUI Desktop embedded venv and ComfyUI Portable python
for /d %%D in ("%LOCALAPPDATA%\Comfy-Desktop\ComfyUI-Installs\*") do (
    if exist "%%~fD\ComfyUI\.venv\Scripts\python.exe" (
        "%%~fD\ComfyUI\.venv\Scripts\python.exe" "%~dp0install.py" %*
        goto :done
    )
)

for %%P in (
    "%USERPROFILE%\ComfyUI_windows_portable\python_embeded\python.exe"
    "C:\ComfyUI_windows_portable\python_embeded\python.exe"
    "D:\ComfyUI_windows_portable\python_embeded\python.exe"
    "E:\ComfyUI_windows_portable\python_embeded\python.exe"
) do (
    if exist %%P (
        %%P "%~dp0install.py" %*
        goto :done
    )
)

echo Python was not found in PATH or standard ComfyUI Desktop/Portable folders.
echo Please install Python 3.10+ or drag your ComfyUI python.exe onto a terminal and run:
echo   python.exe "%~dp0install.py"
:done
pause
