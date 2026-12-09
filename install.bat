@echo off
setlocal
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

echo Python was not found in PATH.
echo Please install Python 3.10+ or run install.py with your ComfyUI python.exe.
:done
pause
