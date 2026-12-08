@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
)
set PY=.venv\Scripts\python.exe
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements.txt pyinstaller
%PY% -m PyInstaller --noconfirm --clean --windowed --name PhotoRevive --icon app\icon.ico --add-data "app\icon.ico;." --collect-binaries onnxruntime --collect-submodules onnxruntime.capi app\main.py
if errorlevel 1 ( echo Build failed & pause & exit /b 1 )
echo Done: dist\PhotoRevive\PhotoRevive.exe
set ISCC="%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if exist %ISCC% %ISCC% installer.iss
pause
