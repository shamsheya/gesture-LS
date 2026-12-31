# Builds dist\GesturePresenter and dist\GesturePresenter-windows.zip
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$python = '.venv\Scripts\python.exe'
$env:PYINSTALLER_CONFIG_DIR = "$PSScriptRoot\build\cache"

& $python -m pip install --quiet --no-cache-dir pyinstaller
if ($LASTEXITCODE) { exit 1 }

# MediaPipe loads its models from disk at run time. The excluded packages are
# only used by parts of MediaPipe that this app does not touch.
& $python -m PyInstaller src\gesture_presenter.py --noconfirm --clean --onedir --console `
    --name GesturePresenter --specpath build --log-level WARN `
    --collect-data mediapipe --collect-binaries mediapipe `
    --exclude-module jax --exclude-module jaxlib --exclude-module scipy --exclude-module sentencepiece
if ($LASTEXITCODE) { exit 1 }

& $python -c "import shutil; shutil.make_archive('dist/GesturePresenter-windows', 'zip', 'dist', 'GesturePresenter')"
if ($LASTEXITCODE) { exit 1 }
Write-Host 'Built dist\GesturePresenter-windows.zip'
