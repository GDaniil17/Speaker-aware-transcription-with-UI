@echo off
setlocal EnableExtensions DisableDelayedExpansion
cd /d "%~dp0" || goto failed
title Speaker Live
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONHOME="
set "PYTHONPATH="
set "VIRTUAL_ENV="
rem PowerShell 7 passes on its own module path, which breaks Windows PowerShell below.
set "PSModulePath="
set "UV_PROJECT_ENVIRONMENT=.venv"
set "UV_PYTHON_INSTALL_DIR=%CD%\.tools\python"
set "UV=.tools\uv-0.7.12\uv-0.7.12.data\scripts\uv.exe"
echo.
echo  Speaker Live
echo  The first start downloads Python, libraries and a speech model.
echo  It needs about 10 GB of free space. Later starts are quick.
echo.
echo Installing. Progress is shown below.
if exist "%UV%" goto setup
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $dir=New-Item -ItemType Directory -Force -Path '.tools'; $zip=Join-Path $dir.FullName 'uv.zip'; Invoke-WebRequest -UseBasicParsing -Uri 'https://files.pythonhosted.org/packages/08/9e/c52c7f50280e57110ca79b6805877f50514d9a777d31a683a4eb1de52312/uv-0.7.12-py3-none-win_amd64.whl' -OutFile $zip; if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne 'bb57bd26becd86194788f832af373b6ba431314fa0f6f7e904c90cac1818a7dc') {throw 'Checksum mismatch'}; Expand-Archive -LiteralPath $zip -DestinationPath '.tools\uv-0.7.12' -Force; Remove-Item -LiteralPath $zip"
if errorlevel 1 goto failed
:setup
"%UV%" sync --frozen --no-dev --managed-python --python 3.12
if errorlevel 1 goto failed
if /I "%~1"=="--install-only" exit /b 0
set "PY=.venv\Scripts\python.exe"
"%PY%" build.py >nul
if errorlevel 1 goto failed
title Speaker Live
echo Starting. Keep this window open.
"%PY%" server.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo.
echo Speaker Live has stopped. See the message above.
if not defined CI pause
exit /b 1
