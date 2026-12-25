@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONNOUSERSITE=1"
set "VENV_PY=.venv\Scripts\python.exe"
if exist "%VENV_PY%" goto launch

echo Подготовка Python 3.10 x64...
if exist ".runtime\ready" if exist ".runtime\tools\python.exe" goto portable
py -3.10 -c "import sys; sys.exit(sys.maxsize <= 2**32 or sys.version_info[:2] != (3,10))" >nul 2>&1
if not errorlevel 1 (
    py -3.10 -m venv .venv
    goto verify
)
python -c "import sys; sys.exit(sys.maxsize <= 2**32 or sys.version_info[:2] != (3,10))" >nul 2>&1
if not errorlevel 1 (
    python -m venv .venv
    goto verify
)

echo Загружаю локальную копию Python из NuGet...
set "PSModulePath="
powershell.exe -NoProfile -NonInteractive -Command "$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; $dir=New-Item -ItemType Directory -Force -Path '.runtime'; $file=Join-Path $dir.FullName 'python.zip'; $sha='7C6F99B160A36A7E09492DFCFF2B0A3A60BB5229CA44CDCC3ECB32871A6144D0'; if (!(Test-Path -LiteralPath $file) -or (Get-FileHash -LiteralPath $file).Hash -ne $sha) { Invoke-WebRequest -UseBasicParsing -Uri 'https://api.nuget.org/v3-flatcontainer/python/3.10.11/python.3.10.11.nupkg' -OutFile $file }; if ((Get-FileHash -LiteralPath $file).Hash -ne $sha) { throw 'Python SHA-256 mismatch' }; Expand-Archive -LiteralPath $file -DestinationPath $dir.FullName -Force"
if errorlevel 1 goto failed
> ".runtime\ready" echo 3.10.11
:portable
".runtime\tools\python.exe" -m venv .venv
:verify
if errorlevel 1 goto failed
if not exist "%VENV_PY%" goto failed
:launch
"%VENV_PY%" -B -X utf8 -m app.start %*
if errorlevel 1 goto failed
exit /b 0

:failed
echo Запуск прерван. Проверьте сообщение выше и подключение к интернету.
if not defined CI pause
exit /b 1
