@echo off
cd /d "%~dp0"

set "python_version=python3.13"

if not exist "emsgui\Scripts\activate.bat" (
    %python_version% -m venv emsgui
)

emsgui\Scripts\python.exe -m pip install -r requirements.txt
emsgui\Scripts\python.exe -m pip install --no-index --find-links C:\openEMS\python openEMS

set "CSXCAD_INSTALL_PATH=C:\openEMS"
setx CSXCAD_INSTALL_PATH "C:\openEMS"

REM these should succeed if the install worked
emsgui\Scripts\python.exe -c "import CSXCAD; print(CSXCAD.ContinuousStructure())"
emsgui\Scripts\python.exe -c "import openEMS; print(openEMS.openEMS())"

REM set up pylint to run before pushing to remote
emsgui\Scripts\python.exe -m pre_commit install --hook-type pre-push

for /F %%a in ('echo prompt $E ^| cmd') do set "ESC=%%a"
echo.
echo %ESC%[32mSetup successful!%ESC%[0m Run %ESC%[36m.\emsgui\Scripts\activate.ps1%ESC%[0m to activate the virtual environment!