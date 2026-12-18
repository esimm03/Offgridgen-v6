@echo off
cd /d "%~dp0Program\Network_Calculator"
set PYTHONDONTWRITEBYTECODE=1
python -B stage13_main_controller.py
echo.
echo OffGridGen V6.1 exited with code %ERRORLEVEL%.
echo If the app did not open, copy the error above.
pause

