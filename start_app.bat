@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe -W ignore -X utf8 08_reconstruction\app\server.py --open
if errorlevel 1 "%SystemRoot%\System32\timeout.exe" /t 5
