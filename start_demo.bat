@echo off
rem For a talk: the list of sites shows only the demonstration sites (demo_*, butler_*), and sites that are opened during the talk
cd /d "%~dp0"
.venv\Scripts\python.exe -W ignore -X utf8 08_reconstruction\app\server.py --open --demo
if errorlevel 1 "%SystemRoot%\System32\timeout.exe" /t 5
