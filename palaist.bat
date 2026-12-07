@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist skeni mkdir skeni
python forch_scan.py skeni -o rezultats.xlsx --debug parbaude
pause
