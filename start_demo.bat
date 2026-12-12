@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist .venv ( echo Lancez d'abord setup_windows.bat & pause & exit /b 1 )
call .venv\Scripts\activate.bat
where ollama >nul 2>nul && ( tasklist /FI "IMAGENAME eq ollama.exe" | find /I "ollama.exe" >nul || start "" /B ollama serve )
echo Atlas demarre sur http://127.0.0.1:8000  (fermez cette fenetre pour arreter)
python run_demo.py
pause
