@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
echo ============================================================
echo   Atlas - Personal Knowledge ^& Reasoning Agent : installation
echo ============================================================

where py >nul 2>nul
if errorlevel 1 (
  echo [ERREUR] Python introuvable. Installez Python 3.11 depuis https://www.python.org/downloads/
  echo          en cochant "Add python.exe to PATH", puis relancez ce script.
  pause & exit /b 1
)

if not exist .venv (
  echo [1/6] Creation de l'environnement virtuel Python 3.11...
  py -3.11 -m venv .venv || py -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul

echo [2/6] Installation de PyTorch avec CUDA (RTX 2050)...
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>nul
if errorlevel 1 (
  pip install torch --index-url https://download.pytorch.org/whl/cu124
)

echo [3/6] Installation des dependances du projet...
pip install -r requirements-demo.txt
if errorlevel 1 ( echo [ERREUR] installation des dependances & pause & exit /b 1 )

echo [4/6] Verification du GPU...
python -c "import torch; print('   CUDA :', torch.cuda.is_available(), '-', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'aucun GPU (CPU utilise)')"

echo [5/6] Modele de langage local (Ollama)...
where ollama >nul 2>nul
if errorlevel 1 (
  echo    [ATTENTION] Ollama n'est pas installe : https://ollama.com/download/windows
  echo    Installez-le puis executez :  ollama pull qwen2.5:3b
  echo    (sans Ollama, l'application fonctionne en mode extractif, signale dans l'interface)
) else (
  ollama pull qwen2.5:3b
)

if not exist .env copy .env.example .env >nul
echo    Fichier .env : ajoutez-y DATABASE_URL (Neon) et NEO4J_* si vous les utilisez.

echo [6/6] Preparation des donnees (resultats Kaggle, embeddings bge-m3, index, graphe, calibration)...
echo    Premier lancement : telechargement de bge-m3 et du reranker (environ 4,5 Go), puis quelques minutes.
python prepare_demo.py
if errorlevel 1 ( echo [ERREUR] preparation & pause & exit /b 1 )

echo.
echo Installation terminee. Lancez maintenant : start_demo.bat
pause
