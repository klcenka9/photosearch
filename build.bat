@echo off
rem Build dist\PhotoSearch\ from the virtual environment in .venv.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    echo No .venv found. Set it up first ^(see README, Setup^).
    exit /b 1
)
.venv\Scripts\python.exe -m PyInstaller --noconfirm --clean photosearch.spec || exit /b 1
echo Built dist\PhotoSearch\ - start dist\PhotoSearch\PhotoSearch.exe
