@echo off
REM AI Writing Assistant - launch the Streamlit UI (Windows)
cd /d "%~dp0"
where streamlit >nul 2>&1
if errorlevel 1 (
  echo Streamlit not found - installing requirements...
  py -m pip install -r requirements.txt || pip install -r requirements.txt
)
streamlit run app.py
pause
