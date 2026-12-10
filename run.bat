@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo.
  echo Package installation failed. Check the error above.
  pause
  exit /b 1
)
python -m streamlit run app.py
pause
