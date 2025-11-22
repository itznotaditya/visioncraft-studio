@echo off
echo ========================================
echo Multi Vision-Language Captioning System
echo Starting Backend Server
echo ========================================
echo.

REM Activate virtual environment
call venv\Scripts\activate

REM Navigate to backend directory
cd backend

REM Start Flask server
echo Starting Flask server on http://localhost:5000
echo.
python app.py

pause
