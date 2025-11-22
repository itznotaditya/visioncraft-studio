@echo off
echo ========================================
echo Multi Vision-Language Captioning System
echo Starting Complete System
echo ========================================
echo.

echo Starting Backend Server...
start "Backend Server" cmd /k "venv\Scripts\activate && cd backend && python app.py"

timeout /t 5 /nobreak > nul

echo Starting Frontend Server...
start "Frontend Server" cmd /k "cd frontend && npm start"

echo.
echo ========================================
echo System Started!
echo Backend: http://localhost:5000
echo Frontend: http://localhost:3000
echo ========================================
echo.
echo Press any key to exit this window...
pause > nul
