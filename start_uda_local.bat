@echo off
echo 🌊 Starting UDA System Locally
echo ==============================

echo.
echo Setting up environment variables...
set DATABASE_URL=sqlite+aiosqlite:///uda.db
set APP_KEY_PEPPER=local_development_pepper_key_change_in_production
set ENV=development

echo.
echo Starting UDA Backend API...
start "UDA Backend" cmd /k "cd backend && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"

echo.
echo Waiting 5 seconds for backend to start...
timeout /t 5 /nobreak > nul

echo.
echo Starting UDA Dashboard...
start "UDA Dashboard" cmd /k "cd streamlit && streamlit run dashboard.py --server.port 8501"

echo.
echo 🚀 UDA System Started!
echo.
echo Access points:
echo - Backend API: http://localhost:8000
echo - API Documentation: http://localhost:8000/docs  
echo - Dashboard: http://localhost:8501
echo.
echo Press any key to view system status...
pause > nul

echo.
echo Checking system health...
curl -s http://localhost:8000/health || echo Failed to connect to backend

echo.
echo System is ready! Press any key to exit...
pause > nul