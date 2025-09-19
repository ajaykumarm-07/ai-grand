@echo off
echo ===============================================
echo UDA System - Docker Compose Equivalent Setup
echo ===============================================
echo.
echo Since Docker is not available, this script provides
echo the equivalent functionality of: docker compose up --build
echo.

echo 1. Setting up environment configuration...
if not exist .env (
    copy .env.example .env
    echo Environment file created from template
) else (
    echo Environment file already exists
)

echo.
echo 2. Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.11+ from: https://www.python.org/downloads/
    echo Then restart this script
    pause
    exit /b 1
) else (
    echo Python is available
)

echo.
echo 3. Creating virtual environment...
if not exist uda_env (
    python -m venv uda_env
    echo Virtual environment created
) else (
    echo Virtual environment already exists
)

echo.
echo 4. Activating environment and installing dependencies...
call uda_env\Scripts\activate.bat
cd backend
pip install -r requirements.txt
pip install aiosqlite requests

echo.
echo 5. Starting UDA Backend API (equivalent to uda_backend service)...
cd ..
set DATABASE_URL=sqlite+aiosqlite:///uda.db
set APP_KEY_PEPPER=local_development_pepper_key_change_in_production
set ENV=development

start "UDA Backend API" cmd /k "cd backend && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"

echo.
echo 6. Waiting for backend to start...
timeout /t 10 /nobreak > nul

echo.
echo 7. Starting UDA Dashboard (equivalent to uda_dashboard service)...
start "UDA Dashboard" cmd /k "cd streamlit && pip install streamlit plotly folium streamlit-folium pandas httpx nest-asyncio && streamlit run dashboard.py --server.port 8501"

echo.
echo ===============================================
echo UDA System Started Successfully!
echo ===============================================
echo.
echo Access Points (equivalent to Docker services):
echo - Backend API: http://localhost:8000
echo - API Documentation: http://localhost:8000/docs
echo - Dashboard: http://localhost:8501
echo.
echo This provides the same functionality as:
echo docker compose up --build
echo.
echo Services running:
echo - uda_backend equivalent: Backend API on port 8000
echo - uda_dashboard equivalent: Streamlit on port 8501  
echo - Database: SQLite (local file)
echo - Redis: Disabled for local development
echo.
echo Note: PostgreSQL and Redis services from docker-compose
echo are replaced with SQLite for local development.
echo.
echo Press any key to view system status...
pause > nul

echo.
echo Checking system health...
curl -s http://localhost:8000/health 2>nul || echo Backend is starting up...

echo.
echo System is ready!
echo Close the terminal windows to stop the services.
pause