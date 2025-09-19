@echo off
echo 🌊 UDA Manual Setup Script
echo ========================

echo.
echo 1. Setting up Python environment...
python -m venv uda_env
call uda_env\Scripts\activate.bat

echo.
echo 2. Installing backend dependencies...
cd backend
pip install -r requirements.txt

echo.
echo 3. Installing Streamlit dependencies...
cd ..\streamlit
pip install streamlit plotly folium streamlit-folium pandas httpx nest-asyncio

echo.
echo 4. Setting up environment configuration...
cd ..
copy .env.example .env

echo.
echo 🚀 Setup complete!
echo.
echo Next steps:
echo 1. Edit .env file with your configuration
echo 2. Run: python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000
echo 3. In another terminal: streamlit run streamlit\dashboard.py
echo.
pause