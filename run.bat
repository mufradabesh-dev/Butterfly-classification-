@echo off
echo ============================================
echo   Butterfly Classifier - Starting Server
echo ============================================
echo.
pip install flask flask-cors Pillow -q
echo.
echo Server running at: http://localhost:5000
echo Press Ctrl+C to stop.
echo.
python app.py
pause
