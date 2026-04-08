@echo off
cd /d "%~dp0"
echo Route Optimization App Baslatiliyor...
echo Lutfen pencereyi kapatmayin.

:: Start the server in the background
start /B python server.py

:: Wait for server to initialize
timeout /t 3 /nobreak >nul

:: Open browser
start http://127.0.0.1:5000

echo Uygulama tarayicida acildi.
echo Kapatmak icin bu pencereyi kapatin.
pause
