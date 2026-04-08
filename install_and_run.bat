@echo off
echo Kutuphaneler kontrol ediliyor ve yukleniyor...
pip install pandas numpy scipy scikit-learn flask openpyxl xlrd
echo.
echo Tum kurulumlar tamamlandi. Uygulama baslatiliyor...
timeout /t 2 >nul
call start_app.bat
