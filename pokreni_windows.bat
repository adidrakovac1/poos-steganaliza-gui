@echo off
rem Dvoklik pokrece aplikaciju. Prvi put pravi okruzenje i instalira biblioteke.
cd /d "%~dp0"
set "OKR=%USERPROFILE%\.poos_gui_okruzenje"
fc /b requirements.txt "%OKR%\instalirano.txt" >nul 2>&1 && goto start
echo Instaliram biblioteke, traje nekoliko minuta. Aplikacija se poslije otvara sama.
if not exist "%OKR%\Scripts\python.exe" (py -3.12 -m venv "%OKR%" || py -3.13 -m venv "%OKR%" || py -3.11 -m venv "%OKR%")
if errorlevel 1 (echo Potreban je Python 3.11, 3.12 ili 3.13 sa python.org & pause & exit /b 1)
"%OKR%\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (echo Instalacija nije uspjela. & pause & exit /b 1)
copy /y requirements.txt "%OKR%\instalirano.txt" >nul
:start
start "" "%OKR%\Scripts\pythonw.exe" desktop.py
