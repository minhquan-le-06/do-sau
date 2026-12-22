@echo off
rem Opens the Do Sau app. The first run installs what it needs into this folder only.
setlocal
cd /d "%~dp0"
title Do Sau

if exist ".venv\Scripts\python.exe" goto libraries

set "PY="
call :try py -3.13
call :try py -3.12
call :try py -3.14
call :try py -3.11
call :try python
if not defined PY goto nopython

echo.
echo   Lan dau mo app: dang chuan bi Python rieng cho app...
%PY% -m venv .venv
if not "%errorlevel%"=="0" goto failed

:libraries
".venv\Scripts\python.exe" -c "import sys; sys.exit(open('requirements.txt').read() != open('.venv/installed.txt').read())" >nul 2>nul
if "%errorlevel%"=="0" goto start
echo   Dang cai thu vien, khoang 100 MB, chi lan dau...
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-cache-dir -q -r requirements.txt
if not "%errorlevel%"=="0" goto failed
copy /y requirements.txt ".venv\installed.txt" >nul

:start
".venv\Scripts\python.exe" -m do_sau %*
if not "%errorlevel%"=="0" goto failed
exit /b 0

rem Remember this Python in PY if it is one the libraries support: 3.11 to 3.14, 64-bit.
:try
if defined PY exit /b 0
%* -c "import sys; sys.exit(not ((3, 11) <= sys.version_info[:2] <= (3, 14) and sys.maxsize > 2**32))" >nul 2>nul
if "%errorlevel%"=="0" set "PY=%*"
exit /b 0

:nopython
echo.
echo   May chua co Python 3.11 den 3.14 ban 64-bit.
echo   Cach cai: mo PowerShell, chay lenh duoi day, roi mo lai run.bat.
echo.
echo       winget install Python.Python.3.13
echo.
pause
exit /b 1

:failed
echo.
echo   App chua chay duoc. Doc dong loi o tren.
echo   Neu loi do mang, chi can mo lai run.bat.
echo   Neu van loi, xoa thu muc .venv o day roi mo lai run.bat.
echo.
pause
exit /b 1
