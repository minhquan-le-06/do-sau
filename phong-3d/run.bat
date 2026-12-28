@echo off
rem Workbench launcher for phong-3d. Shares the Python .venv with ..\do-sau.
setlocal
cd /d "%~dp0"
title Phong 3D

set "VENV=..\do-sau\.venv"
set "PYVENV=%VENV%\Scripts\python.exe"

if exist "%PYVENV%" goto libraries

set "PY="
call :try py -3.13
call :try py -3.12
call :try py -3.14
call :try py -3.11
call :try python
if not defined PY goto nopython

echo.
echo   Lan dau mo: dang chuan bi Python rieng trong ..\do-sau\.venv...
%PY% -m venv "%VENV%"
if not "%errorlevel%"=="0" goto failed

:libraries
"%PYVENV%" -c "import cv2, httpx, numpy, onnxruntime, PIL, pytest, scipy, skimage, starlette" >nul 2>nul
if "%errorlevel%"=="0" goto dispatch
echo   Dang cai thu vien cho do-sau va phong-3d (chi lan dau)...
"%PYVENV%" -m pip install --disable-pip-version-check --no-cache-dir -q -r "..\do-sau\requirements-dev.txt"
if not "%errorlevel%"=="0" goto failed
copy /y "..\do-sau\requirements.txt" "%VENV%\installed.txt" >nul

:dispatch
if "%~1"=="" goto menu
if /i "%~1"=="test" goto cmd_test
if /i "%~1"=="results" goto cmd_results
if /i "%~1"=="list" goto cmd_list
if /i "%~1"=="shell" goto cmd_shell
if /i "%~1"=="kernel" goto cmd_kernel
if /i "%~1"=="help" goto cmd_help
if /i "%~1"=="-h" goto cmd_help
if /i "%~1"=="--help" goto cmd_help

rem Pass-through: run.bat <module> [args...] -> python -m phong_3d.<module> [args...]
"%PYVENV%" -c "import runpy, sys; mod = 'phong_3d.' + sys.argv[1]; sys.argv = [mod, *sys.argv[2:]]; runpy.run_module(mod, run_name='__main__', alter_sys=True)" %*
exit /b %errorlevel%

:cmd_test
"%PYVENV%" -m pytest -q %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:cmd_results
call :show_results
exit /b %errorlevel%

:cmd_list
call :show_modules
exit /b %errorlevel%

:cmd_kernel
"%PYVENV%" -c "import runpy, sys; sys.argv = ['kernel/build.py', *sys.argv[2:]]; runpy.run_path('kernel/build.py', run_name='__main__')" %*
exit /b %errorlevel%

:cmd_shell
echo.
echo   Da kich hoat moi truong ..\do-sau\.venv tai thu muc phong-3d.
echo   Vi du:
echo     pytest -q
echo     python -m phong_3d.steps --help
echo     python -m phong_3d.predict --help
echo     python kernel\build.py
echo.
set "PATH=%~dp0..\do-sau\.venv\Scripts;%PATH%"
set "PROMPT=(phong-3d) $P$G"
cmd /k
exit /b 0

:cmd_help
echo.
echo   Cach dung phong-3d\run.bat:
echo     run.bat                     Mo menu tuong tac
echo     run.bat test                Chay toan bo pytest cua phong-3d
echo     run.bat results             In tom tat results.json / improved.json / app.json
echo     run.bat list                Liet ke cac module trong phong_3d\
echo     run.bat shell               Mo cmd da kich hoat .venv de go lenh truc tiep
echo     run.bat kernel [args...]    Chay kernel\build.py [args...]
echo     run.bat ^<module^> [args...]  Chay python -m phong_3d.^<module^> [args...]
echo.
exit /b 0

:menu
echo.
echo   ====================================================
echo     Phong 3D - Ban do va thu nghiem model CV
echo   ====================================================
echo.
echo     [1] Chay toan bo bai test (pytest -q)
echo     [2] Xem tom tat ket qua da do (JSON)
echo     [3] Mo cua so lenh (shell) da kich hoat .venv
echo     [4] Xem danh sach module trong phong_3d\
echo     [0] Thoat
echo.
set "CHOICE="
set /p "CHOICE=  Chon so (0-4): "
if "%CHOICE%"=="1" (
    echo.
    "%PYVENV%" -m pytest -q
    echo.
    pause
    goto menu
)
if "%CHOICE%"=="2" (
    echo.
    call :show_results
    echo.
    pause
    goto menu
)
if "%CHOICE%"=="3" goto cmd_shell
if "%CHOICE%"=="4" (
    echo.
    call :show_modules
    echo.
    pause
    goto menu
)
if "%CHOICE%"=="0" exit /b 0
goto menu

:show_results
"%PYVENV%" -c "import json, pathlib; p = pathlib.Path('.'); app = json.loads((p/'app.json').read_text(encoding='utf-8')); print('=== app.json (median%% / p90%% qua app) ==='); [print(f'  {k:18s} | read(0/1/3): {v[\"read\"][\"0\"][0]:5.2f} / {v[\"read\"][\"1\"][0]:4.2f} / {v[\"read\"][\"3\"][0]:4.2f} (p90 {v[\"read\"][\"3\"][1]:5.2f}) | guessed(3): {v[\"guessed\"][\"3\"][0]:4.2f}') for k, v in app.items()]; imp = json.loads((p/'improved.json').read_text(encoding='utf-8')); print('\n=== improved.json (ghep da anh walk-test) ==='); [print(f'  {k:22s} | joined {v[\"photos joined\"]}/{v[\"photos\"]} (largest {v[\"of them in the largest group of the room\"]}) | cross-photo 3-known: {v[\"errors\"][\"alone, 3 known in another photo\"][\"median\"][0]*100:.2f}%% -> {v[\"errors\"][\"joined, 3 known in another photo\"][\"median\"][0]*100:.2f}%%') for k, v in imp['photos joined'].items() if 'test' in k]; g = imp['glass']; print(f'\n=== glass ({g[\"pictures\"]} anh) ===\n  as-is: {g[\"as the model says\"][\"points seen through\"][0]*100:.1f}%% | mask: {g[\"told where the glass is\"][\"points seen through\"][0]*100:.1f}%% | CLIPSeg: {g[\"glass found by CLIPSeg\"][\"points seen through\"][0]*100:.1f}%% (IoU {g[\"overlap of the glass found with the true glass\"]:.3f})')"
exit /b %errorlevel%

:show_modules
"%PYVENV%" -c "import ast, pathlib; [print(f'  {f.stem:14s}  {(ast.get_docstring(ast.parse(f.read_text(encoding=\"utf-8\"))) or \"\").splitlines()[0][:85]}') for f in sorted(pathlib.Path('phong_3d').glob('*.py')) if f.stem != '__init__']"
exit /b %errorlevel%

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
echo   Khong chuan bi duoc moi truong cho phong-3d. Doc dong loi o tren.
echo   Neu loi do mang, chi can mo lai run.bat.
echo.
pause
exit /b 1
