@echo off
:: Setup relative path since OpenBLAS directory is now inside the project folder
set OPENBLAS_DIR=OpenBLAS-0.3.33-x64-64

echo Compiling C Deep Learning Framework with Globbing Utilities...

gcc main.c src\tensor.c src\ops.c src\layers.c src\model.c src\optim.c src\glob.c ^
    -Iinclude -I"%OPENBLAS_DIR%\include" ^
    -L"%OPENBLAS_DIR%\lib" ^
    -lopenblas ^
    -O3 -march=native -Wall -o main.exe

if %errorlevel% neq 0 (
    echo Compilation failed!
    exit /b %errorlevel%
)

echo Build successful. Copying OpenBLAS DLL from local folder...
copy /Y "%OPENBLAS_DIR%\bin\libopenblas.dll" . >nul

echo.
echo Executing verification scan...
echo.

:: ==========================================
:: THE FIX: Force OpenBLAS to utilize exactly 4 CPU threads
:: ==========================================
set OPENBLAS_NUM_THREADS=4

main.exe