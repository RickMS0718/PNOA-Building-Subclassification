@echo off
setlocal enabledelayedexpansion

REM =========================
REM CONFIG
REM =========================
REM DATOS INICIALES DESCARGADOS
set INPUT_DIR=C:\Users\vgonrom\Desktop\vgonrom\80p\tanda_2
set SHP_DIR=C:\Users\vgonrom\Desktop\vgonrom\80p\tanda_2\shp_buffer_building\corrected
set OUTPUT_DIR=C:\Users\vgonrom\Desktop\vgonrom\80p\tanda_2\tiles_buildings_clipped

REM Ruta a LAStools (ajústala)
set LASTOOLS_BIN=C:\lastools\bin

REM Número de cores
set CORES=8

if not exist "%OUTPUT_DIR%" mkdir "%OUTPUT_DIR%"

REM =========================
REM LOOP
REM =========================
for %%F in ("%INPUT_DIR%\*.laz") do (

    set NAME=%%~nF
    set LAZ=%%F
    set SHP=%SHP_DIR%\!NAME!.shp
    set OUT=%OUTPUT_DIR%\!NAME!.laz

    REM comprobar si existe shapefile
    if exist "!SHP!" (

        echo Procesando !NAME!

        "%LASTOOLS_BIN%\lasclip64.exe" ^
            -i "!LAZ!" ^
            -poly "!SHP!" ^
            -o "!OUT!" ^
            -cores %CORES% ^
            -v

    ) else (
        echo ⚠️ No existe SHP para !NAME!
    )
)

echo.
echo ===== FIN =====
pause