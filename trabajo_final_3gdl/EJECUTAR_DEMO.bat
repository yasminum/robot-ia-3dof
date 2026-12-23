@echo off
title ROBOT-IA 3 GDL - Demo Interactiva Unificada (Grupo 2 UNI)
set PYTHON_EXE="c:\Users\yurrego\OneDrive - EFICITEC S.A.C\Documentos\ROBOTICA Y SISTEMAS AUTONOMOS\.venv\Scripts\python.exe"
if exist %PYTHON_EXE% (
    %PYTHON_EXE% "%~dp0src\demo_gui.py"
) else (
    python "%~dp0src\demo_gui.py"
)
pause
