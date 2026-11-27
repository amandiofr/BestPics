@echo off
rem Glisser-deposer un dossier de photos sur ce fichier, ou double-cliquer pour choisir le dossier.
"%~dp0.venv\Scripts\python.exe" "%~dp0bestpics.py" %*
pause
