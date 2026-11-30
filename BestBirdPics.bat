@echo off
rem Double-cliquer : une fenetre demande le dossier de photos (et s'il faut traiter les sous-dossiers).
"%~dp0.venv\Scripts\python.exe" "%~dp0bestbirdpics.py" %*
pause
