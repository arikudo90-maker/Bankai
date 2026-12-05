@echo off
setlocal
python "%~dp0run_kode.py" %*
exit /b %ERRORLEVEL%
