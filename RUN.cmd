@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "page=%~dp0START.html"
if not exist "%page%" goto missing
for %%F in ("%page%") do if %%~zF LEQ 0 goto missing
if /i "%~1"=="check" (
    echo OK - START.html is available.
    exit /b 0
)
start "" "%page%"
if errorlevel 1 goto browser
exit /b 0

:missing
echo START.html is missing or empty. Extract the entire ZIP before running RUN.cmd.
if /i not "%~1"=="check" pause
exit /b 1

:browser
echo Please open START.html in Chrome, Edge or Firefox.
pause
exit /b 2
