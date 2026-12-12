@echo off
rem ============================================================================
rem  menu.bat -- double-click entry point for the Qwen4-35B-FP8 Windows ARM64 port.
rem
rem  The menu itself lives in menu.ps1 (English by default, switchable to Chinese;
rem  compatible with Windows PowerShell 5.1 and PowerShell 7+). This wrapper only
rem  sets the UTF-8 code page and hands off, so the menu is the same whether you
rem  double-click this file or run "pwsh -File menu.ps1" / "powershell -File menu.ps1".
rem
rem  "<nul" matters: chcp.com swallows whatever is on stdin, which would eat the
rem  piped input of an automated run (and any type-ahead in an interactive one).
rem  Passing %* through lets "menu.bat 1" auto-pick option 1 for a test harness.
rem
rem  ASCII-only on purpose: the UI text (English + Chinese) is in menu.ps1, which
rem  is UTF-8 with BOM so PS5.1 decodes the Chinese correctly.
rem ============================================================================
chcp 65001 >nul <nul
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%ROOT%\menu.ps1" %*
echo.
pause
