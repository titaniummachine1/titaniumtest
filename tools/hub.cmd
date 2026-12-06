@echo off
rem Stable entry point for the ONE published Titanium Hub (D35).
rem dist/CURRENT names the immutable build dir; publish_hub.ps1 flips it last.
setlocal
set "HUB_ROOT=%~dp0.."
if not exist "%HUB_ROOT%\dist\CURRENT" (
  echo HUB NOT PUBLISHED: "%HUB_ROOT%\dist\CURRENT" is missing.
  echo Run tools\publish_hub.ps1 with explicit TI_ALLOW_OPTIMIZED=1 GO.
  exit /b 1
)
set "HUB_ID="
set /p HUB_ID=<"%HUB_ROOT%\dist\CURRENT"
if not defined HUB_ID (
  echo HUB NOT PUBLISHED: dist\CURRENT is empty.
  exit /b 1
)
"%HUB_ROOT%\dist\builds\%HUB_ID%\ti.exe" %*
exit /b %ERRORLEVEL%
