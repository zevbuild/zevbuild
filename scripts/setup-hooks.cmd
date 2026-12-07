@echo off
git config core.hooksPath .githooks
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to configure git core.hooksPath.
    exit /b %ERRORLEVEL%
)
echo Git hooks path configured to .githooks
exit /b 0
