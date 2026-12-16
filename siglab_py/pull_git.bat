@echo off
setlocal EnableDelayedExpansion

REM ============================================================
REM  siglab_py - Pull latest changes and update dev + master
REM ============================================================

set "REPO_DIR=C:\dev\siglab\siglab_py"
set "REMOTE=origin"

REM --- Sanity check: repo directory must exist ---
if not exist "%REPO_DIR%\.git" (
    echo [ERROR] Git repository not found at "%REPO_DIR%".
    echo         Please verify the path or clone the repo first.
    exit /b 1
)

REM --- Move into the repo ---
pushd "%REPO_DIR%"
if errorlevel 1 (
    echo [ERROR] Failed to change directory to "%REPO_DIR%".
    exit /b 1
)

REM --- Make sure git is available ---
where git >nul 2>&1
if errorlevel 1 (
    echo [ERROR] git is not on PATH.
    popd
    exit /b 1
)

REM --- Fetch all remote refs (prune deleted branches) ---
echo [INFO] Fetching from %REMOTE%...
git fetch %REMOTE% --prune
if errorlevel 1 (
    echo [ERROR] git fetch failed.
    popd
    exit /b 1
)

REM --- Update master ---
echo.
echo [INFO] Updating branch: master
git checkout master
if errorlevel 1 (
    echo [ERROR] Could not checkout master.
    popd
    exit /b 1
)
git pull --ff-only %REMOTE% master
if errorlevel 1 (
    echo [WARN] Fast-forward pull failed for master.
    echo        You may have local commits or a diverged branch.
    echo        Resolve manually, then re-run this script.
    popd
    exit /b 1
)

REM --- Update dev ---
echo.
echo [INFO] Updating branch: dev
git checkout dev
if errorlevel 1 (
    echo [ERROR] Could not checkout dev.
    popd
    exit /b 1
)
git pull --ff-only %REMOTE% dev
if errorlevel 1 (
    echo [WARN] Fast-forward pull failed for dev.
    echo        You may have local commits or a diverged branch.
    echo        Resolve manually, then re-run this script.
    popd
    exit /b 1
)

git pull

REM --- Return to master (or leave on dev, your choice) ---
git checkout master
if errorlevel 1 (
    echo [WARN] Could not switch back to master.
)

git pull

echo.
echo [DONE] Both 'dev' and 'master' are up to date.
popd
endlocal
exit /b 0