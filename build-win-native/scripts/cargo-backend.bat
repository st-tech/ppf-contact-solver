@echo off
REM File: scripts/cargo-backend.bat
REM Code: Claude Code
REM Review: Ryoichi Ando (ryoichi.ando@zozo.com)
REM License: Apache v2.0
REM
REM One backend's `cargo build --release --features <backend>` into its own
REM target\<backend>, run in the background by build.bat through
REM `start "" /b cmd /d /c call scripts\cargo-backend.bat <backend>`, with its
REM output redirected to CARGO_LOGS\<backend>.log, and with the environment build.bat set for that backend (PATH, ROCM_PATH and the
REM rest) inherited at the `start`, and SRC_DIR, BUILD_WIN and CARGO_LOGS among
REM it. The exit code goes to CARGO_LOGS\<backend>.exit once cargo has returned,
REM written under another name and renamed, so a reader never sees it half
REM written; scripts\cargo_wait.py waits for that file.
REM
REM No label and no goto, for the reason scripts\build-cuda.bat records: in a
REM file with LF line endings cmd.exe can miss a label.

setlocal
set "BACKEND=%~1"
set "CARGO_TARGET_DIR=%SRC_DIR%\target\%BACKEND%"
REM The embedded interpreter's python3.exe, which build.bat copies beside
REM python.exe, first on PATH: the build scripts run `python3`, and without it a
REM bare `python3` is the App-execution-alias store stub.
set "PATH=%BUILD_WIN%\python;%PATH%"
cd /d "%SRC_DIR%"
echo [clock %TIME%] cargo build --release --features %BACKEND% into %CARGO_TARGET_DIR%
cargo build --release --features %BACKEND%
set "RC=%ERRORLEVEL%"
echo [clock %TIME%] cargo build for %BACKEND% exited %RC%
> "%CARGO_LOGS%\%BACKEND%.exit.tmp" echo %RC%
move /y "%CARGO_LOGS%\%BACKEND%.exit.tmp" "%CARGO_LOGS%\%BACKEND%.exit" >nul
exit /b %RC%
