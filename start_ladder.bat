@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not exist "config.json" (
    echo [提示] 未检测到 config.json，将使用命令行参数或交互式输入 user_id / bot_key。
    echo       你也可以复制 config.example.json 为 config.json 后填入账号信息。
    echo.
)

set "PY_EXE=python"
if exist "..\..\backend\.venv\Scripts\python.exe" (
    set "PY_EXE=..\..\backend\.venv\Scripts\python.exe"
) else if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
)

echo 使用 Python: %PY_EXE%
"%PY_EXE%" run_ladder.py %*
pause
