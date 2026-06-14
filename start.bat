@echo off
chcp 65001 >nul
title 建筑风格智能识别系统

echo ========================================
echo   建筑风格智能识别系统 - 启动中...
echo ========================================
echo.

set HF_ENDPOINT=https://hf-mirror.com

:: 检查 Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到 Python，请先安装 Python 3.10+
    pause
    exit /b 1
)

:: 检查依赖
echo [1/2] 检查依赖...
pip show streamlit >nul 2>&1
if errorlevel 1 (
    echo [提示] 正在安装依赖...
    pip install -r requirements.txt
)

:: 启动
echo [2/2] 启动 Streamlit 服务...
echo.
echo   访问地址: http://localhost:8501
echo.
echo ========================================

python -m streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port 8501

pause
