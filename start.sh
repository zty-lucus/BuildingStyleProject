#!/bin/bash
echo "========================================"
echo "  建筑风格智能识别系统 - 启动中..."
echo "========================================"

export HF_ENDPOINT=https://hf-mirror.com

# 检查 Python
if ! command -v python3 &> /dev/null; then
    echo "[错误] 未找到 Python3"
    exit 1
fi

# 检查依赖
echo "[1/2] 检查依赖..."
python3 -c "import streamlit" 2>/dev/null || pip3 install -r requirements.txt

# 启动
echo "[2/2] 启动 Streamlit 服务..."
echo ""
echo "  访问地址: http://localhost:8501"
echo ""
echo "========================================"

python3 -m streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port 8501
