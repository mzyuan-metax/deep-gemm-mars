#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# deep-gemm-mars 依赖安装（离线感知）。
#
# 纯 Python 包：运行依赖 = Mars HTHPCC 版 PyTorch（平台栈提供，通常已就绪）。
# 本脚本：
#   1. 检查解释器可见 torch（Mars HTHPCC 构建）与 CUDA 设备；
#   2. 若给定 deep_gemm wheel 路径（参数或 dist/ 自动探测），离线安装
#      （--no-index --no-deps）；
#   3. 回读核验（pip show + import）。
#
# 用法：
#   bash mars/scripts/install_deps.sh [wheel路径] [--python PATH]
# ---------------------------------------------------------------------------
set -eu

PY="${DG_TEST_PYTHON:-python3}"
WHEEL=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --python) PY="$2"; shift 2 ;;
        *) WHEEL="$1"; shift ;;
    esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"

echo "== deep-gemm-mars install_deps =="
echo "python: $PY"

# 1) torch 检查（平台栈）
"$PY" - <<'EOF'
import os, sys
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
try:
    import torch
except ImportError:
    sys.exit("FATAL: torch not importable — 需要 Mars HTHPCC 版 PyTorch（平台栈）")
print(f"torch {torch.__version__}; cuda available: {torch.cuda.is_available()}")
EOF

# 2) wheel 探测
if [[ -z "$WHEEL" ]]; then
    WHEEL="$(ls -t "$REPO_ROOT"/dist/deep_gemm-*-py3-none-any.whl 2>/dev/null | head -1 || true)"
fi
if [[ -n "$WHEEL" && -f "$WHEEL" ]]; then
    echo "installing wheel: $WHEEL"
    "$PY" -m pip install --no-index --no-deps "$WHEEL"
else
    echo "no wheel given/found — 跳过安装（仅依赖检查）；构建：python setup.py bdist_wheel"
fi

# 3) 回读核验
"$PY" - <<'EOF'
import os, sys
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")
try:
    import deep_gemm
    print(f"deep_gemm {deep_gemm.__version__} from {os.path.dirname(deep_gemm.__file__)}")
except ImportError as e:
    sys.exit(f"FATAL: deep_gemm not importable: {e}")
EOF
echo "install_deps: OK"
