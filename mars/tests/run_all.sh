#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# deep-gemm-mars one-click functional test runner (Mars HTHPCC real card).
#
# What it does:
#   1. exports HPCC_PATH before any torch import (Mars torch decides its
#      device backend from the environment at import time);
#   2. takes the shared GPU lock (flock) and pins the test to one GPU;
#   3. runs every suite under mars/tests/ (numerical + contract + platform
#      gating), logging each to mars/tests/logs/<timestamp>/;
#   4. prints a PASS/FAIL summary and exits non-zero on any failure.
#
# Usage:
#   bash mars/tests/run_all.sh [--bench] [--gpu N] [--python PATH]
#
#   --bench        also run mars/benchmarks/bench_gemm.py (perf observation)
#   --gpu N        GPU index to pin (default: ${DG_TEST_GPU:-1})
#   --python PATH  interpreter with Mars torch + deep_gemm importable
#                  (default: ${DG_TEST_PYTHON:-python3})
#
# Environment overrides:
#   HPCC_PATH              (default /opt/hpcc)
#   DG_GPU_LOCK            (default /home/test/.gpu-test.lock)
#   PYTHONPATH             pre-set to expose the deep_gemm install (e.g. an
#                          isolated venv site-packages) when the chosen
#                          interpreter does not already see deep_gemm.
#
# Conditions: Mars GPU idle (check with ht-smi), Mars HTHPCC torch installed
# in the chosen interpreter, deep_gemm wheel installed (or repo root on
# sys.path -- this script adds it automatically).
# ---------------------------------------------------------------------------
set -u

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TESTS_DIR="$REPO_ROOT/mars/tests"
LOG_DIR="$TESTS_DIR/logs/$(date +%Y%m%d-%H%M%S)"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
GPU="${DG_TEST_GPU:-1}"
PY="${DG_TEST_PYTHON:-python3}"
LOCK="${DG_GPU_LOCK:-/home/test/.gpu-test.lock}"
RUN_BENCH=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --bench) RUN_BENCH=1; shift ;;
        --gpu) GPU="$2"; shift 2 ;;
        --python) PY="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

export CUDA_VISIBLE_DEVICES="$GPU"
mkdir -p "$LOG_DIR"

echo "=== deep-gemm-mars functional test run ==="
echo "repo:      $REPO_ROOT"
echo "python:    $PY ($($PY --version 2>&1))"
echo "HPCC_PATH: $HPCC_PATH"
echo "GPU:       $CUDA_VISIBLE_DEVICES"
echo "logs:      $LOG_DIR"

# Sanity: interpreter sees torch + deep_gemm before touching the GPU lock.
DG_REPO_ROOT="$REPO_ROOT" "$PY" - <<'EOF'
import os, sys
repo = os.environ["DG_REPO_ROOT"]
if os.path.isdir(os.path.join(repo, "deep_gemm")):
    sys.path.insert(0, repo)
import torch
import deep_gemm
print(f"torch {torch.__version__}; deep_gemm {deep_gemm.__version__} "
      f"from {os.path.dirname(deep_gemm.__file__)}")
print(f"cuda available: {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "no CUDA device visible"
EOF
if [[ $? -ne 0 ]]; then
    echo "FATAL: interpreter cannot import torch/deep_gemm" >&2
    exit 3
fi

SUITES=(test_gemm test_attention test_utils test_hyperconnection test_contract test_mars_platform)
FAILED=()
PASSED=()

run_suite() {
    local name="$1"
    echo ""
    echo "--- suite: $name ---"
    if "$PY" "$TESTS_DIR/${name}.py" > "$LOG_DIR/${name}.log" 2>&1; then
        echo "PASS $name"
        PASSED+=("$name")
    else
        echo "FAIL $name (see $LOG_DIR/${name}.log)"
        tail -5 "$LOG_DIR/${name}.log"
        FAILED+=("$name")
    fi
}

# GPU-serial section: hold the shared lock for the whole run.
exec 9>"$LOCK"
if ! flock -w 7200 9; then
    echo "FATAL: could not acquire GPU lock $LOCK within 7200s" >&2
    exit 4
fi

for s in "${SUITES[@]}"; do
    run_suite "$s"
done

if [[ $RUN_BENCH -eq 1 ]]; then
    echo ""
    echo "--- bench: mars/benchmarks/bench_gemm.py ---"
    if "$PY" "$REPO_ROOT/mars/benchmarks/bench_gemm.py" \
            > "$LOG_DIR/bench.log" 2>&1; then
        echo "PASS bench (results in $LOG_DIR/bench.log)"
        tail -3 "$LOG_DIR/bench.log"
    else
        echo "FAIL bench (see $LOG_DIR/bench.log)"
        FAILED+=("bench")
    fi
fi

# Release the lock (fd 9) happens automatically at script exit.
echo ""
echo "=== summary: ${#PASSED[@]} passed, ${#FAILED[@]} failed ==="
[[ ${#PASSED[@]} -gt 0 ]] && echo "passed:  ${PASSED[*]}"
[[ ${#FAILED[@]} -gt 0 ]] && { echo "failed:  ${FAILED[*]}"; exit 1; }
echo "ALL SUITES PASS"
