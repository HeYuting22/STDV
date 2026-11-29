#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FE240_ROOT:?Set FE240_ROOT}"
export OUTPUT_DIR="${OUTPUT_DIR:-$PWD/output}"
export CHECKPOINT="${CHECKPOINT:?Set CHECKPOINT to the model checkpoint path}"
export RESULTS_ROOT="${RESULTS_ROOT:-$OUTPUT_DIR/test/results}"
export EVALUATION_ROOT="${EVALUATION_ROOT:-$OUTPUT_DIR/test/evaluation}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
test -f "$CHECKPOINT"
mkdir -p "$RESULTS_ROOT" "$EVALUATION_ROOT"
CUDA_VISIBLE_DEVICES="${GPU0:-0}" python -u test_fe240.py 0 > "$EVALUATION_ROOT/gpu0.log" 2>&1 & p0=$!
CUDA_VISIBLE_DEVICES="${GPU1:-1}" python -u test_fe240.py 1 > "$EVALUATION_ROOT/gpu1.log" 2>&1 & p1=$!
trap 'kill "$p0" "$p1" 2>/dev/null || true' EXIT
s=0; wait "$p0" || s=1; wait "$p1" || s=1
test "$s" -eq 0
python evaluate.py
