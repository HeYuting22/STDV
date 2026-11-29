#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${FE240_ROOT:?Set FE240_ROOT to the dataset directory containing train/ and test/}"
export OUTPUT_DIR="${OUTPUT_DIR:-$PWD/output}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
test -f pretrained_models/OSTrack_ep0300.pth.tar
mkdir -p "$OUTPUT_DIR"
python -u -m torch.distributed.launch --nproc_per_node=2 --master_port="${MASTER_PORT:-29700}" \
  lib/train/run_training.py --script ostrack --config fe240 \
  --save_dir "$OUTPUT_DIR" --seed 42 --use_wandb 0
