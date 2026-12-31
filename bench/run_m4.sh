#!/usr/bin/env bash
# Full raw M4 series on a single GPU. Does not overwrite historical CSV/PNG;
# analyze_m4.py does that only after checking the completeness of all raw files.
set -euo pipefail
cd "$(dirname "$0")/.."

REPS=${REPS:-10}
SEED=${SEED:-42}
if ! [[ "$REPS" =~ ^[0-9]+$ ]] || ((REPS < 10)); then
  echo "M4 requires REPS>=10 (got: $REPS)" >&2
  exit 2
fi
export REPS SEED

run_step() {
  local name=$1
  shift
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START $name"
  if "$@" > "results/m4_${name}.log" 2>&1; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] DONE $name"
  else
    local rc=$?
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAIL $name rc=$rc" >&2
    tail -n 80 "results/m4_${name}.log" >&2
    exit "$rc"
  fi
}

{
  echo "key,value"
  echo "started_utc,$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "reps,$REPS"
  echo "base_seed,$SEED"
  echo "gpu,$(nvidia-smi --query-gpu=name --format=csv,noheader)"
  echo "pcie_max_generation,$(nvidia-smi -q | awk '/PCIe Generation/{found=1} found && /Max/{print $NF; exit}')"
  echo "pcie_max_width,$(nvidia-smi -q | awk '/Link Width/{found=1} found && /Max/{print $NF; exit}')"
  echo "cpu_threads,$(nproc)"
  echo "kernel,$(uname -srmo)"
} > results/m4_run_metadata.csv

run_step pcie bash bench/m4_pcie.sh
run_step model_scaling env MODELS=4 EPOCHS=3 POOL=4000 TEST=200 BATCH=128 \
  WIDTH_LIST="64 128 256 512" DEPTH_LIST="1 2 3 4" DEPTH_WIDTH=128 \
  POOL_LIST="2000 4000 8000 16000" BASE_HIDDEN=256 bash bench/m4_model_scaling.sh
run_step vram env HIDDEN=256 POOL=2000 TEST=200 EPOCHS=1 \
  MODELS_LIST="1 2 4 8 16" BATCH_LIST="32 128 512" STREAMS_LIST="0 1" bash bench/m4_vram.sh
run_step streams env MODELS=8 HIDDEN=256 POOL=8000 TEST=200 EPOCHS=10 BATCH=128 \
  STREAMS_LIST="0 1" bash bench/m4_streams.sh
run_step gemm bash bench/gemm.sh
run_step models env MODELS_LIST="1 2 4 8 16 32 64 128" EPOCHS=5 POOL=4000 TEST=200 BATCH=128 \
  bash bench/models_gpu.sh
run_step split env MODELS=8 EPOCHS=5 POOL=4000 TEST=200 BATCH=128 \
  GPU_LIST="0 2 4 6 8" STREAMS=1 bash bench/split_cpgpu.sh
run_step scaling_strong env MODELS=48 EPOCHS=2 POOL=2000 TEST=200 BATCH=128 MAX_THREADS=16 \
  bash bench/scaling_cpu.sh
run_step scaling_weak env MODELS_PER_THREAD=2 EPOCHS=2 POOL=2000 TEST=200 BATCH=128 MAX_THREADS=16 \
  bash bench/scaling_cpu_weak.sh
run_step lira_dp env MODELS=32 EPOCHS=30 POOL=20000 TEST=2000 BATCH=128 PROBE=2000 \
  NOISES="none 0 0.25 0.5 1.0 2.0" CLIP=1.0 LR=1.0 BASELINE_LR=0.05 STREAMS=1 EVAL=1 \
  bash bench/dp_epsilon.sh

echo "finished_utc,$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> results/m4_run_metadata.csv
echo "ALL_M4_RAW_DONE"
