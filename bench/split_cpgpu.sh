#!/usr/bin/env bash
# T5.2 — krzywa podziału CPU/GPU (v6): gpu_models ∈ GPU_LIST przy stałej liczbie modeli
# (MODELS), reszta modeli na CPU (OpenMP). CSV: gpu_models,cpu_models,rep,time_s
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v6}
MODELS=${MODELS:-8}
EPOCHS=${EPOCHS:-10}
REPS=${REPS:-5}
GPU_LIST=${GPU_LIST:-"0 2 4 6 8"}
OUT=${OUT:-results/split_v6.csv}

mkdir -p "$(dirname "$OUT")"
echo "gpu_models,cpu_models,rep,time_s" > "$OUT"

"$BIN" --models 1 --epochs 1 > /dev/null  # rozgrzewka

for g in $GPU_LIST; do
  for rep in $(seq 1 "$REPS"); do
    time_s=$("$BIN" --models "$MODELS" --epochs "$EPOCHS" --gpu-models "$g" \
             | grep '^RESULT' | cut -d, -f5)
    echo "$g,$((MODELS - g)),$rep,$time_s" | tee -a "$OUT"
  done
done
echo "Zapisano $OUT"
