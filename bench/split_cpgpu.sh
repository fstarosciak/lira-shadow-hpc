#!/usr/bin/env bash
# M4 — split of a fixed number of models between CPU (OpenMP) and GPU (v6).
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v6}
MODELS=${MODELS:-8}
EPOCHS=${EPOCHS:-5}
POOL=${POOL:-4000}
TEST=${TEST:-200}
BATCH=${BATCH:-128}
REPS=${REPS:-10}
SEED=${SEED:-42}
GPU_LIST=${GPU_LIST:-"0 2 4 6 8"}
STREAMS=${STREAMS:-1}
OUT=${OUT:-results/m4_split_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "gpu_models,cpu_models,models,pool,test,epochs,batch,streams,rep,seed,time_s" > "$TMP_OUT"

"$BIN" --models 1 --epochs 1 --pool "$POOL" --test "$TEST" --batch "$BATCH" --eval 0 \
  --streams "$STREAMS" > /dev/null

for g in $GPU_LIST; do
  for rep in $(seq 1 "$REPS"); do
    seed=$((SEED + rep - 1))
    time_s=$("$BIN" --models "$MODELS" --epochs "$EPOCHS" --pool "$POOL" --test "$TEST" \
             --batch "$BATCH" --eval 0 --gpu-models "$g" --streams "$STREAMS" --seed "$seed" \
             | grep '^RESULT' | cut -d, -f5)
    echo "$g,$((MODELS - g)),$MODELS,$POOL,$TEST,$EPOCHS,$BATCH,$STREAMS,$rep,$seed,$time_s" \
      | tee -a "$TMP_OUT"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Saved $OUT"
