#!/usr/bin/env bash
# M4 — weak scaling v1: modele ∝ wątki, więc czas powinien pozostać w przybliżeniu stały.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v1}
MODELS_PER_THREAD=${MODELS_PER_THREAD:-2}
POOL=${POOL:-2000}
TEST=${TEST:-200}
EPOCHS=${EPOCHS:-2}
BATCH=${BATCH:-128}
REPS=${REPS:-10}
SEED=${SEED:-42}
MAX_THREADS=${MAX_THREADS:-$(nproc)}
OUT=${OUT:-results/m4_scaling_weak_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "threads,models,pool,test,epochs,batch,rep,seed,time_s" > "$TMP_OUT"

"$BIN" --models 1 --epochs 1 --pool "$POOL" --test "$TEST" --batch "$BATCH" --eval 0 > /dev/null

for t in $(seq 1 "$MAX_THREADS"); do
  models=$((t * MODELS_PER_THREAD))
  for rep in $(seq 1 "$REPS"); do
    seed=$((SEED + rep - 1))
    time_s=$(OMP_NUM_THREADS=$t "$BIN" --models "$models" --epochs "$EPOCHS" \
             --pool "$POOL" --test "$TEST" --batch "$BATCH" --seed "$seed" --eval 0 \
             | grep '^RESULT' | cut -d, -f5)
    echo "$t,$models,$POOL,$TEST,$EPOCHS,$BATCH,$rep,$seed,$time_s" | tee -a "$TMP_OUT"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Zapisano $OUT"
