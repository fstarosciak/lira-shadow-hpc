#!/usr/bin/env bash
# M4 — skalowanie liczbą modeli w batched GPU (v4), z niezależnymi seedami.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v4}
EPOCHS=${EPOCHS:-5}
POOL=${POOL:-4000}
TEST=${TEST:-200}
BATCH=${BATCH:-128}
REPS=${REPS:-10}
SEED=${SEED:-42}
MODELS_LIST=${MODELS_LIST:-"1 2 4 8 16 32 64 128"}
OUT=${OUT:-results/m4_models_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "models,pool,test,epochs,batch,rep,seed,time_s" > "$TMP_OUT"

"$BIN" --models 1 --epochs 1 --pool "$POOL" --test "$TEST" --batch "$BATCH" --eval 0 > /dev/null

for m in $MODELS_LIST; do
  for rep in $(seq 1 "$REPS"); do
    seed=$((SEED + rep - 1))
    time_s=$("$BIN" --models "$m" --epochs "$EPOCHS" --pool "$POOL" --test "$TEST" \
             --batch "$BATCH" --seed "$seed" --eval 0 | grep '^RESULT' | cut -d, -f5)
    echo "$m,$POOL,$TEST,$EPOCHS,$BATCH,$rep,$seed,$time_s" | tee -a "$TMP_OUT"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Zapisano $OUT"
