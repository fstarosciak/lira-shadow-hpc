#!/usr/bin/env bash
# T5.2 — skalowanie liczbą modeli na GPU (v4 batched): models ∈ {1,2,4,...,128}, EPOCHS epok,
# REPS powtórzeń. CSV: models,epochs,rep,time_s
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v4}
EPOCHS=${EPOCHS:-5}
REPS=${REPS:-10}
MODELS_LIST=${MODELS_LIST:-"1 2 4 8 16 32 64 128"}
OUT=${OUT:-results/models_v4.csv}

mkdir -p "$(dirname "$OUT")"
echo "models,epochs,rep,time_s" > "$OUT"

"$BIN" --models 1 --epochs 1 > /dev/null  # rozgrzewka

for m in $MODELS_LIST; do
  for rep in $(seq 1 "$REPS"); do
    time_s=$("$BIN" --models "$m" --epochs "$EPOCHS" | grep '^RESULT' | cut -d, -f5)
    echo "$m,$EPOCHS,$rep,$time_s" | tee -a "$OUT"
  done
done
echo "Zapisano $OUT"
