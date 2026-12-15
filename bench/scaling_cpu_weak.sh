#!/usr/bin/env bash
# T5.2 — weak scaling v1: liczba modeli rośnie proporcjonalnie do wątków (MODELS_PER_THREAD
# modeli na wątek), więc czas powinien być ~stały. REPS powtórzeń, surowe wyniki do CSV.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v1}
MODELS_PER_THREAD=${MODELS_PER_THREAD:-2}
EPOCHS=${EPOCHS:-2}
REPS=${REPS:-10}
MAX_THREADS=${MAX_THREADS:-$(nproc)}
OUT=${OUT:-results/scaling_weak_v1.csv}

mkdir -p "$(dirname "$OUT")"
echo "threads,models,epochs,rep,time_s" > "$OUT"

"$BIN" --models 1 --epochs 1 > /dev/null  # rozgrzewka

for t in $(seq 1 "$MAX_THREADS"); do
  models=$((t * MODELS_PER_THREAD))
  for rep in $(seq 1 "$REPS"); do
    time_s=$(OMP_NUM_THREADS=$t "$BIN" --models "$models" --epochs "$EPOCHS" \
             | grep '^RESULT' | cut -d, -f5)
    echo "$t,$models,$EPOCHS,$rep,$time_s" | tee -a "$OUT"
  done
done
echo "Zapisano $OUT"
