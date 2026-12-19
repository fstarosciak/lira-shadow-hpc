#!/usr/bin/env bash
# M4/T1.2 — strong scaling v1: ta sama praca, 1..MAX_THREADS wątków.
# Surowe pomiary; mediana i odchylenie są liczone w bench/analyze_m4.py.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v1}
MODELS=${MODELS:-48}  # podzielne przez 1,2,3,4,6,8,12,16 — bez schodków ostatniej rundy
POOL=${POOL:-2000}
TEST=${TEST:-200}
EPOCHS=${EPOCHS:-2}
BATCH=${BATCH:-128}
REPS=${REPS:-10}
SEED=${SEED:-42}
MAX_THREADS=${MAX_THREADS:-$(nproc)}
OUT=${OUT:-results/m4_scaling_strong_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "threads,models,pool,test,epochs,batch,rep,seed,time_s" > "$TMP_OUT"

"$BIN" --models 1 --epochs 1 --pool "$POOL" --test "$TEST" --batch "$BATCH" --eval 0 > /dev/null

for t in $(seq 1 "$MAX_THREADS"); do
  for rep in $(seq 1 "$REPS"); do
    seed=$((SEED + rep - 1))
    # RESULT zachowuje stałe pola: RESULT,wersja,modele,wątki,czas_s.
    time_s=$(OMP_NUM_THREADS=$t "$BIN" --models "$MODELS" --epochs "$EPOCHS" \
             --pool "$POOL" --test "$TEST" --batch "$BATCH" --seed "$seed" --eval 0 \
             | grep '^RESULT' | cut -d, -f5)
    echo "$t,$MODELS,$POOL,$TEST,$EPOCHS,$BATCH,$rep,$seed,$time_s" | tee -a "$TMP_OUT"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Zapisano $OUT"
