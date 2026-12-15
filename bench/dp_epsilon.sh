#!/usr/bin/env bash
# T5.2 — LiRA AUC vs ε: v6 z DP-SGD, sweep po noise multiplier (σ). Dla każdego σ:
# trening MODELI modeli (wszystkie na GPU) + scoring LiRA na PROBE próbkach puli.
# CSV: noise,epsilon,models,epochs,probe,rep,auc,tpr
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v6}
MODELS=${MODELS:-16}
EPOCHS=${EPOCHS:-20}
PROBE=${PROBE:-2000}
REPS=${REPS:-3}
NOISES=${NOISES:-"2.0 1.0 0.5 0.25"}
CLIP=${CLIP:-1.0}
OUT=${OUT:-results/lira_dp.csv}

mkdir -p "$(dirname "$OUT")"
echo "noise,epsilon,models,epochs,probe,rep,auc,tpr" > "$OUT"

"$BIN" --models 1 --epochs 1 > /dev/null  # rozgrzewka

for sigma in $NOISES; do
  for rep in $(seq 1 "$REPS"); do
    out=$("$BIN" --models "$MODELS" --epochs "$EPOCHS" --dp 1 --noise "$sigma" --clip "$CLIP" \
          --lira 1 2>/dev/null)
    eps=$(echo "$out" | grep -o 'epsilon=[0-9.]*' | head -1 | cut -d= -f2)
    lira=$(echo "$out" | grep 'LiRA:' | tail -1)
    auc=$(echo "$lira" | grep -o 'AUC=[0-9.]*' | cut -d= -f2)
    tpr=$(echo "$lira" | grep -o 'FPR=[0-9.]*' | cut -d= -f2)
    echo "$sigma,$eps,$MODELS,$EPOCHS,$PROBE,$rep,$auc,$tpr" | tee -a "$OUT"
  done
done
echo "Zapisano $OUT"
