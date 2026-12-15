#!/usr/bin/env bash
# T1.2 — strong scaling v1: ta sama praca (MODELS modeli), 1..MAX_THREADS wątków.
# Zapisuje surowe pomiary (jeden wiersz na przebieg); mediana i speedup liczone później w plots.py.
#
# Użycie: bench/scaling_cpu.sh            (domyślne parametry)
#         MODELS=32 EPOCHS=10 REPS=10 bench/scaling_cpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v1}
# 48 dzieli się przez 1,2,3,4,6,8,12,16 → każdy wątek dostaje tyle samo modeli i wykres speedupu
# nie ma schodków od niepełnej ostatniej rundy. 2 epoki wystarczą: każda epoka kosztuje tyle samo.
MODELS=${MODELS:-48}
EPOCHS=${EPOCHS:-2}
REPS=${REPS:-10}
MAX_THREADS=${MAX_THREADS:-$(nproc)}
OUT=${OUT:-results/scaling_v1.csv}

mkdir -p "$(dirname "$OUT")"
echo "threads,models,epochs,rep,time_s" > "$OUT"

# Rozgrzewka: pierwszy przebieg płaci za zimny cache dysku i stron pamięci — nie liczymy go.
"$BIN" --models 1 --epochs 1 > /dev/null

for t in $(seq 1 "$MAX_THREADS"); do
  for rep in $(seq 1 "$REPS"); do
    # Linia RESULT: RESULT,wersja,modele,wątki,czas_s
    time_s=$(OMP_NUM_THREADS=$t "$BIN" --models "$MODELS" --epochs "$EPOCHS" \
             | grep '^RESULT' | cut -d, -f5)
    echo "$t,$MODELS,$EPOCHS,$rep,$time_s" | tee -a "$OUT"
  done
done
echo "Zapisano $OUT"
