#!/usr/bin/env bash
# M4 — czas treningu vs szerokość, głębokość i rozmiar poolu; wykresy log-log robi analyze_m4.py.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v4}
MODELS=${MODELS:-4}
POOL=${POOL:-4000}
TEST=${TEST:-200}
EPOCHS=${EPOCHS:-3}
BATCH=${BATCH:-128}
REPS=${REPS:-10}
SEED=${SEED:-42}
WIDTH_LIST=${WIDTH_LIST:-"64 128 256 512"}
DEPTH_LIST=${DEPTH_LIST:-"1 2 3 4"}
DEPTH_WIDTH=${DEPTH_WIDTH:-128}
POOL_LIST=${POOL_LIST:-"2000 4000 8000 16000"}
BASE_HIDDEN=${BASE_HIDDEN:-256}
OUT=${OUT:-results/m4_model_scaling_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "scale,hidden,depth,pool,models,test,epochs,batch,rep,seed,time_s" > "$TMP_OUT"

run_one() {
  local scale=$1 hidden=$2 depth=$3 pool=$4 rep=$5 seed=$6
  local out time_s
  out=$("$BIN" --models "$MODELS" --hidden "$hidden" --epochs "$EPOCHS" --pool "$pool" \
        --test "$TEST" --batch "$BATCH" --seed "$seed" --eval 0)
  time_s=$(echo "$out" | grep '^RESULT' | cut -d, -f5)
  if [[ -z "$time_s" ]]; then echo "Brak RESULT: scale=$scale hidden=$hidden pool=$pool" >&2; exit 1; fi
  printf '%s,"%s",%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$scale" "$hidden" "$depth" "$pool" "$MODELS" "$TEST" "$EPOCHS" "$BATCH" "$rep" "$seed" "$time_s" \
    | tee -a "$TMP_OUT"
}

"$BIN" --models 1 --hidden "$BASE_HIDDEN" --epochs 1 --pool 200 --test 50 --batch "$BATCH" --eval 0 > /dev/null

for width in $WIDTH_LIST; do
  for rep in $(seq 1 "$REPS"); do
    run_one width "$width" 1 "$POOL" "$rep" "$((SEED + rep - 1))"
  done
done
for depth in $DEPTH_LIST; do
  hidden=$DEPTH_WIDTH
  for ((i = 1; i < depth; ++i)); do hidden="$hidden,$DEPTH_WIDTH"; done
  for rep in $(seq 1 "$REPS"); do
    run_one depth "$hidden" "$depth" "$POOL" "$rep" "$((SEED + rep - 1))"
  done
done
for pool in $POOL_LIST; do
  for rep in $(seq 1 "$REPS"); do
    run_one pool "$BASE_HIDDEN" 1 "$pool" "$rep" "$((SEED + rep - 1))"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Zapisano $OUT"
