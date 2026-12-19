#!/usr/bin/env bash
# M4 — VRAM vs number of models, batch, and streams. The free before/after difference includes
# cudaMalloc and runtime rounding; arena_used/capacity describe only the project's reservation.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v6}
HIDDEN=${HIDDEN:-256}
POOL=${POOL:-2000}
TEST=${TEST:-200}
EPOCHS=${EPOCHS:-1}
REPS=${REPS:-10}
SEED=${SEED:-42}
MODELS_LIST=${MODELS_LIST:-"1 2 4 8 16"}
BATCH_LIST=${BATCH_LIST:-"32 128 512"}
STREAMS_LIST=${STREAMS_LIST:-"0 1"}
OUT=${OUT:-results/m4_vram_raw.csv}
DEPTH=$(awk -F, '{print NF}' <<< "$HIDDEN")

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "models,hidden,depth,pool,test,epochs,batch,streams,rep,seed,time_s,vram_total_bytes,vram_free_before_bytes,vram_free_after_bytes,arena_capacity_bytes,arena_used_bytes,h2d_bytes,d2h_bytes,d2d_bytes" > "$TMP_OUT"

run_one() {
  local models=$1 batch=$2 streams=$3 rep=$4 seed=$5
  local out time_s metrics metrics_csv
  out=$("$BIN" --models "$models" --gpu-models "$models" --hidden "$HIDDEN" \
        --epochs "$EPOCHS" --pool "$POOL" --test "$TEST" --batch "$batch" \
        --streams "$streams" --seed "$seed" --eval 0)
  time_s=$(echo "$out" | grep '^RESULT' | cut -d, -f5)
  metrics=$(echo "$out" | grep '^GPU_METRICS' | tail -1)
  metrics_csv=$(echo "$metrics" | awk -F, 'NF == 13 {
    print $6 "," $7 "," $8 "," $9 "," $10 "," $11 "," $12 "," $13
  }')
  if [[ -z "$time_s" || -z "$metrics_csv" ]]; then
    echo "Incomplete metrics: models=$models batch=$batch streams=$streams" >&2
    exit 1
  fi
  printf '%s,"%s",%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "$models" "$HIDDEN" "$DEPTH" "$POOL" "$TEST" "$EPOCHS" "$batch" "$streams" \
    "$rep" "$seed" "$time_s" "$metrics_csv" | tee -a "$TMP_OUT"
}

"$BIN" --models 1 --gpu-models 1 --epochs 1 --pool 200 --test 50 --batch 128 --eval 0 > /dev/null
for models in $MODELS_LIST; do
  for batch in $BATCH_LIST; do
    for streams in $STREAMS_LIST; do
      for rep in $(seq 1 "$REPS"); do
        run_one "$models" "$batch" "$streams" "$rep" "$((SEED + rep - 1))"
      done
    done
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Saved $OUT"
