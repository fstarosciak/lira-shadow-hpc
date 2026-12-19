#!/usr/bin/env bash
# M4 — sync vs pinned/double-buffering: czas oraz rzeczywiste liczniki H2D/D2H/D2D.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v6}
MODELS=${MODELS:-8}
HIDDEN=${HIDDEN:-256}
POOL=${POOL:-8000}
TEST=${TEST:-200}
EPOCHS=${EPOCHS:-10}
BATCH=${BATCH:-128}
REPS=${REPS:-10}
SEED=${SEED:-42}
STREAMS_LIST=${STREAMS_LIST:-"0 1"}
OUT=${OUT:-results/m4_streams_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "models,hidden,pool,test,epochs,batch,streams,rep,seed,time_s,vram_free_before_bytes,vram_free_after_bytes,arena_capacity_bytes,arena_used_bytes,h2d_bytes,d2h_bytes,d2d_bytes" > "$TMP_OUT"

"$BIN" --models 1 --gpu-models 1 --epochs 1 --pool 200 --test 50 --batch "$BATCH" --eval 0 > /dev/null
for streams in $STREAMS_LIST; do
  for rep in $(seq 1 "$REPS"); do
    seed=$((SEED + rep - 1))
    out=$("$BIN" --models "$MODELS" --gpu-models "$MODELS" --hidden "$HIDDEN" \
          --epochs "$EPOCHS" --pool "$POOL" --test "$TEST" --batch "$BATCH" \
          --streams "$streams" --seed "$seed" --eval 0)
    time_s=$(echo "$out" | grep '^RESULT' | cut -d, -f5)
    metrics=$(echo "$out" | grep '^GPU_METRICS' | tail -1)
    metrics_csv=$(echo "$metrics" | awk -F, 'NF == 13 {
      print $7 "," $8 "," $9 "," $10 "," $11 "," $12 "," $13
    }')
    if [[ -z "$time_s" || -z "$metrics_csv" ]]; then
      echo "Niekompletne metryki streams=$streams rep=$rep" >&2
      exit 1
    fi
    printf '%s,"%s",%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
      "$MODELS" "$HIDDEN" "$POOL" "$TEST" "$EPOCHS" "$BATCH" "$streams" "$rep" "$seed" \
      "$time_s" "$metrics_csv" | tee -a "$TMP_OUT"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Zapisano $OUT"
