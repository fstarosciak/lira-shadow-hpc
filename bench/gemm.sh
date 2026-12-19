#!/usr/bin/env bash
# M4 — GEMM v3: REPS niezależnych procesów; każdy wykonuje 50 launchy po rozgrzewce.
# Surowe GFLOP/s trafiają do CSV; mediana/odchylenie i roofline powstają w analyze_m4.py.
set -euo pipefail
cd "$(dirname "$0")/.."
REPS=${REPS:-10}
OUT=${OUT:-results/m4_gemm_raw.csv}
mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "rep,variant,impl,M,N,K,gflops" > "$TMP_OUT"

for rep in $(seq 1 "$REPS"); do
  build/v3 --bench 1 | grep '^BENCH' | awk -F, -v rep="$rep" 'NR > 1 {
    print rep "," $2 "," $3 "," $4 "," $5 "," $6 "," $7
  }' >> "$TMP_OUT"
  echo "GEMM rep=$rep/$REPS"
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Zapisano $OUT"
