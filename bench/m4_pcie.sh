#!/usr/bin/env bash
# M4 — przepustowość i czas pinned H2D/D2H; events CUDA mierzą wyłącznie transfer.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/pcie_bench}
REPS=${REPS:-10}
SIZES=${SIZES:-"262144 1048576 4194304 16777216 67108864"}
OUT=${OUT:-results/m4_pcie_raw.csv}
mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "direction,bytes,rep,time_s,bandwidth_gb_s" > "$TMP_OUT"

for bytes in $SIZES; do
  "$BIN" --bytes "$bytes" --reps "$REPS" --direction both | \
    awk -F, 'NR > 1 {print $2 "," $3 "," $4 "," $5 "," $6}' >> "$TMP_OUT"
  echo "PCIe bytes=$bytes reps=$REPS"
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Zapisano $OUT"
