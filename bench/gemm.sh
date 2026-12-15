#!/usr/bin/env bash
# T5.2 — bench kerneli GEMM (v3 --bench): CSV BENCH,variant,impl,M,N,K,gflops → results/gemm_bench_v3.csv
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/gemm_bench_v3.csv}
mkdir -p "$(dirname "$OUT")"
build/v3 --bench 1 | grep '^BENCH' > "$OUT"
echo "Zapisano $OUT"
