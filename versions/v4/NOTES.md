# v4 — batched multi-model + arena + fused epilog

## Co jest
- `gemm_tiled_batched_kernel<TA,TB,VEC,FUSE>`: `blockIdx.z` = model; wagi/aktywacje/delty
  wszystkich modeli w ciągłych buforach `[model][...]` ze stride'ami. `FUSE`: epilog GEMM
  dodaje bias i ReLU (T2.5) — jeden kernel zamiast GEMM + osobny bias_relu.
- Wszystkie bufory GPU z jednej areny (`batched_gpu_create`, T2.2) — jedna alokacja
  zamiast 6×n_models `cudaMalloc`.
- Batched wersje softmax / db_reduce / relu_mask / sgd.
- `versions/v4/main.cu` wypisuje budżet VRAM (`print_vram_budget`).

## Pułapki znalezione podczas testów (oba złapane przez test/memcheck)
1. `relu_mask_batched_kernel` używał jednego stride dla `act` i `delta` (różne rozmiary).
2. `sgd_batched_kernel`/`relu_mask_batched_kernel`: guard `idx >= gridDim*blockDim` pozwalał
   na `m >= n_models` (zaokrąglenie bloku w górę) → OOB read/write poza areną.
   Poprawione: dokładny guard `idx >= n_models * n`. `compute-sanitizer memcheck`: 0 błędów.

## Wyniki (GTX 1070, 2026-11-30)
- Testy 6/6, w tym `test_batched`: 4 modele batched vs CPU — loss tol 1e-3.
- Poprawność: `--models 8 --epochs 3` — loss/acc identyczne jak v0/v2/v3 (m=0: 3.4394).
- Czas: 32 modele × 30 epok = 22.3 s (v3 sekwencyjnie po modelach: 26.3 s; v0 CPU: ~590 s).
- VRAM: 8.41/8.50 GB wolne, 2.42 MB/model → zmieści się ~3480 modeli (budżet liczony przed alokacją).

## Wąskie gardło po v4
Per-batch synchroniczny `cudaMemcpy` H2D każdego modelu (n_models × 2 memcpy na batch)
i małe kernele (B=128) — GPU czeka na transfery. Następne: v5 DP-SGD, v6 pinned +
streamy + double buffering + podział CPU/GPU.
