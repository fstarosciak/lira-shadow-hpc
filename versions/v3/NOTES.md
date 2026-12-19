# v3 — kafelkowany GEMM (shared memory + register blocking + float4)

> **Aktualne M4 (2026-12-19):** 10 niezależnych procesów na kształt/implementację. Najlepszy
> `tiledvec`: 40.336136 ± 0.037096 GFLOP/s dla `tn 600×256×128` = 0.621% teoretycznego FP32 peak.
> Cel 50–60% nie został osiągnięty. Pełne mediany/SD: `results/m4_gemm_summary.csv`, roofline:
> `results/m4_roofline.png`. Tabela poniżej jest historycznym pomiarem iteracji.

## Co jest
- `common/mlp_gpu.cu`: `gemm_tiled_kernel<TA,TB,VEC>` — kafelek 64×64, TK=16, wątek liczy
  mikro-kafelek 4×4 (16 akumulatorów w rejestrach), blok 256 wątków, shared memory
  z paddingiem +1 przeciw bank conflicts. `VEC` = ładowania `float4` global→shared
  (gdy wymiar ciągły dzieli się przez 4, inaczej scalar z guardami — obie ścieżki testowane).
- Dispatch w `gemm_{nn,tn,nt}_gpu(..., GemmImpl)`: v2 = kNaive, v3 = kTiled/kTiledVec.
- `versions/v3/main.cu --bench 1`: tabela GFLOP/s per wariant i kształt → `results/gemm_bench_v3.csv`.

## Historyczne wyniki (GTX 1070, 2026-11-30)
GFLOP/s (peak FP32 GTX 1070 ≈ 6500):

| kształt (M,N,K) | wariant | naive | tiled | tiled+vec |
|---|---|---|---|---|
| 128,256,600 | forward L0 | 6.10 | 13.06 | 14.71 |
| 128,100,256 | forward L1 | 4.63 | 4.71 | 5.32 |
| 600,256,128 | dW L0 (tn) | 6.59 | 27.65 | 32.19 |
| 256,100,128 | dW L1 (tn) | 3.35 | 8.21 | 9.20 |
| 128,600,256 | dA L0 (nt) | 1.47 | 20.16 | 22.61 |
| 128,256,100 | dA L1 (nt) | 1.32 | 9.60 | 11.57 |

Największy zysk na `nt` (do 17×): naiwny kernel czyta B[j,:] skokowo (każdy wątek osobny
wiersz B) — kafelkowanie zamienia to na odczyty ciągłe. `tiledvec` daje dalsze ~5–15%.

## Poprawność
- `tests/test_kernels.cu`: 3 warianty GEMM × {naive, tiled, tiledvec} × 4 kształty
  (w tym nieparzyste — ścieżka scalar) vs `gemm_*` CPU, tol 1e-4; pełny krok treningu
  kNaive i kTiledVec vs CPU. 4/4 testów OK.
- Trening `--models 2 --epochs 3`: wyniki identyczne jak v2 (loss 3.4394/3.3915).
- Pełny trening `--models 8 --epochs 30`: 6.57 s (0.82 s/model) vs v0 18.4 s/model → ~22×;
  loss 0.31–0.32, test_acc 0.63–0.70 (jak v0).

## Wąskie gardło po v3
GEMM to wciąż <1% peaku — macierze są małe (128×600×256), GPU się nie nasyca
(zgodnie z ryzykiem 3 w PROJEKT.md). Dalej: synchroniczny memcpy batcha co krok
oraz osobne kernele epilogów. Następne kroki: T2.2 arena+budżet VRAM, T2.4 batched
multi-model (blockIdx.z = model), T2.5 fused epilogi.
