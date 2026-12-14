# v2 — naiwny baseline na GPU

## Co jest
- `common/mlp_gpu.cu`: naiwne kernele — 3 warianty GEMM (jeden wątek na element C),
  `bias_relu`, `softmax_xent` (blok na próbkę, redukcje w shared memory), `db_reduce`,
  `relu_mask`, `sgd`. Każdy batch: synchroniczny `cudaMemcpy` H2D (bez pinned, bez streamów).
- `versions/v2/main.cu`: jak v0, ale `train_shadow_gpu(..., GemmImpl::kNaive)`.
- `tests/test_kernels.cu`: pełny krok treningu GPU vs CPU na losowym zbiorze 64×16×7
  (loss tol 1e-3, wagi tol 1e-3, accuracy ±0.05) — przechodzi.

## Poprawność (2026-11-30, serwer GTX 1070)
`./remote.sh test` → 4/4 OK. Porównanie z v0 (`--models 2 --epochs 3`):

| model | v0 loss / acc | v2 loss / acc |
|---|---|---|
| 0 | 3.4394 / 0.1957 / 0.1576 | 3.4394 / 0.1960 / 0.1576 |
| 1 | 3.3914 / 0.2143 / 0.1758 | 3.3915 / 0.2142 / 0.1754 |

Różnice ~1e-4 = inna kolejność akumulacji w GEMM (fp32), zgodne z tolerancją.

## Wąskie gardło (profil baseline)
- `ncu` na serwerze odpada: `ERR_NVGPUCTRPERM` (brak uprawnień do liczników GPU).
  Zapisany timeline `nsys` → `results/v2_naive.qdstrm` (importer nsys w tym środowisku
  nie działa, więc per-kernel czasy mierzymy własnym `GpuTimer` w benchu v3).
- Czas: v2 = 0.58–0.77 s/model/epoka vs v0 = 0.72 s/model/epoka (CPU, 1 wątek) —
  naiwny GPU jest tylko ~1.2× szybszy, bo każdy wątek GEMM czyta oba operandy prosto
  z global memory (brak kafelkowania) i każdy batch czeka na synchroniczny memcpy.

## Decyzja
Kolejny krok (v3): kafelkowany GEMM w shared memory + register blocking + wektoryzowane
`float4` — to główne źródło czasu. Pomiar per-kernel przez `GpuTimer` w `--bench` v3.
