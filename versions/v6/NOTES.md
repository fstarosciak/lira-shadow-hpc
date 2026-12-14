# v6 — system: CPU+GPU jednocześnie, pinned + streamy + double buffering, LiRA

## Co jest
- `train_shadow_batched_gpu_ids(..., use_streams, out_params)`: trenuje wskazaną listę modeli
  na GPU. `use_streams=true`: 2 pinned bufory hosta (`cudaMallocHost`) + 2 streamy kopiujące +
  eventy — kopia H2D batcha t+1 nakłada się na compute batcha t (double buffering).
- `versions/v6/main.cu`: `--gpu-models K` — K modeli na GPU, reszta na CPU, oba zasoby
  w `#pragma omp parallel sections` (sekcja GPU + sekcja OpenMP) → liczą jednocześnie.
  `--lira 1`: po treningu scoring LiRA (AUC, TPR@0.1%FPR) na 2000 próbkach puli.
- LiRA online: score = logit prawdziwej klasy; osobno rozkłady IN/OUT (członkostwo z
  `member_indices`), AUC przez rangi (Mann-Whitney).

## Poprawność
- 7/7 testów (ctest). Wyniki treningu v6 = v4 = v0 (modele 0–7, 3 epoki: loss 3.4394…3.4984,
  identyczne jak v4). CPU i GPU części zgodne między sobą (ten sam RNG per model).
- LiRA: 8 modeli × 10 epok → AUC=0.5529, TPR@0.1%FPR=0.0011 (słaby atak — mało modeli;
  LiRA potrzebuje setek shadow; infrastruktura pod M4 gotowa).

## Wyniki (GTX 1070 + Ryzen 7 2700, 2026-11-30)
- v6 all-GPU (8 modeli × 3 epoki): 3.28 s (streamy nie dają tu jeszcze zysku — batch 128×600
  to ~300 KB, memcpy ~20 µs vs compute ~ms; overlap przyda się przy większych batchach).
- v6 hybrid 4 GPU + 4 CPU: 9.20 s (CPU część dominuje; krzywa podziału CPU/GPU → M4, T5.2).

## Stan M3
v0 (CPU seq) → v1 (OpenMP) → v2 (naiwny GPU) → v3 (tiled GEMM + float4, GFLOP/s w
`results/gemm_bench_v3.csv`) → v4 (batched multi-model + arena + fused epilog)
→ v5 (DP-SGD ghost norm + RDP) → v6 (CPU+GPU, streamy, LiRA). Każda wersja ma test vs CPU
i NOTES z pomiarami. `PROJEKT.md` checkboxy zaktualizowane.
