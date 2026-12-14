# v5 — DP-SGD na GPU (ghost norm + fused clip/noise/update + accountant RDP)

## Co jest
- `per_sample_norm2_kernel`: ||g_i||² per próbka BEZ materializacji per-sample gradientów
  („ghost norm”: dla warstwy gęstej ||a_i ⊗ δ_i||² = ||a_i||²·||δ_i||²). Jeden blok na (model, próbka).
- `clip_factor_kernel` (c_i = min(1, C/||g_i||)) + `scale_delta_kernel` (δ_i *= c_i przed backward).
- `add_noise_kernel`: szum N(0, (σC/B)²) na gradzie (grad to średnia po batchu → dzielimy przez B),
  cuRAND Philox, stan per wątek. Potem zwykły `sgd_batched_kernel` — clip+noise+update effectively fused.
- `common/rdp.cpp`: moments accountant (Abadi et al. 2016) dla Poisson-subsampled Gaussian,
  ε = min_α [steps·log A_α + log(1/δ)/(α−1)], rzędy 2..64, logsumexp.
- `versions/v5/main.cu --dp 1 --noise σ --clip C`: wypisuje ε z accountanta.

## Decyzja projektowa (T3.1)
Wariant naiwny (materializacja per-sample gradientów: B×params×4 B ≈ 90 MB na model przy B=128)
 został zastąpiony od razu ghost norm — to właśnie oszczędność VRAM jest treścią zadania;
 naive do porównania można policzyć analitycznie: 128 × 179 556 × 4 B ≈ 92 MB/model.

## Poprawność
- `test_ghost_norm`: ||g_i||² z kernela vs jawny iloczyn zewnętrzny Σ(a_p·δ_q)² na CPU — tol 1e-4.
- `test_dp_training_runs`: DP daje skończony loss ≠ non-DP.
- `test_rdp`: sanity + monotoniczność ε (kroki↑, σ↑, q↑, δ↓). Przypadek q=1.0 (0·log 0 = NaN) poprawiony.
- 7/7 testów OK.

## Wyniki (GTX 1070, 2026-11-30, 8 modeli × 30 epok)
| wariant | σ | ε (δ=1e-5) | loss | test_acc |
|---|---|---|---|---|
| v4 (bez DP) | — | — | 0.32 | 0.70 |
| v5 DP | 1.0 | 7.83 | ~7.9 | ~0.06 |
| v5 DP | 0.5 | 32.23 | 3.29 | 0.27 |

Random = 0.01. Tradeoff privacy/utility jak w LiRA (Carlini et al. 2022). Czas 5.7–6.7 s vs 7.0 s v4.

## Uwaga
Szum liczony jako σC/B, bo delta zawiera 1/B (średnia po batchu) — bez tego szum byłby B× za duży
(loss ~20000, dywergencja; złapane przy pierwszym runie).
