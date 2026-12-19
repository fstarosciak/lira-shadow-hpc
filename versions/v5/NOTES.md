# v5 — DP-SGD na GPU (ghost norm + clipping + fresh noise + RDP)

## Aktualny algorytm (poprawiony 2026-12-19)

- Forward i softmax wyznaczają deltę ostatniej warstwy. Następnie backward wyznacza **wszystkie**
  delty bez liczenia gradientów; dopiero potem `per_sample_norm2_kernel` liczy normę ghost ze
  wszystkich warstw. Wcześniejsza wersja czytała w tym momencie stare/niezainicjowane delty.
- `delta` zawiera `1/B`, więc norma z kernela jest `B` razy mniejsza niż norma prawdziwego
  gradientu per próbka. `clip_factor_kernel` dostaje próg `C/B`, co odpowiada
  `c_i = min(1, C/(B*sqrt(norm2_i)))`.
- Wszystkie delty są skalowane przez ten sam `c_i`, a gradienty powstają dopiero z przeskalowanych
  delt. Nie materializujemy per-sample gradientów.
- `gpu_add_noise(..., step)` dodaje szum `N(0,(sigma*C/B)^2)` do średniego gradientu. Seed zależy
  od numeru kroku, więc kolejne batche nie dostają identycznego szumu; ten sam seed i krok są
  nadal deterministyczne.
- CPU `train_model()` obsługuje teraz `cfg.dp`; wcześniej flaga była ignorowana.
- RDP używa konwersji `epsilon = min_alpha (steps*log A_alpha + log(1/delta))/(alpha-1)`.
  Trening wykonuje shufflowane mini-batche, dlatego wynik jest oznaczony `poisson-approx`.

## Poprawność

- `test_ghost_norm`: norma kernela vs jawny iloczyn zewnętrzny na CPU, tolerancja `1e-4`.
- `test_dp_clipping_matches_cpu`: wagi i loss GPU vs niezależna referencja CPU przy `noise=0`.
- `test_dp_noise_steps`: ten sam krok jest powtarzalny, kolejny krok daje inny szum.
- `test_rdp`: analityczny przypadek `q=1`, stały wynik dla `q=0.01` i monotoniczność.
- Pełny `ctest`: **8/8**; `compute-sanitizer memcheck`: **0 errors**; `racecheck`: **0 hazards**.

## Pełna seria M4 (2026-12-19)

Konfiguracja: 16 modeli, 10 epok, pool 4000, test 1000, batch 128, probe 1000, streams=1;
10 niezależnych seedów dla każdego σ. Wartości poniżej to mediana ± SD; epsilon używa
`poisson-approx`.

| σ | ε | LiRA AUC | średnia test accuracy |
|---|---:|---:|---:|
| 2.0 | 2.38 | 0.50315 ± 0.00688 | 0.019844 ± 0.00230 |
| 1.0 | 7.07 | 0.50460 ± 0.00737 | 0.019938 ± 0.00234 |
| 0.5 | 43.27 | 0.50480 ± 0.00750 | 0.020001 ± 0.00210 |
| 0.25 | 1691.88 | 0.50475 ± 0.00745 | 0.019969 ± 0.00210 |

TPR@0.1%FPR jest bliski zera we wszystkich wariantach. Nie obserwujemy monotonicznego trade-off
privacy/utility; niska utility modeli ogranicza wnioski. Pełne dane: `results/m4_lira_dp_raw.csv`
i `results/m4_lira_dp_summary.csv`.

## Historyczny smoke test (2026-12-19)

Konfiguracja: 4 modele, 3 epoki, pool 2000, test 200, batch 128, `dp=1`, `noise=1`, `clip=1`,
`eval=1`, seed 42. Wynik: `q=0.1280`, `steps=24`, `epsilon=6.39` (Poisson-approx), loss
4.8670–4.8945, train accuracy 0.0070–0.0140, test accuracy 0.0000–0.0200. To walidacja, nie pełna
seria privacy/utility.

## Historyczny zapis przed poprawkami — nie używać jako aktualnych wyników

Wcześniejsze tabele zawierały m.in. `epsilon=7.83` dla `sigma=1` i `epsilon=32.23` dla `sigma=0.5`,
loss około 7.9/3.29 oraz accuracy 0.06/0.27. Pochodziły one z błędnej kolejności normy, progu
clippingu, powtarzanego szumu i błędnej konwersji RDP. Zostają wyłącznie jako historia iteracji;
zostały zastąpione w bieżących artefaktach pełną serią M4; kopia historyczna jest w `backups/`.
