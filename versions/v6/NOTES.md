# v6 — CPU+GPU, pinned + streamy + double buffering, leave-one-out LiRA

## Aktualny stan (poprawiony 2026-12-19)

- `train_shadow_batched_gpu_ids(..., use_streams, out_params, metrics)` obsługuje wskazane modele GPU.
  `--streams 0/1` wybiera ścieżkę synchroniczną albo pipeline. Opcjonalne `GpuRunMetrics` i wydruk
  `GPU_METRICS` raportują VRAM oraz bajty H2D/D2H/D2D bez zmiany synchronizacji kerneli.
- Pipeline używa dwóch bufora pinned **i dwóch osobnych stagingów na GPU**. Prefetch next może
  nakładać się na compute bieżącego; default stream porządkuje podmianę `g.act`, więc H2D nie
  nadpisuje wejścia czytanego przez kernel. Arena uwzględnia staging i wyrównanie każdej alokacji.
- `test_streams_match_sync` porównuje wagi i loss obu ścieżek dla zwykłego SGD i DP, dwóch modeli,
  kilku epok oraz ostatniego niepełnego batcha.
- `--gpu-models K` dzieli modele między GPU i CPU (`omp parallel sections`). CPU ma teraz działającą
  ścieżkę DP, więc hybryda nie miesza już DP na GPU ze zwykłym SGD na CPU.
- `--lira 1 --probe N` wykonuje leave-one-out LiRA: dla targetu (model, próbka) rozkłady IN/OUT
  logitu budowane są z pozostałych modeli, a score jest log-ilorazem wiarygodności Gaussa.
  Wymagane są wszystkie modele na GPU, ponieważ scoring potrzebuje ich wag; niekompletna hybryda
  jest jawnie odrzucana. AUC uwzględnia remisy. Test porównuje także niezależnie wyliczone bajty
H2D/D2H/D2D dla obu ścieżek.

## Pełne wyniki M4 (2026-12-19)

- Streams, 8 modeli × 10 epok, pool 8000, 10 seedów: sync `0.4458685 ± 0.0149712 s`, pipeline
  `0.3797295 ± 0.0057364 s` — czas krótszy o **14.834%**. H2D jest identyczne (`775025836 B`),
  a pipeline wykonuje dodatkowo `769280000 B` D2D staging. To nie jest pomiar procentowego overlapu.
- Split, 8 modeli × 5 epok, pool 4000: najlepszy testowany wariant to 8 GPU + 0 CPU
  (`0.1750425 ± 0.0062334 s`); CPU-only `5.745469 ± 0.129719 s`.
- LiRA/DP: mediany AUC `0.5031–0.5048` przy ε `2.38–1691.88`; brak monotonicznego trade-off
  w tej konfiguracji. Szczegóły w `versions/v5/NOTES.md` i `results/m4_lira_dp_summary.csv`.

## Walidacja

- Pełny `ctest`: **8/8**; `compute-sanitizer memcheck`: **0 errors**; `racecheck`: **0 hazards**.
### Historyczne smoke testy

- Smoke LiRA (8 modeli, 3 epoki, pool 2000, test 200, batch 128, DP `noise=1`, `clip=1`,
  `probe=200`, `eval=0`, `streams=1`, seed 42): **AUC=0.5172**, **TPR@0.1%FPR=0.0039**,
  767 par IN i 809 par OUT. To mały test, nie pełne badanie zależności od epsilon.
- Dwie serie po pięć powtórzeń pipeline (4 modele, 5 epok, pool 2000, test 100, batch 128,
  `eval=0`, seed 42): mediany `0.1032/0.1064 s` dla `--streams 0` i `0.1105/0.1098 s` dla
  `--streams 1`. W obu seriach streamy były wolniejsze, ale rozrzut jest istotny; nie deklarujemy
  speedupu ani jednej precyzyjnej procentowej straty. Nsight zapisał QDSTRM, ale brak importera na
  serwerze uniemożliwił analizę timeline.

## Historyczny zapis przed poprawkami — nie używać jako aktualnych wyników

Wcześniejsze AUC=0.5529 i czasy 3.28/9.20 s pochodziły z uproszczonego globalnego scoringu oraz
pipeline, który nie wykonywał rzeczywistego prefetchu next. Zostają jako historia iteracji;
bieżące tabele/wykresy pochodzą z pełnych serii M4, a stare pomiary są zachowane w `backups/`.

## Stan iteracji

v0 (CPU seq) → v1 (OpenMP) → v2 (naiwny GPU) → v3 (tiled GEMM + float4) → v4 (batched + arena +
fused epilog) → v5 (poprawiony DP-SGD + RDP) → v6 (CPU+GPU, poprawiony pipeline i leave-one-out
LiRA). Szczegóły i ograniczenia badań są w `M4_Badania.md`.
