# M4 — kompletne serie pomiarowe (2026-12-19)

## Status

Na serwerze zakończono **10 serii z 10 niezależnymi powtórzeniami na konfigurację** w godzinach
11:51:24–12:05:11 UTC. Surowe dane zawierają **1210 wierszy danych** (1220 linii z 10 nagłówkami).
Lokalna analiza sprawdziła kompletność,
unikalność repów i seedów oraz zgodność liczników sync/stream; wynik jest w `results/m4_validation.csv`.
Nowe CSV, PNG i tabele LaTeX powstały wyłącznie po przejściu tych kontroli. Raport `docs/raport.pdf`
ma 10 stron A4 i kompiluje się bez ostrzeżeń. Końcowy clean build od zera na serwerze zakończył się
bez ostrzeżeń: **8/8 ctest**, **0 errors memcheck**, **0 hazards racecheck**; błędne argumenty
`pcie_bench` są odrzucane z kodem 1.

Przed nadpisaniem historycznych wyników wykonano sprawdzone kopie:

- lokalnie: `backups/m4_historical_20261219T114412Z/` i `.tar.gz` (15 plików, SHA-256),
- na serwerze: `/home/giovanidziadzia/obliczenia_superkomputerowe_backups/m4_historical_remote_20261219T114412Z`
  (9 plików) oraz kopia lokalnego archiwum ze zgodnym SHA-256.

## Metodologia

Wszystkie pomiary czasu treningu używają `--eval 0`. Utility w serii DP/LiRA pochodzi z osobnych
przebiegów z `--eval 1`, więc accuracy nie zanieczyszcza timerów. Tabela raportuje medianę i
odchylenie standardowe próby (`n-1`). Kolejne powtórzenia treningu mają kolejne seedy.

| Seria | Konfiguracja | Surowe wiersze |
|---|---|---:|
| CPU strong | 48 modeli, 2 epoki, pool 2000, 1–16 wątków | 160 |
| CPU weak | 2 modele/wątek, 2 epoki, pool 2000, 1–16 wątków | 160 |
| Batched GPU | 1–128 modeli, 5 epok, pool 4000, batch 128 | 80 |
| CPU+GPU split | 8 modeli, 5 epok, pool 4000, GPU 0/2/4/6/8 | 50 |
| Model/dataset scaling | width 64–512, depth 1–4, pool 2000–16000, v4 | 120 |
| VRAM | modele 1–16, batch 32/128/512, streams 0/1 | 300 |
| Streams | 8 modeli, 10 epok, pool 8000, batch 128, sync/pipeline | 20 |
| GEMM | 6 kształtów × 3 implementacje × 10 niezależnych procesów | 180 |
| PCIe | 0.25/1/4/16/64 MiB, H2D/D2H, pinned, events CUDA | 100 |
| DP+LiRA | 16 modeli, 10 epok, pool 4000, probe 1000, σ 2/1/0.5/0.25 | 40 |

Skrypty zapisują raw CSV przez plik tymczasowy i `mv` dopiero po sukcesie. `bench/run_m4.sh` wykonuje
serie sekwencyjnie, bez współdzielenia GPU między benchmarkami. `bench/analyze_m4.py` odmawia publikacji
przy brakującym pliku, mniejszej liczbie repów, duplikacie rep/seed lub niezgodnych licznikach transferów.

## Najważniejsze wyniki

Pełne wartości, SD, minima i maxima są w `results/m4_*_summary.csv` i `docs/m4_results.tex`.

- **Pipeline:** sync `0.4458685 ± 0.0149712 s`, pipeline `0.3797295 ± 0.0057364 s`; czas krótszy o
  **14.834%**, iloraz `1.1742×`. H2D jest identyczne w obu wariantach (`775025836 B`), pipeline wykonuje
  dodatkowo `769280000 B` D2D staging. To nie jest procentowy pomiar overlapu w Nsight.
- **Podział CPU+GPU:** najlepszy testowany wariant to 8 GPU + 0 CPU: `0.1750425 ± 0.0062334 s`;
  CPU-only `5.745469 ± 0.129719 s`, iloraz `32.823×`. Wniosek dotyczy tylko tego obciążenia.
- **CPU strong:** speedup `6.0257×` i efektywność `75.32%` przy 8 wątkach; `7.1591×` i `44.74%` przy 16.
  **CPU weak:** czas rośnie o `20.09%` od 1 do 8 wątków i o `74.80%` od 8 do 16, zgodnie z przejściem na SMT.
- **PCIe:** maksymalna mediana H2D `13.122168 GB/s` przy 64 MiB (`83.32%` teoretycznego maksimum
  gen3 x16), D2H `13.484254 GB/s` przy 16 MiB (`85.61%`). Bieżąca generacja linku zależy od stanu
  zasilania i obciążenia; 15.75 GB/s jest tylko teoretycznym maksimum.
- **GEMM:** najlepszy `tiledvec` to `40.336136 ± 0.037096 GFLOP/s` dla `tn 600×256×128`, czyli
  **0.621% teoretycznego FP32 peak**. Orientacyjny cel 50–60% **nie został osiągnięty** dla tych
  małych kształtów; nie deklarujemy zamknięcia optymalizacji GEMM.
- **LiRA/DP:** mediany AUC `0.5031–0.5048` przy epsilon `2.38–1691.88`, a średnia test accuracy około
  `0.0198–0.0200`. Nie widać monotonicznego trade-off privacy/utility. Modele mają niską utility,
  więc wynik nie dowodzi odporności na LiRA w innych konfiguracjach.
- **VRAM, batch 128, 16 modeli:** sync arena used/capacity `32.193/32.195 MiB`, obserwowany delta
  `cudaMemGetInfo` `34 MiB`; pipeline `41.583/41.586 MiB`, delta `42 MiB`. Delta zawiera zaokrąglenie
  alokacji przez runtime i nie jest dokładnym VRAM samego procesu.
- **Skalowanie modelu/datasetu:** mediana rośnie z `0.028319 s` (width 64) do `0.077175 s` (width 512),
  z `0.0344105 s` (depth 1) do `0.049645 s` (depth 4), oraz z `0.0338125 s` (pool 2000) do
  `0.1324 s` (pool 16000). Wykresy log-log są w `results/m4_model_scaling.png`.

## Artefakty

- surowe dane: `results/m4_*_raw.csv`,
- statystyki: `results/m4_*_summary.csv` i zbiorczy `results/m4_summary.csv`,
- kontrola kompletności: `results/m4_validation.csv`,
- rejestr końcowych kontroli: `results/final_checks_2026-12-19.csv`,
- wykresy: `results/m4_model_scaling.png`, `m4_vram.png`, `m4_pcie.png`, `m4_streams.png`,
  `m4_roofline.png` oraz zregenerowane starsze nazwy PNG,
- tabele i wnioski: `docs/m4_results.tex`, raport: `docs/raport.pdf`.

## Ograniczenia i decyzje przed oddaniem

1. Accountant Poissona jest przybliżeniem dla shufflowanych mini-batchy bez wymiany; akceptację
   metodologii trzeba potwierdzić z prowadzącym.
2. Cel wydajności GEMM nie został osiągnięty. M4 dokumentuje pomiar i roofline, nie udowadnia
   optymalności kerneli.
3. Mikrobenchmark PCIe mierzy transfer osobno od treningu; liczniki bajtów pochodzą z treningu.
   Nie podajemy procentowego udziału PCIe/overlapu z timeline, ponieważ importer Nsight jest niedostępny.
4. Wyniki dotyczą jednej GTX 1070 i wymienionych konfiguracji. Brak monotonicznego wyniku LiRA nie jest
   dowodem braku ataku ani odporności modelu.
5. **Przed wysłaniem trzeba uzupełnić autora w `docs/raport.tex` i ponownie skompilować PDF oraz
   dodać wymagane przez prowadzącego/uczelnię oświadczenie o użyciu AI.**

## Reprodukcja i walidacja

```bash
# serwer
export PATH="$HOME/.local/bin:$PATH"
cmake -S . -B build
cmake --build build -j2
ctest --test-dir build --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 99 ./build/test_kernels
compute-sanitizer --tool racecheck --error-exitcode 99 ./build/test_kernels
REPS=10 bash bench/run_m4.sh

# lokalnie
python3 bench/analyze_m4.py results docs
(cd docs && tectonic raport.tex)
```
