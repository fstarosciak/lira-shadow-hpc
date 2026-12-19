# v1 — OpenMP: modele równolegle na rdzeniach CPU

> **Aktualne M4 (2026-12-19):** 10 powtórzeń, pool 2000, 2 epoki. Strong: 6.0257× / 75.32%
> efektywności przy 8 wątkach i 7.1591× / 44.74% przy 16. Weak: czas rośnie o 20.09% od 1 do 8
> wątków i o 74.80% od 8 do 16. Dane: `results/m4_scaling_*_raw.csv` i `*_summary.csv`.
> Tabela i hipotezy poniżej są historycznym pomiarem iteracji, nie bieżącą serią M4.

## Co robi
To samo co v0, ale pętla po modelach ma `#pragma omp parallel for schedule(dynamic)`.
Każdy wątek trenuje cały model; stan modelu (wagi, bufory) jest lokalny w `train_shadow_cpu`.

## Decyzje (dlaczego)
- **Równoległość po modelach, nie w GEMM** — modele są niezależne, więc nie ma żadnej synchronizacji;
  macierze są małe (128×600×256), więc dzielenie jednego GEMM na wątki miałoby duży narzut.
- **`schedule(dynamic)`** — gdy liczba modeli nie dzieli się przez liczbę wątków, wolny wątek bierze
  kolejny model. Narzut jest pomijalny, bo jedno zadanie = sekundy pracy.
- **Brak wyścigów:** `Dataset` i `Split` są tylko czytane, każdy wątek pisze do własnego `results[m]`.
- **Walidacja parametrów przed regionem równoległym** — wyjątek rzucony w `omp parallel` kończy program.
- **Wyniki identyczne jak v0** (RNG per model) → poprawność sprawdzamy porównaniem linii `model ...`.

## Poprawność
`./build/v1 --models 2 --epochs 30` daje linie `model ...` identyczne co do cyfry z v0.

## Historyczny pomiar: strong scaling
Serwer: Ryzen 7 2700 (8 rdzeni / 16 wątków SMT). Ta sama praca dla każdej liczby wątków:
48 modeli × 2 epoki, 3 powtórzenia, mediana. Komenda: `./remote.sh bench/scaling_cpu.sh`
→ `results/scaling_v1.csv`. S(p) = T(1)/T(p), E(p) = S(p)/p.

| wątki | mediana [s] | speedup | efektywność |
|---|---|---|---|
| 1 | 83.13 | 1.00 | 1.00 |
| 2 | 44.39 | 1.87 | 0.94 |
| 4 | 24.65 | 3.37 | 0.84 |
| 6 | 17.90 | 4.64 | 0.77 |
| 8 | 15.19 | 5.47 | 0.68 |
| 9–15 | ~15.1 | ~5.5 | 0.61 → 0.37 |
| 16 | 13.51 | 6.15 | 0.38 |

Rozrzut między powtórzeniami ≤ 5% (max−min względem min; z CSV: 5.0% przy 3 wątkach, 4.8% przy 8).

## Analiza
- **1–8 wątków: skalowanie podliniowe (E = 0.68 przy 8)**, choć modele są w pełni niezależne
  (brak części sekwencyjnej w sensie Amdahla). Hipotezy, do potwierdzenia profilem:
  1. spadek zegara: Ryzen 2700 przy obciążeniu jednego rdzenia ma boost do ~4.1 GHz, przy
     obciążeniu wszystkich ~3.2–3.4 GHz (≈ 20% mniej),
  2. współdzielone zasoby: każdy model to ~1.5 MB wag+gradientów+aktywacji, czyli więcej niż L2
     (512 KB/rdzeń), więc rdzenie konkurują o L3 (8 MB na CCX = 4 rdzenie) i o przepustowość RAM.
  To samo widać przy 2 modelach: sekwencyjnie 18.4 s/model, równolegle 23 s na model.
- **9–15 wątków: brak zysku.** Wątki SMT na jednym rdzeniu dzielą jednostki FPU/SIMD, a GEMM
  i tak je nasyca. Przy 9–15 wątkach część rdzeni ma 2 wątki, część 1; czas wyznaczają
  wolniejsze wątki na współdzielonych rdzeniach.
- **16 wątków: +12% względem 8** — wszystkie rdzenie obciążone równo, SMT trochę ukrywa
  opóźnienia pamięci.
- **Wniosek:** dla CPU sensowne jest 8 wątków (1 na rdzeń fizyczny) albo 16. W v5 (podział CPU/GPU)
  liczymy przepustowość CPU przy tej konfiguracji.

**TODO:** `perf stat -e cycles,instructions,cache-misses` przy 1 i 8 wątkach (zegar + IPC + L3)
— potwierdzi albo obali hipotezy 1–2.
