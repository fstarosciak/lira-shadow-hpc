# v0 — sekwencyjny baseline CPU

## Co robi
Trenuje N modeli shadow (MLP 600→256→100, ReLU, softmax+CE, mini-batch SGD) jeden po drugim,
na jednym wątku. Każdy model uczy się na losowej połowie puli LiRA (domyślnie 10 000 z 20 000 próbek).
Kod treningu jest w `common/mlp_cpu.cpp` i jest **referencją** dla wszystkich kerneli GPU.

## Decyzje (dlaczego)
- **W_l ma kształt [in × out], row-major** → forward to `Z = A·W` bez transpozycji. Backward wymaga
  `Aᵀ·dZ` (gradient wag) i `dZ·Wᵀ` (gradient wejścia) — te same 3 warianty GEMM będą potrzebne na GPU.
- **Kolejność pętli w GEMM** dobrana tak, żeby najgłębsza pętla szła po ciągłej pamięci → dostęp
  sekwencyjny (cache) i automatyczna wektoryzacja przez kompilator.
- **Wszystkie parametry w jednym wektorze** (`Mlp::params`) → SGD to jedna pętla, kopia na GPU to jeden memcpy.
- **`Workspace` alokowany raz** przed treningiem — w pętli nie ma alokacji (ta sama zasada co
  „żadnego cudaMalloc w pętli”).
- **Pochodna ReLU z `act > 0`** zamiast trzymania `z` — oszczędza jeden bufor na warstwę.
- **Softmax z odjęciem maksimum** → brak przepełnienia `exp`.
- **RNG per (cel, model)** (`common/rng.hpp`) → model `m` ma te same wagi i dane w każdej wersji,
  więc v1/v2/... można porównywać z v0 wynik w wynik.

## Poprawność
- `test_mlp_cpu`: każdy GEMM vs definicja, **gradient check** (backward vs różnica centralna dla
  każdego parametru), overfit małego losowego zbioru (acc → 1.0).
- Test mutacyjny: wyłączenie maski ReLU w backward → gradient check zgłasza 32 błędy.

## Wyniki
Serwer (Ryzen 7 2700, g++-13 -O3), `./build/v0 --models 2 --epochs 30 --verbose 1`:

| model | loss | train acc | test acc |
|---|---|---|---|
| 0 | 0.322 | 0.964 | 0.697 |
| 1 | 0.307 | 0.892 | 0.634 |

Loss 4.45 → 0.32 w 30 epokach. Wyraźna luka train/test (~0.27) = przeuczenie,
czyli sygnał, który wykorzysta LiRA.

Czas: **18.4 s / model**. Jeden model to ~230 GFLOP (forward + backward ≈ 0.77 MFLOP na próbkę ×
10 000 próbek × 30 epok), więc v0 osiąga **~12.5 GFLOP/s** na jednym rdzeniu.

**TODO:** profil `perf record ./build/v0 --models 1` (wymaga `perf` na serwerze).
Oczekiwanie: >90% czasu w `gemm_*` → to jest to, co optymalizujemy dalej.
