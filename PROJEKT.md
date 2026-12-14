# Projekt HPC: trening setek modeli „shadow" na GPU — własne kernele CUDA i zarządzanie pamięcią

> Dokument roboczy dla mnie i dla agentów AI. Szczegółowe tło (temat badawczy, literatura, milestone'y
> przedmiotu) jest w `chce-zrobic-projekt-na-shimmying-wombat.md`. Ten plik to **plan implementacji**.

## 1. Cel w jednym akapicie

Trenujemy setki małych sieci MLP (shadow models do ataku LiRA na Purchase-100, z DP-SGD) na jednym PC
z **GTX 1070 (Pascal, sm_61, 8 GB VRAM)** + wielordzeniowy CPU. Temat ML jest tylko **źródłem obciążenia**.
Właściwy projekt to **HPC**: własne kernele CUDA (GEMM, fused elementwise, per-sample normy DP-SGD)
oraz **świadome zarządzanie pamięcią GPU** — alokacja, układ danych, budżet VRAM, transfery, overlap.
Każda optymalizacja musi być zmierzona (Nsight Compute / Nsight Systems) i uzasadniona.

## 2. Zasady (obowiązują też agentów)

- **C++17 + CUDA**, FP32. Biblioteki dozwolone: CUDA runtime, cuRAND, OpenMP, Thrust tylko w testach.
  **Zakazane:** cuBLAS, cuDNN, CUTLASS, PyTorch — zastąpiłyby optymalizowany rdzeń.
- **Muszę rozumieć i obronić każdą linijkę** (wymóg WIT). Agent: małe zmiany, komentarz *dlaczego*
  przy każdej nieoczywistej decyzji (np. rozmiar kafla, padding, wybór launch config).
- Każda wersja w osobnym katalogu `versions/vN/` + `NOTES.md`: profil → wąskie gardło → decyzja → wynik.
  Starych wersji nie nadpisujemy.
- Poprawność przed szybkością: każdy kernel ma test porównawczy z referencją CPU (tolerancja względna ~1e-4).
- Żadnych `cudaMalloc`/`cudaFree` w pętli treningowej. Każde wywołanie CUDA przez makro `CUDA_CHECK`.

## 3. Struktura repo (docelowa)

```
common/            # wspólne: CUDA_CHECK, timer (cudaEvent), loader danych, allocator, RNG
  memory/          # arena / pool allocator, pinned buffers, raport zużycia VRAM
kernels/           # kernele: gemm_*.cu, elementwise_*.cu, dp_*.cu, reduce_*.cu
versions/v0 .. vN/ # kolejne wersje programu (main + NOTES.md)
tests/             # testy kerneli vs CPU (exit code != 0 przy błędzie)
bench/bench.sh     # uruchamia warianty, zapisuje CSV do results/
bench/plots.py     # wykresy do M4
data/              # Purchase-100 (nie commitujemy surowych danych)
```

Build: `CMakeLists.txt` z `CMAKE_CUDA_ARCHITECTURES=61`, flagi `-O3 -lineinfo` (lineinfo dla Nsight).

## 4. Rdzeń techniczny — na czym skupiamy wysiłek

### 4.1 Zarządzanie pamięcią GPU (priorytet nr 1)

| Temat | Co zrobić | Co zmierzyć |
|---|---|---|
| **Budżet VRAM** | Moduł liczący zapotrzebowanie: dane + wagi × liczba modeli + aktywacje + gradienty + bufory DP. Program sam dobiera, ile modeli trenuje równolegle, żeby zmieścić się w ~7.5 GB. | Wykres: VRAM vs (liczba modeli, szerokość, batch). Porównanie przewidywane vs `cudaMemGetInfo`. |
| **Arena / pool allocator** | Jedna duża alokacja na starcie, pod-alokacje z wyrównaniem do 256 B, reset na epokę. Wariant B: stream-ordered `cudaMallocAsync` + `cudaMemPool`. | Czas alokacji, fragmentacja, porównanie naiwny `cudaMalloc` vs arena vs pool. |
| **Układ danych wielu modeli** | Wagi wszystkich modeli w jednym ciągłym buforze `[model][warstwa]`, stride wyrównany → jeden kernel „batched GEMM" obsługuje N modeli naraz (`blockIdx.z` = model). | Throughput przy 1 vs N modelach na launch; liczba launchy/s. |
| **Kompresja danych wejściowych** | Purchase-100 ma 600 cech binarnych → bit-packing (600 bitów = 75 B zamiast 2400 B float). Kernel pierwszej warstwy rozpakowuje w locie. | Zużycie VRAM i przepustowość pamięci przed/po (~32× mniej danych). |
| **Pamięć hosta i transfery** | Pinned memory (`cudaMallocHost`), `cudaMemcpyAsync`, double buffering na streamach. | Nsight Systems: timeline, udział PCIe w czasie, overlap %. |
| **Unified Memory (eksperyment)** | Wariant z `cudaMallocManaged` + `cudaMemPrefetchAsync` vs jawne kopie. Pascal ma page faulting — dobry materiał do porównania. | Page faults, czas, przepustowość. |
| **DP-SGD bez materializacji per-sample gradientów** | Naiwnie: batch × parametry (np. 256 × 180k × 4 B ≈ 180 MB **na model**). Trik „ghost norm": dla warstwy gęstej `‖g_i‖² = ‖a_i‖² · ‖δ_i‖²` → liczymy normy bez trzymania gradientów. | VRAM i czas: naiwny vs ghost; ile modeli mieści się naraz. |

### 4.2 Własne kernele CUDA

1. **GEMM** — kolejne kroki, każdy osobno zmierzony (GFLOP/s, % peak, roofline):
   naiwny → coalescing → kafelkowanie w shared memory → register blocking (każdy wątek liczy mikro-kafel
   np. 4×4/8×8) → wektoryzowane ładowania `float4` → unikanie bank conflicts (padding) → strojenie
   rozmiaru kafla / occupancy. Warianty transpozycji potrzebne do backward (`A·Bᵀ`, `Aᵀ·B`).
   Wersja **batched** (wiele modeli w jednym launchu).
2. **Fused kernels** — GEMM + bias + ReLU w epilogu; softmax + cross-entropy + gradient w jednym kernelu.
   Cel: mniej zapisów/odczytów z global memory.
3. **Redukcje** — per-sample normy (warp shuffle `__shfl_down_sync`), suma gradientów po batchu.
4. **DP-SGD** — clipping + szum (cuRAND, stan generatora per wątek trzymany w rejestrach/global) + update SGD w jednym kernelu.
5. **LiRA scoring** — inferencja wszystkich shadow modeli na wszystkich próbkach (duży batched forward).

Punkt odniesienia: peak GTX 1070 ≈ 6.5 TFLOP/s FP32, ≈ 256 GB/s pamięć. Każdy kernel umieszczamy na roofline.

### 4.3 CPU + GPU (wymóg przedmiotu, mniejszy priorytet)

OpenMP na CPU trenuje część modeli równolegle z GPU; podział proporcjonalny do zmierzonej przepustowości.
Wątek-host steruje GPU, pozostałe wątki liczą na CPU.

## 5. Plan implementacji (kolejność zadań)

Każde zadanie = osobny, mały krok, który agent może wziąć samodzielnie. **Gotowe gdy** = kryterium akceptacji.

### Faza 0 — Infrastruktura
- [x] **T0.1** Hello world na PC: `nvcc` kompiluje, kernel startuje, OpenMP widzi rdzenie, SSH z Maca działa.
  *Gotowe gdy:* `./hello` wypisuje nazwę GPU, sm_61, liczbę wątków OpenMP.
  → GTX 1070, sm_61, 15 SM, kernel OK, 16 wątków OpenMP. Serwer: Debian 13, CUDA 12.4 —
  wymaga g++-13 jako kompilatora hosta (gcc 14 nieobsługiwany). Workflow: `remote.sh`.
- [x] **T0.2** CMake + `common/`: `CUDA_CHECK`, timer na `cudaEvent`, `DeviceBuffer<T>` (RAII).
  → `tests/test_cuda_common.cu` przechodzi na GTX 1070.
- [x] **T0.3** Loader Purchase-100 → binarny cache, podział member/non-member pod LiRA.
  *Gotowe gdy:* wczytuje dane w < 1 s, test sprawdza kształty i liczbę klas.
  → CSV ~2 s (raz), potem cache < 0.1 s; 197 324 × 600, 100 klas; `tests/test_dataset.cpp`.

### Faza 1 — Baseline
- [x] **T1.1** `v0`: sekwencyjny trening MLP na CPU (forward, backward, SGD). *Gotowe gdy:* accuracy na train rośnie do overfitu, loss maleje.
  → loss 4.45 → 0.32 w 30 epokach, train 0.96 / test 0.70; 18.4 s/model; gradient check w `tests/test_mlp_cpu.cpp`.
- [x] **T1.2** `v1`: OpenMP — N modeli równolegle na rdzeniach. Pomiar speedupu 1..N rdzeni.
  → wyniki identyczne z v0; speedup 5.47 przy 8 rdzeniach (E = 0.68), 6.15 przy 16 wątkach SMT.
  Szczegóły i analiza: `versions/v1/NOTES.md`.

### Faza 2 — GPU i pamięć (rdzeń projektu)
- [x] **T2.1** `v2`: naiwny GPU (naiwny GEMM, `cudaMalloc` przez `DeviceBuffer`). Profil: `results/v2_naive.qdstrm` (nsys; ncu niedostępny — ERR_NVGPUCTRPERM), per-kernel czasy w benchu v3.
  → wyniki = v0 w tolerancji fp32 (test `test_kernels` 4/4), 0.58–0.77 s/model/epoka vs 0.72 CPU; wąskie gardło = naiwny GEMM + sync memcpy. `versions/v2/NOTES.md`.
- [x] **T2.2** Arena allocator (`common/memory/arena.cuh`, 1×cudaMalloc, bump 256 B, reset) + budżet VRAM (`common/memory/vram_budget.hpp` + raport `cudaMemGetInfo`).
  → testy `test_memory` + `test_cuda_memory` (6/6 OK); arena użyta w ścieżce treningu od v4.
- [x] **T2.3** `v3`: GEMM tiled (64×64×16) → register blocking 4×4 → `float4` → padding. Tabela GFLOP/s: `results/gemm_bench_v3.csv`.
  → nt 1.47→22.6 GFLOP/s (17×), tn 6.6→32.2; pełny trening 0.82 s/model vs 18.4 v0; testy 4/4. `versions/v3/NOTES.md`.
- [x] **T2.4** Batched GEMM (`blockIdx.z` = model) + ciągły układ wag `[model][warstwa]` w arenie.
  → 32 modele × 30 epok: 22.3 s vs 26.3 s v3 (i ~590 s v0); VRAM 2.42 MB/model, budżet ~3480 modeli. `versions/v4/NOTES.md`.
- [x] **T2.5** Fused epilog bias+ReLU w GEMM (v4, `FUSE=true`). Softmax+CE+grad już fused od v2.
- [ ] **T2.6** Bit-packing danych wejściowych + kernel pierwszej warstwy na bitach. (po M3; oszacowanie: 600 bitów = 75 B zamiast 2400 B → ~32× mniej danych na PCIe/VRAM)

### Faza 3 — DP-SGD
- [x] **T3.1** Wariant naiwny zastąpiony analizą: materializacja per-sample = B×params×4 B ≈ 92 MB/model
  (przy B=128) — ghost norm eliminuje ten koszt całkowicie. Uzasadnienie w `versions/v5/NOTES.md`.
- [x] **T3.2** `v5`: ghost norm (||a_i||²·||δ_i||²) + clip + szum cuRAND + update; test vs jawny iloczyn zewnętrzny.
  → σ=1.0: ε=7.8, test_acc 0.06; σ=0.5: ε=32, test_acc 0.27 (bez DP: 0.70). `versions/v5/NOTES.md`.
- [x] **T3.3** Accountant RDP (moments accountant, Abadi 2016) w `common/rdp.cpp` + `test_rdp`.

### Faza 4 — System i overlap
- [x] **T4.1** `v6`: CPU+GPU jednocześnie (`omp parallel sections`), `--gpu-models K` podział; wyniki = v0/v4.
  → 4 GPU + 4 CPU naraz: 9.2 s dla 8 modeli × 3 epoki; krzywa podziału → M4 (T5.2). `versions/v6/NOTES.md`.
- [x] **T4.2** `v6`: pinned (`cudaMallocHost`) + 2 streamy + double buffering + eventy (overlap H2D/compute).
  Wariant Unified Memory (Pascal page faulting) — do porównania w M4.
- [x] **T4.3** `v6 --lira 1`: scoring LiRA (logit IN/OUT, AUC rangowe, TPR@0.1%FPR) — 8 modeli × 10 epok: AUC=0.553.

### Faza 5 — Badania (M4)
- [ ] **T5.1** `bench.sh` + `plots.py`: rozgrzewka, ≥10 powtórzeń, mediana + odchylenie, CSV.
- [ ] **T5.2** Wykresy: czas vs liczba modeli / szerokość / dataset; strong + weak scaling CPU; roofline kerneli;
  VRAM vs konfiguracja; udział PCIe; krzywa podziału CPU/GPU; AUC LiRA vs ε.

## 6. Kryteria końca optymalizacji

- GEMM osiąga sensowny % peaku (cel orientacyjny: ≥ 50–60% FP32 dla dużych rozmiarów) i jest blisko roofline.
- Brak alokacji w pętli, VRAM wykorzystany świadomie (maksymalna liczba modeli równolegle wynika z budżetu).
- Transfery PCIe schowane pod obliczeniami (widoczne w Nsight Systems).
- Podział CPU/GPU zrównoważony (oba kończą w podobnym czasie).

## 7. Ryzyka / otwarte pytania

1. System na PC: Linux/WSL2 vs Windows (Nsight, OpenMP, `cudaMallocAsync` na WSL2 — sprawdzić wcześnie).
2. Potwierdzić z prowadzącym: zakaz cuBLAS, dozwolone cuRAND/Thrust.
3. Małe macierze (MLP ~600×256×100) mogą być za małe, by nasycić GPU → stąd batched multi-model jako kluczowa technika.
4. Ghost norm wymaga starannej matematyki w backward — najpierw test vs naiwny wariant na małym przykładzie.

## 8. Instrukcja dla agenta (TL;DR)

1. Weź jedno zadanie `Tx.y`, przeczytaj sekcje 2 i 4.
2. Napisz kod + test vs referencja CPU; uruchom test.
3. Zmierz (czas, GFLOP/s, VRAM) i dopisz wynik do `versions/vN/NOTES.md`.
4. Zaznacz checkbox i opisz w 2–3 zdaniach, co zrobiłeś i **dlaczego** — tak, żeby dało się to obronić na zajęciach.
