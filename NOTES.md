# Przegląd projektu: status, co zrobione, jak to sprawdzić

Stan na 2026-11-13 (ostatnie zmiany w plikach: 2026-11-01). Plan: `PROJEKT.md`, tło i milestone'y:
`chce-zrobic-projekt-na-shimmying-wombat.md`, notatki wersji: `versions/v*/NOTES.md`.

## 1. Status w skrócie

| Faza | Zadania | Status |
|---|---|---|
| 0 — Infrastruktura | T0.1 hello, T0.2 CMake + `common/` CUDA, T0.3 loader | **zrobione** |
| 1 — Baseline CPU | T1.1 `v0`, T1.2 `v1` (OpenMP) | **zrobione**; brakuje profilu `perf` (TODO w NOTES) |
| 2 — GPU i pamięć (rdzeń projektu) | T2.1–T2.5, T2.6 bit-packing | **zrobione oprócz T2.6** (v2 naiwny, v3 tiled GEMM, arena+budżet VRAM, v4 batched+fused) |
| 3 — DP-SGD | T3.1–T3.3 | **zrobione** (v5: ghost norm + clip + szum + RDP accountant; T3.1 zastąpiony analizą) |
| 4 — System i overlap | T4.1–T4.3 | **zrobione** (v6: CPU+GPU naraz, pinned+streamy, LiRA AUC) |
| 5 — Badania (M4) | T5.1–T5.2 | nie rozpoczęte (jest tylko `bench/scaling_cpu.sh`) |

**M3 (implementacja, zajęcia 9) gotowe:** v0–v6, każda w `versions/vN/` z NOTES.md
(profil → wąskie gardło → decyzja → wynik), testy 7/7 vs referencja CPU, commity w git.
Wyniki v2–v6 zgodne z v0 w tolerancji fp32. `results/gemm_bench_v3.csv` = tabela GFLOP/s.
Do M3 zostało: poprawić `remote.sh` (zrobione), `git init` (zrobione).

## 2. Co zostało zrobione i jak to działa

### 2.1 Workflow Mac → serwer (`remote.sh`)

Kod edytujesz na Macu, ale budujesz i uruchamiasz go tylko na serwerze (GTX 1070, Ryzen 7 2700,
Debian 13, CUDA 12.4). `remote.sh` robi trzy rzeczy:

1. `rsync --delete` wysyła kod na serwer do `~/obliczenia_superkomputerowe`. Pomija `build/`,
   `results/` i pobrane dane, które żyją tylko na serwerze.
2. Uruchamia tam polecenie: `build` (cmake + make), `test` (build + ctest) albo dowolną komendę.
3. Ściąga `results/` z powrotem na Maca.

`CMakeLists.txt` wymusza `g++-13`, bo CUDA 12.4 nie obsługuje domyślnego gcc 14 z Debiana 13,
i ustawia `sm_61` (Pascal) oraz `-lineinfo` dla Nsight. Dlatego projektu w całości nie zbudujesz
na Macu (to celowe).

### 2.2 Dane (T0.3): `data/get_data.sh`, `common/dataset.*`

- `get_data.sh` pobiera Purchase-100 (CSV: etykieta 1..100 i 600 cech 0/1, 197 324 wierszy).
- `load_purchase100()` przy pierwszym uruchomieniu parsuje CSV (~2 s) i zapisuje binarny cache
  `dataset_purchase.bin`. Kolejne uruchomienia czytają cache w < 0.1 s.
- Cechy trzymane są jako `uint8` (118 MB zamiast 470 MB jako `float`). Na `float` zamienia je
  dopiero `gather_batch()` przy składaniu batcha.
- Podział pod LiRA (`make_split`, `member_indices`):
  - **pool** (domyślnie 20 000 próbek): każdy model shadow trenuje na losowej połowie puli. Dla
    każdej próbki są więc modele, które ją widziały (IN), i takie, które jej nie widziały (OUT),
    a to jest dokładnie to, czego potrzebuje atak LiRA.
  - **test** (5 000): próbki, których nie widzi żaden model; służą do mierzenia accuracy.
  - Przynależność wynika tylko z `(seed, model_id)`, więc atak odtworzy ją bez zapisywania list.

### 2.3 Deterministyczny RNG: `common/rng.hpp`

`make_rng(seed, cel, id)` daje osobny strumień losowy dla każdej pary (cel, model). Cele to podział
danych, przynależność i trening. Dzięki temu model nr 7 ma te same wagi startowe, ten sam podzbiór
danych i tę samą kolejność batchy w każdej wersji i na każdym wątku. To podstawa całej weryfikacji:
**każdą nową wersję porównujemy z v0 wynik w wynik**.

### 2.4 Referencyjny MLP na CPU (T1.1): `common/mlp_cpu.*`

To wzorzec, z którym będzie porównywany każdy kernel GPU, więc liczy się czytelność, nie szybkość.

- Architektura: 600 → 256 (ReLU) → 100 (logity), softmax + cross-entropy, mini-batch SGD
  (batch 128, lr 0.05, 30 epok). Warstwy ukryte ustawia się parametrem `--hidden`.
- Wszystkie parametry siedzą w jednym wektorze `Mlp::params` = `[W0, b0, W1, b1]`. SGD (a później
  szum DP) to jedna pętla, a kopia modelu na GPU to jeden `memcpy`. Gradient ma ten sam układ.
- `W_l` ma kształt `[in × out]` row-major, więc forward to zwykłe `Z = A·W`. Trening potrzebuje
  trzech wariantów GEMM i dokładnie te same trzy trzeba będzie napisać w CUDA:
  - `gemm_nn`: `Z = A·W` (forward),
  - `gemm_tn`: `dW = Aᵀ·dZ` (gradient wag),
  - `gemm_nt`: `dA = dZ·Wᵀ` (gradient wejścia).
- Kolejność pętli w GEMM jest taka, że najgłębsza pętla idzie po ciągłej pamięci, więc kompilator
  ją wektoryzuje.
- `Workspace` (aktywacje, delty, gradient) jest alokowany raz przed treningiem i w pętli nie ma
  alokacji. To ta sama zasada, co „żadnego `cudaMalloc` w pętli” na GPU.
- Szczegóły numeryczne: softmax odejmuje maksimum (brak `exp` overflow), gradient po logitach to
  `(p − onehot)/B`, a pochodna ReLU w backward to `act > 0`, więc nie trzeba trzymać `z`.
- `train_shadow_cpu()` trenuje jeden model od zera z lokalnym stanem, więc można ją bezpiecznie
  wołać równolegle.

Wynik v0: loss 4.45 → 0.32, train acc 0.96, test acc 0.70 (wyraźne przeuczenie, czyli sygnał dla
LiRA). Czas 18.4 s/model, ~230 GFLOP/model, czyli ~12.5 GFLOP/s na jednym rdzeniu.

### 2.5 v0 i v1: `versions/v0/main.cpp`, `versions/v1/main.cpp`

- Obie wersje mają wspólny `common/experiment.hpp` (parametry, wypis konfiguracji, wyniki), więc
  różnią się tylko sposobem liczenia. Parametry są walidowane przed regionem równoległym, bo
  wyjątek wewnątrz `omp parallel` zabija program.
- v0 trenuje modele po kolei w pętli.
- v1 to ta sama pętla z `#pragma omp parallel for schedule(dynamic)`: jeden model na wątek, bez
  synchronizacji (modele są niezależne, każdy wątek pisze do własnego `results[m]`).
- Ostatnia linia wyjścia `RESULT,wersja,modele,wątki,czas_s` jest dla skryptów pomiarowych.

Pomiar strong scaling (`bench/scaling_cpu.sh` → `results/scaling_v1.csv`, 48 modeli × 2 epoki,
3 powtórzenia): speedup 5.47 przy 8 wątkach (E = 0.68) i 6.15 przy 16 (SMT). Analiza
i hipotezy są w `versions/v1/NOTES.md`.

### 2.6 Infrastruktura CUDA (T0.1, T0.2): `common/*.cuh`, `tools/hello.cu`

- `CUDA_CHECK(call)`: każdy błąd CUDA wypisuje plik:linia i kończy program.
- `DeviceBuffer<T>`: RAII na `cudaMalloc`/`cudaFree`. Można go przenosić, nie można kopiować
  (kopia oznaczałaby podwójne `cudaFree`).
- `GpuTimer`: pomiar przez `cudaEvent`. Zegar CPU nie mierzy kerneli, bo launch jest asynchroniczny.
- `hello`: pokazuje GPU, sm_61, liczbę SM, uruchamia prawdziwy kernel i sprawdza wynik, pokazuje
  liczbę wątków OpenMP.

Na razie to tylko narzędzia. Nic z tego nie liczy jeszcze treningu na GPU.

### 2.7 Testy (`tests/`, uruchamiane przez ctest)

| Test | Co sprawdza |
|---|---|
| `test_dataset` | parsowanie CSV (także końce linii `\r\n`), cache zapis/odczyt, `gather_batch`, rozłączność pool/test, determinizm i rozmiar `member_indices` |
| `test_mlp_cpu` | 3 warianty GEMM vs wzór z definicji (macierze niekwadratowe, żeby wyłapać pomylone M/N/K); **gradient check** każdego parametru (backward vs różnica centralna); overfit małego zbioru (acc → 1.0) |
| `test_cuda_common` | `DeviceBuffer` (kopie H2D/D2H, move), kernel `scale`, `GpuTimer` |

`CHECK` zlicza błędy zamiast przerywać i nie używa `assert`, który w Release (`NDEBUG`) jest wyłączony.

## 3. Jak to zweryfikować

Wszystko z katalogu projektu na Macu. Polecenia z `./remote.sh` wymagają działającego SSH do serwera.

```bash
# 1. Build + wszystkie testy (oczekiwane: 3/3 passed;
#    "test_dataset: OK", "test_mlp_cpu: OK", "test_cuda_common: OK")
./remote.sh test

# 2. Środowisko (oczekiwane: GTX 1070, sm_61, 15 SM, "Kernel: OK", "OpenMP: 16 wątków")
./remote.sh ./build/hello

# 3. Poprawność treningu v0: loss powinien spadać z ~4.45 do ~0.32,
#    model 0: train_acc ~0.96, test_acc ~0.70, czas ~18 s
./remote.sh ./build/v0 --models 1 --verbose 1

# 4. v1 daje wyniki identyczne z v0 (oczekiwane: "IDENTYCZNE")
./remote.sh './build/v0 --models 4 --epochs 3 | grep ^model > /tmp/v0.txt;
             ./build/v1 --models 4 --epochs 3 | grep ^model > /tmp/v1.txt;
             diff /tmp/v0.txt /tmp/v1.txt && echo IDENTYCZNE'

# 5. Skalowanie (~20 min), wynik w results/scaling_v1.csv
./remote.sh bench/scaling_cpu.sh
```

Testy CPU działają też lokalnie na Macu, bez serwera i bez CUDA:

```bash
clang++ -std=c++17 -O2 -Icommon tests/test_mlp_cpu.cpp common/dataset.cpp common/mlp_cpu.cpp -o /tmp/t && /tmp/t
clang++ -std=c++17 -O2 -Icommon tests/test_dataset.cpp common/dataset.cpp common/mlp_cpu.cpp -o /tmp/t && /tmp/t
```

**Sprawdzone 2026-11-13:** oba testy CPU przechodzą lokalnie (Apple clang), overfit: acc 0.20 → 1.00,
loss 0.0231. Testów na serwerze nie dało się uruchomić z tej sesji (SSH przez proxy zwrócił
`websocket: bad handshake`). Kroki 1–5 trzeba odpalić samodzielnie.

**Test mutacyjny (czy testy w ogóle łapią błędy):** zakomentuj maskę ReLU w backward
(`common/mlp_cpu.cpp:152`, linia `if (a[i] <= 0.0f) d_prev[i] = 0.0f;`) i uruchom `test_mlp_cpu`.
Gradient check powinien zgłosić błędy (wg `versions/v0/NOTES.md` 32 błędy). Potem przywróć linię.

## 4. Uwagi z przeglądu kodu

Kod jest czysty, dobrze skomentowany („dlaczego”, nie „co”) i zgodny z zasadami z `PROJEKT.md`.
W obliczeniach nie ma błędów. Liczby w NOTES (mediany, speedup, efektywność, 230 GFLOP,
12.5 GFLOP/s) zostały przeliczone z CSV i wzorów i się zgadzają, z jednym wyjątkiem (pkt 2). Do poprawy,
od najważniejszych:

1. **`remote.sh`: `rsync --delete` skasuje profile zapisane na serwerze.** Każdy plik w katalogu
   projektu na serwerze, którego nie ma na Macu i który nie jest wykluczony, znika przy następnym
   `./remote.sh ...`. Dotyczy to raportów Nsight (`*.nsys-rep`, `*.ncu-rep`) i `perf.data`, czyli
   dokładnie tego, co ma powstać w T2.1 („profil zapisany jako punkt odniesienia”) i w TODO v0/v1.
   Poprawka: zapisuj raporty do `results/` (wykluczony i ściągany na Maca), np.
   `nsys profile -o results/v2_naive ...`, albo dodaj `--exclude '*.nsys-rep' --exclude '*.ncu-rep'
   --exclude 'perf.data*'` do rsync.
2. **`versions/v1/NOTES.md`: zdanie „Rozrzut między powtórzeniami < 4%” jest nieprawdziwe.**
   Z CSV: 5.0% przy 3 wątkach, 4.8% przy 8 (max−min względem min). Popraw na „≤ 5%”.
3. **Benchmark skalowania mierzy też ewaluację.** `train_timer` obejmuje trening oraz `accuracy()` na
   10 000 członkach i 5 000 próbkach testowych. Przy `EPOCHS=2` ewaluacja to ok. 25% zmierzonego
   czasu (~5.4 GFLOP forward vs ~15.4 GFLOP treningu). Strong scaling to nie psuje (ta sama praca dla
   każdej liczby wątków), ale z tego CSV nie wolno liczyć czasu na epokę ani GFLOP/s, a komentarz
   „każda epoka kosztuje tyle samo” pomija ten stały koszt. Przy porównaniach CPU vs GPU warto
   mierzyć trening i ewaluację osobno.
4. **3 powtórzenia zamiast ≥ 10.** Metodologia M4 (`PROJEKT.md` T5.1) wymaga ≥ 10 powtórzeń, mediany
   i odchylenia. Przed M4: `REPS=10 ./remote.sh bench/scaling_cpu.sh`.
5. **Analiza 9–15 wątków pomija „rundy” modeli.** Przy 48 modelach i `t` wątkach potrzeba
   ⌈48/t⌉ rund: 8 wątków → 6 rund, 9 wątków → też 6, 10–11 → 5, 12–15 → 4, 16 → 3. Brak zysku przy
   9 wątkach wynika więc częściowo z tego, a nie tylko z SMT. Do tego wątki nie są przypięte do rdzeni
   (`OMP_PLACES`/`OMP_PROC_BIND` nieustawione), więc o tym, które rdzenie mają 2 wątki, decyduje
   scheduler Linuksa. Dla powtarzalności: `OMP_PLACES=cores OMP_PROC_BIND=close` w skrypcie albo
   wzmianka o tym w NOTES. Warto to umieć wyjaśnić na obronie.
6. **Projekt nie jest repozytorium git.** Jest `.gitignore`, ale nie ma historii, a zasada „starych
   wersji nie nadpisujemy” opiera się tylko na katalogach. Zalecane: `git init` i commit. Uwaga:
   `.gitignore` wyklucza `results/`, więc CSV, na którym opiera się `versions/v1/NOTES.md`, nie
   trafiłby do repo. Rozważ ignorowanie tylko dużych raportów, a commitowanie `results/*.csv`.
7. **Drobne w `common/args.hpp`:** `std::stoi("4x")` zwraca 4 bez błędu, a nieznany klucz (np. literówka
   `--model 16`) jest cicho ignorowany i program bierze domyślne 4 modele. Konfiguracja jest
   wypisywana na starcie, więc da się to zauważyć, ale można odrzucać nieznane klucze.
8. **`bench/scaling_cpu.sh` odwołuje się do `plots.py`**, którego jeszcze nie ma (mediana i speedup
   w NOTES v1 były liczone ręcznie).

## 5. Co zostało do zrobienia

### Zaległe z faz 0–1
- `perf record ./build/v0 --models 1`: potwierdzić, że > 90% czasu to `gemm_*` (TODO w v0/NOTES).
- `perf stat -e cycles,instructions,cache-misses` przy 1 i 8 wątkach, żeby potwierdzić albo obalić
  hipotezy zegara i L3 (TODO w v1/NOTES).
- Weak scaling CPU (M4 wymaga strong i weak); na razie jest tylko strong.

### Faza 2: GPU i pamięć (rdzeń projektu, priorytet)
- **T2.1 `v2`**: naiwny trening na GPU (3 warianty GEMM jako naiwne kernele, bias+ReLU,
  softmax+CE, SGD), test vs `mlp_cpu` (tolerancja ~1e-4), profil Nsight jako baseline.
  Najpierw popraw pkt 1 z sekcji 4.
- **T2.2**: arena allocator, raport VRAM, budżet pamięci (ile modeli mieści się w ~7.5 GB).
- **T2.3 `v3`**: GEMM tiled → register blocking → `float4` → padding, z tabelą GFLOP/s po każdym kroku.
- **T2.4**: batched GEMM (`blockIdx.z` = model), ciągły układ wag wielu modeli.
- **T2.5**: fused epilogi (bias+ReLU, softmax+CE+grad).
- **T2.6**: bit-packing wejścia (600 bitów = 75 B) i pierwsza warstwa na bitach.

### Fazy 3–5
- **DP-SGD**: naiwny z materializacją per-sample (T3.1), ghost norm + fused clip/noise/update (T3.2),
  accountant RDP (T3.3).
- **System**: CPU+GPU naraz z podziałem wg przepustowości (T4.1), streams + pinned + double
  buffering oraz wariant Unified Memory (T4.2), LiRA: batched inferencja, AUC, TPR@0.1% FPR (T4.3).
- **Badania**: `bench/bench.sh` + `bench/plots.py` (rozgrzewka, ≥ 10 powtórzeń, mediana ±
  odchylenie), wszystkie wykresy z T5.2, w tym roofline kerneli i AUC LiRA vs ε.

### Poza kodem (nie widać śladu w repo, do sprawdzenia)
- Potwierdzenie z prowadzącym zakazu cuBLAS i zgody na cuRAND/Thrust (`PROJEKT.md` §7, pkt 2).
- M2: przegląd literatury (PDF-y z zaznaczeniami, dokument z wnioskami).

## 6. Proponowana kolejność

1. Poprawić `remote.sh` (pkt 4.1) i zdanie o rozrzucie w v1/NOTES (pkt 4.2). To 5 minut.
2. `git init` i pierwszy commit stanu po v1.
3. T2.1: naiwny `v2` z testem vs CPU. To odblokowuje całą resztę i jest najbliższym wymaganiem M3.
4. T2.3 (optymalizacja GEMM) przed T2.2: GEMM to „główna optymalizacja” z planu M3 i najwięcej
   materiału do pomiarów. T2.2 potrzebny jest najpóźniej przy batched multi-model (T2.4).
5. Profile `perf` dla v0/v1 można dorobić przy okazji, bo nie blokują GPU.
