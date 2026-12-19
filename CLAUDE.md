# CLAUDE.md

## Zasady bezwzględne

- **Tryb caveman zawsze włączony** (poziom full), od pierwszej odpowiedzi w każdej sesji, bez
  czekania na `/caveman`. Wyłącza go tylko polecenie „stop caveman” / „normal mode”. Wyjątki: ostrzeżenia
  o bezpieczeństwie i potwierdzenia nieodwracalnych operacji piszesz normalnie. Kod, komentarze,
  `NOTES.md` i dokumenty piszesz normalnym językiem, nie caveman.
- Odpowiadasz po polsku.
- **Nigdy nie commitujesz i nie pushujesz** (`git commit`, `git push`, `gh pr ...` itp.), nawet jeśli
  wydaje się to naturalnym krokiem. Zmiany zostają w plikach, commity robi użytkownik.
- **Żadnych sekretów:** nie zapisujesz haseł, tokenów, kluczy API, kluczy SSH ani danych logowania do
  plików projektu, komentarzy, notatek czy wiadomości i nie wysyłasz ich do zewnętrznych usług. Nie
  czytasz i nie kopiujesz `~/.ssh/`, plików `.env` itp. bez wyraźnej prośby. Jeśli trafisz na sekret,
  nie powtarzasz go, tylko informujesz użytkownika.

## Projekt

Projekt HPC na przedmiot „Obliczenia superkomputerowe”: trening setek małych MLP („shadow models” do
ataku LiRA na Purchase-100, z DP-SGD) na **GTX 1070 (Pascal, sm_61, 8 GB)** + Ryzen 7 2700. ML jest
tylko źródłem obciążenia; ocenia się własne kernele CUDA i zarządzanie pamięcią GPU.

- `PROJEKT.md`: plan implementacji, zasady, lista zadań `Tx.y` z checkboxami. Czytaj przed pracą.
- `NOTES.md`: przegląd stanu projektu, wyniki code review, jak weryfikować, co zostało.
- `versions/vN/NOTES.md`: notatka każdej wersji (profil → wąskie gardło → decyzja → wynik).
- `chce-zrobic-projekt-na-shimmying-wombat.md`: tło, literatura, milestone'y M1–M4.

Status (2026-12-19): v0–v6 istnieją; poprawiono krytyczne błędy DP-SGD/RDP, CPU DP, LiRA,
pipeline, timery, parser CLI i pakowanie. Wykonano 10 serii M4 po 10 powtórzeń (1210 surowych
wierszy danych), zregenerowano CSV/PNG i 10-stronicowy raport. Aktualny status i ograniczenia:
`M4_Badania.md`; kontrola kompletności: `results/m4_validation.csv`. Przed oddaniem użytkownik
musi uzupełnić autora raportu i wymagane oświadczenie o AI. Nie commituj i nie pushuj.

## Zasady z PROJEKT.md (najważniejsze)

- C++17 + CUDA, FP32. **Zakazane: cuBLAS, cuDNN, CUTLASS, PyTorch.** Dozwolone: CUDA runtime,
  cuRAND, OpenMP, Thrust tylko w testach.
- Użytkownik musi rozumieć i obronić każdą linijkę: małe zmiany, komentarz *dlaczego* przy każdej
  nieoczywistej decyzji (rozmiar kafla, padding, launch config).
- Każda wersja w osobnym `versions/vN/` + `NOTES.md`. Starych wersji nie nadpisujesz.
- Każdy kernel ma test vs referencja CPU (`common/mlp_cpu.cpp`), tolerancja względna ~1e-4.
- Brak `cudaMalloc`/`cudaFree` w pętli treningowej. Każde wywołanie CUDA przez `CUDA_CHECK`.
- Po zadaniu: pomiar w `versions/vN/NOTES.md`, checkbox w `PROJEKT.md`, 2–3 zdania co i dlaczego.

## Build i uruchamianie

- Edycja na Macu, build i uruchamianie **tylko na serwerze** przez `./remote.sh` (polecenia w
  `README.md`). Na Macu całości nie zbudujesz: CMake wymusza `g++-13` i CUDA.
- Testy CPU da się skompilować lokalnie clangiem (bez CUDA):
  `clang++ -std=c++17 -O2 -Icommon tests/test_mlp_cpu.cpp common/dataset.cpp common/mlp_cpu.cpp -o <scratchpad>/t && <scratchpad>/t`
- SSH z sandboxa Claude nie działał (2026-11-13: `websocket: bad handshake`, proxy w ssh config).
  Polecenia serwerowe proś użytkownika o uruchomienie przez `! ./remote.sh ...`.
- **Uwaga:** `remote.sh` od 2026-12-19 nie używa domyślnie `rsync --delete`, więc zwykły build/test
  nie kasuje nieznanych plików na serwerze. Raporty Nsight (`*.nsys-rep`, `*.ncu-rep`) i `perf.data`
  nadal zapisuj do `results/`; przed ręcznym usuwaniem plików zrób kopię zapasową.
- Dane Purchase-100 (`data/dataset_purchase` + cache `.bin`) są tylko na serwerze.

## Konwencje kodu

- Macierze row-major. `W_l` ma kształt `[in × out]`. Trzy warianty GEMM: `gemm_nn` (forward),
  `gemm_tn` (`dW = Aᵀ·dZ`), `gemm_nt` (`dA = dZ·Wᵀ`). Wersje GPU muszą zachować te konwencje.
- Wszystkie parametry modelu w jednym wektorze `[W0, b0, W1, b1, ...]`, gradient w tym samym układzie.
- RNG przez `make_rng(seed, RngPurpose, model_id)`: model `m` ma te same wagi i dane w każdej wersji.
  Poprawność nowej wersji sprawdzasz porównaniem linii `model ...` z v0.
- Wspólne parametry i wypis przez `common/experiment.hpp`. Ostatnia linia wyjścia to
  `RESULT,wersja,modele,wątki,czas_s` (czytają ją skrypty w `bench/`).
- Testy: `tests/check.hpp` (`CHECK`, `CHECK_CLOSE`), rejestracja w `CMakeLists.txt`, ctest.
  Nie używasz `assert` (wyłączony w Release).
- Komentarze po polsku.
