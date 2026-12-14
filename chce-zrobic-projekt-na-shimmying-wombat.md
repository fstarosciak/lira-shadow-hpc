# Projekt: Obliczenia superkomputerowe — plan

## Kontekst
Projekt **standardowy**, **samodzielny**, w **C++/CUDA**. Realizacja z pomocą AI (do zgłoszenia zgodnie
z wytycznymi WIT — trzeba rozumieć i umieć obronić każdą linijkę, bo odpowiedź jest indywidualna).

**Sprzęt:** jeden PC z **GTX 1070 (Pascal, 8 GB, compute 6.1)** + wielordzeniowy CPU. Mac = tylko terminal SSH.
GTX 1070 wystarcza — RTX 2060 niepotrzebne (2060 ma mniej VRAM: 6 GB vs 8 GB, a tensor cores i tak
nieużywane przy własnych kernelach). FP32 (`float`), nie FP64.

**Jak spełniamy wymóg „wiele rdzeni + wiele węzłów":**
- wiele rdzeni → CPU + OpenMP,
- „wiele jednostek / komputer z dodatkowym urządzeniem" → CPU + GPU (regulamin wprost to dopuszcza),
- wariant „cały system jednocześnie" → CPU i GPU trenują **równocześnie**, praca dzielona proporcjonalnie
  do przepustowości. Brak MPI między maszynami → brak ryzyka macOS↔Linux.

## Temat
**Membership Inference Attack (LiRA) przeciw modelom trenowanym z DP-SGD — na heterogenicznym CPU+GPU**

- **Co liczymy (źródło obciążenia HPC):** LiRA (Carlini i in., *Membership Inference Attacks From First
  Principles*) wymaga wytrenowania **setek modeli „shadow"**. To ciężki, dobrze zrównoleglalny workload.
- **Rdzeń pisany samodzielnie (to, co optymalizujemy):** trening małego **MLP** — forward + backward +
  SGD, czyli w praktyce **mnożenie macierzy (GEMM)** + elementwise. Plus **DP-SGD**: per-próbkowe
  przycinanie gradientów (clipping) + szum Gaussa + rachunek prywatności ε (accountant RDP).
- **Model/dane:** MLP (same warstwy gęste, bez konwolucji) na **Purchase-100** — klasyczny benchmark MIA,
  mocno się przeucza → atak faktycznie działa i widać sygnał. ~600 cech binarnych, 100 klas, mieści się w 8 GB.
- **Strona badawcza:** jak siła prywatności ε w DP-SGD wpływa na skuteczność ataku LiRA (AUC, TPR przy niskim FPR).

Biblioteki (OpenMP, CUDA runtime, cuRAND do szumu) jako narzędzia — OK. PyTorch/cuBLAS/cuDNN **nie**,
bo zastąpiłyby optymalizowany rdzeń. Do potwierdzenia z prowadzącym w M1.

## Milestone'y

### M1 — Temat (zajęcia 3)
Przedstawić temat, sprzęt (1 PC: CPU+GPU), i że rdzeń (GEMM treningu + DP-SGD) piszesz sam, a CUDA/OpenMP
to narzędzia. Potwierdzić dozwolone biblioteki i zakres.

### M2 — Przegląd literatury (zajęcia 5)
Źródła (PDF-y z zaznaczonymi fragmentami, trzeba umieć wskazać uzasadnienia):
- Shokri i in. (2017): *Membership Inference Attacks Against ML Models* — benchmark Purchase-100, shadow models.
- Carlini i in. (2022): *MIA From First Principles* — LiRA, test ilorazu wiarygodności.
- Abadi i in. (2016): *Deep Learning with Differential Privacy* — DP-SGD (clipping + szum + accountant).
- Mironov (2017): *Rényi Differential Privacy* — rachunek ε.
- Nyland/Harris/Prins, *GPU Gems 3* rozdz. 31 **lub** dowolny materiał o kafelkowanym GEMM (shared memory) — technika kernela.
- Amdahl / Gustafson — definicje speedupu i efektywności do metodologii M4.
Dokument: lista źródeł + wnioski + uzasadnienie wyboru (MLP+Purchase-100, LiRA, własny GEMM) + dokładny zakres.

### M3 — Implementacja iteracyjna (zajęcia 9)
Każda wersja osobny katalog `v0…vN` + notatka: profil, wąskie gardło, decyzja, wynik. Zachowujemy wszystkie.
- **v0** — sekwencyjny CPU C++. Poprawność treningu MLP, baseline, wzorzec dla reszty.
- **v1** — OpenMP: równoległy trening wielu shadow-modeli na rdzeniach CPU. Profil (Instruments/perf): cache, SoA.
- **v2** — naiwny CUDA: trening na GPU, naiwny GEMM. Profil Nsight Compute → memory-bound.
- **v3** — zoptymalizowany GEMM na GPU: kafelkowanie w shared memory, coalescing, occupancy. **Główna optymalizacja.**
- **v4** — DP-SGD: per-próbkowy clipping (nie da się od razu zsumować gradientów → wąskie gardło). Optymalizacja: efektywne per-sample normy, mikrobatche, cuRAND.
- **v5** — **CPU+GPU jednocześnie**: wątek-host steruje GPU, OpenMP liczy resztę; ensemble dzielony proporcjonalnie do przepustowości. To wariant „cały system jednocześnie".
- **v6** — overlap: kopiowanie H2D/D2H nakładane na obliczenia (CUDA streams, double buffering).
- Uzasadnienie końca: kernel blisko roofline GPU, podział CPU/GPU zrównoważony.

### M4 — Badania (zajęcia 13)
- Czas vs: liczba modeli, rozmiar modelu (szerokość/głębokość), rozmiar datasetu. Wykresy log-log.
- Skalowanie: 1..N rdzeni CPU (strong + weak scaling, speedup, efektywność); sam GPU; CPU+GPU vs sam GPU.
- **Wpływ współczynnika podziału CPU/GPU na czas** — krzywa z minimum (heterogeniczne równoważenie).
- Zasoby: zużycie VRAM vs rozmiar modelu/batcha, transfer PCIe (bajty/krok, udział w czasie).
- Złożoność: forward/backward MLP = O(batch·Σ wymiarów warstw) mnożeń; RAM + PRAM dla GEMM
  (CREW PRAM: mnożenie n×n w O(log n) przy ~n³ procesorach).
- **Analiza badawcza (nietrywialna):** skuteczność LiRA (AUC, TPR@niski FPR) jako funkcja ε w DP-SGD.
- Metodologia: rozgrzewka, ≥10 powtórzeń, mediana + odchylenie, opisana konfiguracja, skrypty do odtworzenia.

## Ryzyka / do sprawdzenia w tygodniu 1
1. **System na PC:** Linux (natywny lub WSL2) jest najwygodniejszy dla nvcc + OpenMP + Nsight. Jeśli Windows —
   native nvcc + MSVC działa, ale profilowanie/OpenMP prościej na Linux/WSL2. Ustalić wcześnie.
2. **„Hello world" GPU+CPU** na PC przez SSH z Maca: `nvcc` kompiluje, kernel startuje, OpenMP widzi rdzenie.
3. Pobranie i wczytanie Purchase-100 (format, podział na member/non-member dla LiRA).

## Weryfikacja
- Poprawność: każda wersja vs v0 (ta sama krzywa strat/accuracy w granicach losowości ziarna).
- `bench.sh` uruchamia warianty i zapisuje CSV; `plots.py` rysuje wykresy do M4.
- Sanity MIA: bez DP atak ma wyraźne AUC > 0.5; z silnym DP (małe ε) AUC spada ku 0.5.
