# Status wyników — aktualne M4 (2026-12-19)

- `m4_validation.csv` — wynik kontroli wszystkich **10 serii**: 1210 surowych wierszy danych
  (1220 linii z nagłówkami); każda konfiguracja ma 10 unikalnych powtórzeń, a status `OK` jest
  wymagany przed publikacją artefaktów.
- `final_checks_2026-12-19.csv` — maszynowy rejestr końcowych kontroli: clean build, 8/8 ctest,
  sanitizery, 5/5 testów CPU, PDF/PNG, SHA-256 oraz testy odmowy publikacji i atomowego zapisu.
- `m4_run_metadata.csv` — czas rozpoczęcia/zakończenia, liczba powtórzeń, GPU, liczba wątków CPU,
  kernel oraz maksymalna konfiguracja PCIe (gen3 x16; bieżąca generacja zależy od obciążenia).
- `m4_*_raw.csv` — bieżące surowe pomiary z serwera. Skrypty zapisują je przez plik tymczasowy i `mv`
  dopiero po sukcesie, więc przerwany ponowny przebieg nie kasuje kompletnej serii.
- `m4_*_summary.csv` — mediana, odchylenie standardowe próby, minimum, maksimum i liczba powtórzeń
  dla każdej konfiguracji i metryki. `m4_summary.csv` łączy wszystkie serie.
- `scaling_v1.csv`, `scaling_weak_v1.csv`, `models_v4.csv`, `split_v6.csv`, `lira_dp.csv` i
  `gemm_bench_v3.csv` — kopie odpowiednich bieżących raw files zachowane dla zgodności ze starszymi
  nazwami. Nie są to już pomiary sprzed poprawek.
- Wszystkie `*.png` w tym katalogu zostały wygenerowane przez `bench/analyze_m4.py` z bieżących CSV.
- `validation_2026-12-19.csv` — wcześniejsze smoke testy poprawności; zachowane jako walidacja, ale
  **nie zastępują pełnych serii M4**.
- `v2_naive.qdstrm` — historyczny profil Nsight v2; nie jest nowym pomiarem M4.

Pełne konfiguracje, wyniki i ograniczenia: `../M4_Badania.md` oraz `../docs/raport.pdf`.
Raport odtwarza się poleceniem `(cd docs && tectonic raport.tex)` z katalogu projektu po uruchomieniu
`python3 bench/analyze_m4.py results docs`.

## Kopie historyczne przed nadpisaniem

Stare CSV/PNG/QDSTRM zostały zachowane przed publikacją nowych wyników:

- lokalnie: `../backups/m4_historical_20261219T114412Z/` oraz
  `../backups/m4_historical_20261219T114412Z.tar.gz` (15 plików, manifest SHA-256); katalog `backups/`
  jest ignorowany przez git,
- na serwerze: `/home/giovanidziadzia/obliczenia_superkomputerowe_backups/m4_historical_remote_20261219T114412Z`
  (9 plików) oraz kopia lokalnego archiwum `m4_historical_mac_20261219T114412Z.tar.gz` ze zgodnym
  SHA-256.

Starsze timery obejmowały ewaluację, a algorytmy DP/LiRA zostały później poprawione. Archiwa służą
wyłącznie do odtworzenia historii, nie jako wyniki bieżącego kodu.
