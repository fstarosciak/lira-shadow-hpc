# lira-shadow-hpc — shadow models (DP-SGD) for LiRA on Purchase-100, hand-written CUDA kernels on GPU

Plan: [`PROJEKT.md`](PROJEKT.md) · tło i milestone'y: [`chce-zrobic-projekt-na-shimmying-wombat.md`](chce-zrobic-projekt-na-shimmying-wombat.md)

## Gdzie co się dzieje

Kod edytujemy na Macu, a **budujemy i uruchamiamy wyłącznie na serwerze** (`ssh.fstarosc.pl`).
Serwer: GTX 1070 (sm_61, 8 GiB), Ryzen 7 2700 (8 rdzeni / 16 wątków), Debian 13,
CUDA 12.4 + g++-13, bo CUDA 12.4 nie obsługuje domyślnego gcc 14.
`remote.sh` wysyła kod na serwer, uruchamia polecenie i ściąga `results/` z powrotem.

```bash
./remote.sh data/get_data.sh                  # raz: pobiera Purchase-100 na serwer
./remote.sh test                              # cmake + build + ctest
./remote.sh ./build/hello                     # GPU, sm_61, wątki OpenMP
./remote.sh ./build/v0 --models 4 --verbose 1 # sekwencyjny CPU
./remote.sh ./build/v1 --models 16            # OpenMP
./remote.sh bench/scaling_cpu.sh              # skalowanie v1 → results/scaling_v1.csv
```

Na serwerze projekt leży w `~/obliczenia_superkomputerowe`, a cmake jest zainstalowany przez `pipx`
w `~/.local/bin`.

## Parametry (`--klucz wartość`)

| klucz | domyślnie | znaczenie |
|---|---|---|
| `--models` | 4 | liczba modeli shadow |
| `--hidden` | 256 | warstwy ukryte, np. `512,256` |
| `--epochs` / `--batch` / `--lr` | 30 / 128 / 0.05 | SGD |
| `--pool` / `--test` | 20000 / 5000 | pula LiRA (model trenuje na połowie) / zbiór testowy |
| `--seed` | 42 | ziarno (te same modele w każdej wersji) |
| `--verbose` | 0 | 1 = loss po każdej epoce (model 0) |

Ostatnia linia wyjścia: `RESULT,wersja,modele,wątki,czas_s` — dla skryptów w `bench/`.

## Struktura

```
common/     wspólny kod: dataset, MLP na CPU (referencja), RNG, timery, CUDA_CHECK, DeviceBuffer
versions/   v0, v1, ... — każda wersja: main + NOTES.md (profil → wąskie gardło → decyzja → wynik)
tests/      testy (ctest), kod wyjścia != 0 przy błędzie
tools/      hello.cu (sprawdzenie środowiska)
bench/      skrypty pomiarowe → results/*.csv
data/       get_data.sh (same dane są tylko na serwerze)
remote.sh   synchronizacja z serwerem + zdalne uruchamianie
```
