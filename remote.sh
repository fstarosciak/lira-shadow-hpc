#!/usr/bin/env bash
# Kod edytujemy na Macu, a budujemy i uruchamiamy na serwerze z GTX 1070.
# Skrypt: (1) wysyła kod na serwer, (2) uruchamia tam polecenie, (3) ściąga results/ z powrotem.
#
# Użycie:
#   ./remote.sh build                          # cmake + kompilacja
#   ./remote.sh test                           # build + ctest
#   ./remote.sh ./build/v1 --models 16         # dowolne polecenie w katalogu projektu
set -euo pipefail
cd "$(dirname "$0")"

HOST=${HOST:-ssh.fstarosc.pl}
DIR=${DIR:-obliczenia_superkomputerowe}
# ClearAllForwardings: ~/.ssh/config ma LocalForward 80/443, niepotrzebne (i głośne) przy każdym wywołaniu.
SSH="ssh -o ClearAllForwardings=yes"

# Na serwer idzie tylko kod. build/, results/ i pobrane dane żyją po stronie serwera.
# Celowo bez --delete: zwykły build/test nie kasuje nieznanych plików na serwerze.
rsync -az -e "$SSH" \
  --exclude build/ --exclude results/ --exclude backups/ --exclude '.DS_Store' \
  --exclude 'data/dataset_purchase*' \
  --exclude '*.nsys-rep' --exclude '*.ncu-rep' --exclude 'perf.data*' \
  ./ "$HOST:$DIR/"

BUILD='cmake -S . -B build && cmake --build build -j'
case "${1:-}" in
  build) CMD="$BUILD" ;;
  test)  CMD="$BUILD && ctest --test-dir build --output-on-failure" ;;
  "")    echo "podaj polecenie, np. ./remote.sh test"; exit 1 ;;
  *)     CMD="$*" ;;
esac

# ~/.local/bin: tam pipx zainstalował cmake; nieinteraktywne ssh nie ma go w PATH.
status=0
$SSH "$HOST" "export PATH=\$HOME/.local/bin:\$PATH && cd $DIR && $CMD" || status=$?

if $SSH "$HOST" "test -d $DIR/results"; then
  # Nie nadpisuj nowszych lokalnych pomiarów starszymi plikami z serwera.
  rsync -az --update -e "$SSH" "$HOST:$DIR/results/" results/
fi
exit $status
