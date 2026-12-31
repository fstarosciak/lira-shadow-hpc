#!/usr/bin/env bash
# We edit the code on the Mac, and build and run it on the server with the GTX 1070.
# Script: (1) sends the code to the server, (2) runs a command there, (3) pulls results/ back.
#
# Usage:
#   ./remote.sh build                          # cmake + compilation
#   ./remote.sh test                           # build + ctest
#   ./remote.sh ./build/v1 --models 16         # any command in the project directory
#
# HOST is an SSH alias, so no server address lives in the repo. Define it in ~/.ssh/config:
#   Host gpu-server
#     HostName <your GPU machine>
#     User <your user>
# or override per call: HOST=user@machine ./remote.sh test
set -euo pipefail
cd "$(dirname "$0")"

HOST=${HOST:-gpu-server}
DIR=${DIR:-obliczenia_superkomputerowe}
# ClearAllForwardings: skip any LocalForward entries from the SSH config; this script needs none.
SSH="ssh -o ClearAllForwardings=yes"

# Only code goes to the server. build/, results/, and downloaded data live on the server side.
# Deliberately no --delete: a regular build/test does not delete unknown files on the server.
rsync -az -e "$SSH" \
  --exclude build/ --exclude results/ --exclude backups/ --exclude '.DS_Store' \
  --exclude 'data/dataset_purchase*' \
  --exclude '*.nsys-rep' --exclude '*.ncu-rep' --exclude 'perf.data*' \
  ./ "$HOST:$DIR/"

BUILD='cmake -S . -B build && cmake --build build -j'
case "${1:-}" in
  build) CMD="$BUILD" ;;
  test)  CMD="$BUILD && ctest --test-dir build --output-on-failure" ;;
  "")    echo "provide a command, e.g. ./remote.sh test"; exit 1 ;;
  *)     CMD="$*" ;;
esac

# ~/.local/bin: that is where pipx installed cmake; non-interactive ssh does not have it in PATH.
status=0
$SSH "$HOST" "export PATH=\$HOME/.local/bin:\$PATH && cd $DIR && $CMD" || status=$?

if $SSH "$HOST" "test -d $DIR/results"; then
  # Do not overwrite newer local measurements with older files from the server.
  rsync -az --update -e "$SSH" "$HOST:$DIR/results/" results/
fi
exit $status
