#!/usr/bin/env bash
# Pobiera Purchase-100 (Shokri i in. 2017) w wersji z repo privacytrustlab/datasets.
# Format pliku: CSV, każdy wiersz = "etykieta(1..100),600 cech binarnych".
set -euo pipefail
cd "$(dirname "$0")"

URL="https://github.com/privacytrustlab/datasets/raw/master/dataset_purchase.tgz"
if [[ -f dataset_purchase ]]; then
  echo "data/dataset_purchase już istnieje"
  exit 0
fi
curl -L --fail -o dataset_purchase.tgz "$URL"
tar -xzf dataset_purchase.tgz
rm dataset_purchase.tgz
echo "OK: data/dataset_purchase ($(wc -l < dataset_purchase) wierszy)"
