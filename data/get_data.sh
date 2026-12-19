#!/usr/bin/env bash
# Downloads Purchase-100 (Shokri et al. 2017) from the privacytrustlab/datasets repo.
# File format: CSV, each row = "label(1..100),600 binary features".
set -euo pipefail
cd "$(dirname "$0")"

URL="https://github.com/privacytrustlab/datasets/raw/master/dataset_purchase.tgz"
if [[ -f dataset_purchase ]]; then
  echo "data/dataset_purchase already exists"
  exit 0
fi
curl -L --fail -o dataset_purchase.tgz "$URL"
tar -xzf dataset_purchase.tgz
rm dataset_purchase.tgz
echo "OK: data/dataset_purchase ($(wc -l < dataset_purchase) rows)"
