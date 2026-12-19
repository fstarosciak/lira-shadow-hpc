#!/usr/bin/env bash
# M4 — LiRA AUC/TPR and utility vs ε: v6 with correct DP-SGD and leave-one-out LiRA.
# Consecutive reps use different seeds. EVAL=1 applies to utility, not to training-time measurement.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v6}
MODELS=${MODELS:-16}
EPOCHS=${EPOCHS:-10}
POOL=${POOL:-4000}
TEST=${TEST:-1000}
BATCH=${BATCH:-128}
PROBE=${PROBE:-1000}
REPS=${REPS:-10}
SEED=${SEED:-42}
NOISES=${NOISES:-"2.0 1.0 0.5 0.25"}
CLIP=${CLIP:-1.0}
STREAMS=${STREAMS:-1}
EVAL=${EVAL:-1}
OUT=${OUT:-results/m4_lira_dp_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "noise,epsilon,models,pool,test,epochs,batch,probe,streams,rep,seed,loss_mean,train_acc_mean,test_acc_mean,auc,tpr" > "$TMP_OUT"

"$BIN" --models 1 --epochs 1 --pool 200 --test 50 --batch "$BATCH" --eval 0 \
  --streams "$STREAMS" > /dev/null

for sigma in $NOISES; do
  for rep in $(seq 1 "$REPS"); do
    seed=$((SEED + rep - 1))
    out=$("$BIN" --models "$MODELS" --gpu-models "$MODELS" --epochs "$EPOCHS" \
          --pool "$POOL" --test "$TEST" --batch "$BATCH" --eval "$EVAL" \
          --dp 1 --noise "$sigma" --clip "$CLIP" --lira 1 --probe "$PROBE" \
          --streams "$STREAMS" --seed "$seed" 2>/dev/null)
    eps=$(echo "$out" | grep -o 'epsilon=[0-9.]*' | head -1 | cut -d= -f2)
    lira=$(echo "$out" | grep 'LiRA:' | tail -1)
    auc=$(echo "$lira" | grep -o 'AUC=[0-9.]*' | cut -d= -f2)
    tpr=$(echo "$lira" | grep -o 'TPR@0.1%FPR=[0-9.]*' | cut -d= -f2)
    utility=$(echo "$out" | awk '/^model / {loss += $4; train += $6; test += $8; n++}
      END {if (n == 0) exit 1; printf "%.6f %.6f %.6f", loss/n, train/n, test/n}')
    read -r loss_mean train_acc_mean test_acc_mean <<< "$utility"
    if [[ -z "$eps" || -z "$auc" || -z "$tpr" ]]; then
      echo "Incomplete v6 result for sigma=$sigma rep=$rep" >&2
      exit 1
    fi
    echo "$sigma,$eps,$MODELS,$POOL,$TEST,$EPOCHS,$BATCH,$PROBE,$STREAMS,$rep,$seed,$loss_mean,$train_acc_mean,$test_acc_mean,$auc,$tpr" \
      | tee -a "$TMP_OUT"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Saved $OUT"
