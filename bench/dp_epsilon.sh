#!/usr/bin/env bash
# M4 — LiRA AUC/TPR and utility vs ε: v6 with correct DP-SGD and leave-one-out LiRA.
# Consecutive reps use different seeds. EVAL=1 applies to utility, not to training-time measurement.
#
# NOISES lists noise multipliers σ. The token "none" is a non-DP reference (--dp 0) trained with
# BASELINE_LR (the v0 learning rate); σ=0 is DP-SGD with clipping only (ε=∞).
# DP runs use LR: clipping bounds every per-sample gradient by C, so the mean clipped gradient is
# much smaller than the plain one and lr=0.05 leaves the models at loss ≈ ln(100) (no learning).
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=${BIN:-build/v6}
MODELS=${MODELS:-32}
EPOCHS=${EPOCHS:-30}
POOL=${POOL:-20000}
TEST=${TEST:-2000}
BATCH=${BATCH:-128}
PROBE=${PROBE:-2000}
REPS=${REPS:-10}
SEED=${SEED:-42}
NOISES=${NOISES:-"none 0 0.25 0.5 1.0 2.0"}
CLIP=${CLIP:-1.0}
LR=${LR:-1.0}
BASELINE_LR=${BASELINE_LR:-0.05}
STREAMS=${STREAMS:-1}
EVAL=${EVAL:-1}
OUT=${OUT:-results/m4_lira_dp_raw.csv}

mkdir -p "$(dirname "$OUT")"
TMP_OUT=$(mktemp "${OUT}.tmp.XXXXXX")
trap 'rm -f "$TMP_OUT"' EXIT
echo "dp,noise,lr,epsilon,models,pool,test,epochs,batch,probe,streams,rep,seed,loss_mean,train_acc_mean,test_acc_mean,auc,tpr" > "$TMP_OUT"

"$BIN" --models 1 --epochs 1 --pool 200 --test 50 --batch "$BATCH" --eval 0 \
  --streams "$STREAMS" > /dev/null

for sigma in $NOISES; do
  if [[ "$sigma" == none ]]; then
    dp=0 noise=0 lr=$BASELINE_LR
    dp_args=(--dp 0)
  else
    dp=1 noise=$sigma lr=$LR
    dp_args=(--dp 1 --noise "$noise" --clip "$CLIP")
  fi
  for rep in $(seq 1 "$REPS"); do
    seed=$((SEED + rep - 1))
    out=$("$BIN" --models "$MODELS" --gpu-models "$MODELS" --epochs "$EPOCHS" \
          --pool "$POOL" --test "$TEST" --batch "$BATCH" --lr "$lr" --eval "$EVAL" \
          "${dp_args[@]}" --lira 1 --probe "$PROBE" \
          --streams "$STREAMS" --seed "$seed" 2>/dev/null)
    if ((dp)); then
      # σ=0 prints "epsilon=inf (no noise)", so letters are part of the value.
      eps=$(echo "$out" | grep -o 'epsilon=[0-9.a-z]*' | head -1 | cut -d= -f2)
    else
      eps=inf
    fi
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
    echo "$dp,$noise,$lr,$eps,$MODELS,$POOL,$TEST,$EPOCHS,$BATCH,$PROBE,$STREAMS,$rep,$seed,$loss_mean,$train_acc_mean,$test_acc_mean,$auc,$tpr" \
      | tee -a "$TMP_OUT"
  done
done
mv "$TMP_OUT" "$OUT"
trap - EXIT
echo "Saved $OUT"
