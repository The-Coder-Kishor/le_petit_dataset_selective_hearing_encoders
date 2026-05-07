#!/usr/bin/env bash
# ============================================================
# B2 Full Evaluation Runner
# ============================================================
# Runs the decoder-aware evaluator over all discovered checkpoint directories
# under checkpoints/<strategy>/<model_tag> and writes a combined summary.
#
# Usage:
#   bash run_b2_full_eval.sh
#
# Optional overrides:
#   PYTHON_BIN=python3 ALIGNED_ROOT=aligned MODEL_NAME_QWEN=Qwen/Qwen3-1.7B bash run_b2_full_eval.sh
#   STRATEGIES="SI IT LoRA" bash run_b2_full_eval.sh
#   SPLIT=test LIMIT=0 bash run_b2_full_eval.sh
#
# Outputs:
#   checkpoints/<strategy>/<model_tag>/full_eval_<split>.json
#   checkpoints/<strategy>/<model_tag>/full_eval_<split>.csv
#   checkpoints/full_eval_summary_<split>.csv
# ============================================================

set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
CHECKPOINTS_ROOT=${CHECKPOINTS_ROOT:-checkpoints}
ALIGNED_ROOT=${ALIGNED_ROOT:-aligned}
SPLIT=${SPLIT:-test}
LIMIT=${LIMIT:-0}

STRATEGIES=${STRATEGIES:-"SI IT LoRA"}

MODEL_NAME_QWEN=${MODEL_NAME_QWEN:-"Qwen/Qwen3-1.7B"}
MODEL_NAME_LLAMA=${MODEL_NAME_LLAMA:-"meta-llama/Llama-3.2-1B"}

model_name_for_tag() {
  case "$1" in
    qwen3_1.7b) echo "$MODEL_NAME_QWEN" ;;
    llama3.2_1b) echo "$MODEL_NAME_LLAMA" ;;
    *) echo "" ;;
  esac
}

OUT_SUMMARY="$CHECKPOINTS_ROOT/full_eval_summary_${SPLIT}.csv"
TMP_SUMMARY="$CHECKPOINTS_ROOT/.full_eval_summary_${SPLIT}.tmp.csv"

mkdir -p "$CHECKPOINTS_ROOT"
: > "$TMP_SUMMARY"

echo "model_tag,strategy,checkpoint_dir,best_epoch,train_loss,val_loss,ppl,rouge1,rouge2,rougeL,rougeLsum,sacrebleu,meteor" >> "$TMP_SUMMARY"

for strategy in $STRATEGIES; do
  strategy_dir="$CHECKPOINTS_ROOT/$strategy"
  if [ ! -d "$strategy_dir" ]; then
    echo "[SKIP] Missing strategy dir: $strategy_dir"
    continue
  fi

  for ckpt_dir in "$strategy_dir"/*; do
    [ -d "$ckpt_dir" ] || continue
    model_tag=$(basename "$ckpt_dir")
    aligned_dir="$ALIGNED_ROOT/$model_tag"

    if [ ! -f "$ckpt_dir/history.json" ]; then
      echo "[SKIP] Missing history.json: $ckpt_dir"
      continue
    fi

    model_name=$(model_name_for_tag "$model_tag")
    if [ -z "$model_name" ]; then
      echo "[SKIP] No model name mapping for $model_tag"
      continue
    fi

    echo "[RUN] $strategy / $model_tag"
    "$PYTHON_BIN" b2_full_evaluate.py \
      --checkpoint_dir "$ckpt_dir" \
      --aligned_dir "$aligned_dir" \
      --model_name "$model_name" \
      --strategy "$strategy" \
      --split "$SPLIT" \
      --limit "$LIMIT"

    json_file="$ckpt_dir/full_eval_${SPLIT}.json"
    if [ ! -f "$json_file" ]; then
      echo "[WARN] Missing output: $json_file"
      continue
    fi

    "$PYTHON_BIN" - "$json_file" "$model_tag" "$strategy" "$ckpt_dir" >> "$TMP_SUMMARY" <<'PY'
import csv
import json
import sys
from pathlib import Path

json_file = Path(sys.argv[1])
model_tag = sys.argv[2]
strategy = sys.argv[3]
ckpt_dir = sys.argv[4]

with open(json_file, "r", encoding="utf-8") as f:
    payload = json.load(f)

history = payload.get("history", {}) or {}
metrics = payload.get("metrics", {}) or {}

row = {
    "model_tag": model_tag,
    "strategy": strategy,
    "checkpoint_dir": ckpt_dir,
    "best_epoch": history.get("best_epoch", ""),
    "train_loss": history.get("train_loss", ""),
    "val_loss": history.get("val_loss", ""),
    "ppl": history.get("ppl", ""),
    "rouge1": metrics.get("rouge1", ""),
    "rouge2": metrics.get("rouge2", ""),
    "rougeL": metrics.get("rougeL", ""),
    "rougeLsum": metrics.get("rougeLsum", ""),
    "sacrebleu": metrics.get("sacrebleu", ""),
    "meteor": metrics.get("meteor", ""),
}

writer = csv.DictWriter(sys.stdout, fieldnames=list(row.keys()))
writer.writerow(row)
PY
  done
done

"$PYTHON_BIN" - "$TMP_SUMMARY" "$OUT_SUMMARY" <<'PY'
import csv
import sys
from pathlib import Path

tmp_path = Path(sys.argv[1])
out_path = Path(sys.argv[2])

rows = []
with open(tmp_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f)
    rows.extend(reader)

out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Saved → {out_path}")
PY

rm -f "$TMP_SUMMARY"

