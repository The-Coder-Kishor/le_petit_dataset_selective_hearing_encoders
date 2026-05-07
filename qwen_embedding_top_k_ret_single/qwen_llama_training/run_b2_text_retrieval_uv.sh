#!/usr/bin/env bash
# ============================================================
# B2 Text Retrieval Runner with uv bootstrap
# ============================================================
# Bootstraps uv if needed, creates an isolated environment, installs the
# project requirements, and runs Qwen-based text retrieval evaluation for the
# three decoding strategies:
#   - SI
#   - IT
#   - LoRA
#
# Usage:
#   bash run_b2_text_retrieval_uv.sh
#
# Common overrides:
#   CHECKPOINTS_ROOT=checkpoints ALIGNED_ROOT=aligned bash run_b2_text_retrieval_uv.sh
#   STRATEGIES="SI IT" SPLIT=test LIMIT=200 bash run_b2_text_retrieval_uv.sh
#   MODEL_NAME="Qwen/Qwen3-1.7B" CHECKPOINT_TAG=qwen3_1.7b bash run_b2_text_retrieval_uv.sh
# ============================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=${VENV_DIR:-"$REPO_ROOT/.venv"}
CHECKPOINTS_ROOT=${CHECKPOINTS_ROOT:-"$REPO_ROOT/checkpoints"}
ALIGNED_ROOT=${ALIGNED_ROOT:-"$REPO_ROOT/aligned"}
STRATEGIES=${STRATEGIES:-"SI IT LoRA"}
SPLIT=${SPLIT:-test}
LIMIT=${LIMIT:-0}

MODEL_NAME=${MODEL_NAME:-"Qwen/Qwen3-1.7B"}
CHECKPOINT_TAG=${CHECKPOINT_TAG:-qwen3_1.7b}

EEG_DIM=${EEG_DIM:-128}
HIDDEN_DIM=${HIDDEN_DIM:-512}
PROJ_LAYERS=${PROJ_LAYERS:-3}
PREFIX_LEN=${PREFIX_LEN:-8}
LAYER_IDX=${LAYER_IDX:--1}

BATCH_SIZE=${BATCH_SIZE:-16}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-64}
NUM_BEAMS=${NUM_BEAMS:-1}
DO_SAMPLE=${DO_SAMPLE:-0}
TEMPERATURE=${TEMPERATURE:-0.8}
TOP_P=${TOP_P:-0.95}

EMBED_BATCH_SIZE=${EMBED_BATCH_SIZE:-16}
EMBED_MAX_LENGTH=${EMBED_MAX_LENGTH:-256}

LORA_RANK=${LORA_RANK:-16}
TARGET_MODULES=${TARGET_MODULES:-"q_proj,k_proj,v_proj,o_proj"}

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    return 0
  fi

  echo "[INFO] uv not found; installing via astral bootstrap script..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "[ERROR] Neither curl nor wget is available to install uv."
    exit 1
  fi

  export PATH="$HOME/.local/bin:$PATH"
  if ! command -v uv >/dev/null 2>&1; then
    echo "[ERROR] uv installation did not complete successfully."
    exit 1
  fi
}

resolve_python() {
  if [ -x "$VENV_DIR/bin/python" ]; then
    echo "$VENV_DIR/bin/python"
    return 0
  fi
  if [ -x "$VENV_DIR/Scripts/python.exe" ]; then
    echo "$VENV_DIR/Scripts/python.exe"
    return 0
  fi
  echo ""
}

ensure_uv

echo "[INFO] Creating uv environment at $VENV_DIR"
uv venv "$VENV_DIR"

PYTHON_BIN="$(resolve_python)"
if [ -z "$PYTHON_BIN" ]; then
  echo "[ERROR] Could not find python inside $VENV_DIR after uv venv."
  exit 1
fi

echo "[INFO] Installing dependencies into $PYTHON_BIN"
uv pip install --python "$PYTHON_BIN" -r "$SCRIPT_DIR/requirements.txt"

run_one() {
  local strategy="$1"
  local ckpt_dir="$CHECKPOINTS_ROOT/$strategy/$CHECKPOINT_TAG"

  if [ ! -d "$ckpt_dir" ]; then
    echo "[SKIP] Missing checkpoint directory: $ckpt_dir"
    return 0
  fi

  if [ ! -f "$ckpt_dir/history.json" ]; then
    echo "[SKIP] Missing history.json: $ckpt_dir"
    return 0
  fi

  echo "[RUN] $strategy / $CHECKPOINT_TAG"
  "$PYTHON_BIN" "$SCRIPT_DIR/b2_text_retrieval_evaluate.py" \
    --strategy "$strategy" \
    --checkpoint_dir "$ckpt_dir" \
    --aligned_dir "$ALIGNED_ROOT/$CHECKPOINT_TAG" \
    --model_name "$MODEL_NAME" \
    --eeg_dim "$EEG_DIM" \
    --hidden_dim "$HIDDEN_DIM" \
    --proj_layers "$PROJ_LAYERS" \
    --prefix_len "$PREFIX_LEN" \
    --layer_idx "$LAYER_IDX" \
    --batch_size "$BATCH_SIZE" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --num_beams "$NUM_BEAMS" \
    --do_sample "$DO_SAMPLE" \
    --temperature "$TEMPERATURE" \
    --top_p "$TOP_P" \
    --limit "$LIMIT" \
    --embed_batch_size "$EMBED_BATCH_SIZE" \
    --embed_max_length "$EMBED_MAX_LENGTH" \
    --lora_rank "$LORA_RANK" \
    --target_modules "$TARGET_MODULES"
}

for strategy in $STRATEGIES; do
  run_one "$strategy"
done

SUMMARY_JSON="$CHECKPOINTS_ROOT/text_retrieval_summary_${SPLIT}.json"

"$PYTHON_BIN" - "$CHECKPOINTS_ROOT" "$STRATEGIES" "$SPLIT" "$SUMMARY_JSON" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
strategies = sys.argv[2].split()
split = sys.argv[3]
summary_path = Path(sys.argv[4])

rows = []
for strategy in strategies:
    strategy_dir = root / strategy
    if not strategy_dir.exists():
        continue
    for ckpt_dir in strategy_dir.iterdir():
        if not ckpt_dir.is_dir():
            continue
        out_file = ckpt_dir / f"text_retrieval_eval_{split}.json"
        if not out_file.exists():
            continue
        with open(out_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows.append({
            "strategy": payload.get("strategy"),
            "checkpoint_dir": payload.get("checkpoint_dir"),
            "n": payload.get("n"),
            **{f"text_{k}": v for k, v in (payload.get("text_metrics", {}) or {}).items()},
            **{f"retrieval_{k}": v for k, v in (payload.get("retrieval_metrics", {}) or {}).items()},
        })

summary_path.parent.mkdir(parents=True, exist_ok=True)
summary_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"Saved → {summary_path}")
PY
