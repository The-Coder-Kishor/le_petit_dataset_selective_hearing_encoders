#!/usr/bin/env bash
set -euo pipefail

echo "[run_recursive_retrieval_uv] Setting up .venv_uv and running recursive evaluator"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv_uv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtualenv at $VENV_DIR"
  python3 -m venv "$VENV_DIR"
fi

echo "Activating virtualenv"
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

echo "Upgrading pip and essential build tools"
pip install --upgrade pip setuptools wheel

REQ_FILE="$REPO_ROOT/qwen_llama_training/requirements.txt"
if [ -f "$REQ_FILE" ]; then
  echo "Installing requirements from $REQ_FILE"
  pip install -r "$REQ_FILE" || echo "Warning: pip install -r requirements failed; continuing"
else
  echo "No requirements.txt found at $REQ_FILE; installing minimal packages"
  pip install --upgrade transformers accelerate
fi

echo "Running recursive evaluator script"
python "$REPO_ROOT/qwen_embedding_top_k_ret_single/run_recursive_retrieval.py" --weights_root "$REPO_ROOT/qwen_llama_weights/qwen_llama_weights" "$@"

echo "Done. Outputs will be written into each checkpoint directory."
