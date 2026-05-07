#!/usr/bin/env bash
set -euo pipefail

echo "[run_recursive_retrieval_lora_multigpu_uv] Setting up .venv_uv and running recursive LoRA evaluator"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$REPO_ROOT/.venv_uv"

PYTHON_BIN="${PYTHON_BIN:-python3}"

# Mirror the LLaDA training pipeline defaults so the recursive eval uses the
# same model family/configuration as the checkpoints on disk.
LLADA_NAME="${LLADA_NAME:-GSAI-ML/LLaDA-8B-Base}"
LLADA_TAG="${LLADA_TAG:-llada_8b}"
LLADA_DIM="${LLADA_DIM:-4096}"
GPU_LLADA="${GPU_LLADA:-${GPU0:-3,4,5,6,7}}"

echo "Using GPU(s): ${CUDA_VISIBLE_DEVICES:-$GPU_LLADA} (LLaDA/eval)"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_LLADA}"


echo "Running recursive LoRA multi-GPU evaluator script"
EFFECTIVE_MODEL_NAME="${MODEL_NAME_OVERRIDE:-$LLADA_NAME}"
CMD=("$PYTHON_BIN" "$REPO_ROOT/qwen_embedding_top_k_ret_single/run_recursive_retrieval_lora_multigpu.py" --weights_root "$REPO_ROOT/qwen_llama_weights" --model_name "$EFFECTIVE_MODEL_NAME")

CMD+=("$@")
"${CMD[@]}"

echo "Done. Outputs will be written into each checkpoint directory."
