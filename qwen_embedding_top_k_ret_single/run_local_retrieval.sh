#!/bin/bash
# Local Qwen Text Retrieval Runner (Bash)
#
# Runs the local retrieval evaluation against the best_model.pt checkpoint.
# First run caches the Qwen model (~3.4GB download, takes 5-15 min).
#
# Usage:
#   bash run_local_retrieval.sh
#
# Or with overrides:
#   N_SAMPLES=200 BATCH_SIZE=8 bash run_local_retrieval.sh

set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
N_SAMPLES=${N_SAMPLES:-100}
BATCH_SIZE=${BATCH_SIZE:-16}
EMBED_BATCH_SIZE=${EMBED_BATCH_SIZE:-16}
OUTPUT_DIR=${OUTPUT_DIR:-./local_retrieval_output}

echo "[INFO] Using Python: $PYTHON_BIN"
"$PYTHON_BIN" --version

echo ""
echo "[STEP 1/2] Pre-caching Qwen model (first time only)..."
echo "[INFO] This will download ~3.4GB and take 5-15 minutes."
echo "[INFO] Press Ctrl+C to cancel and retry later."
echo ""

if ! "$PYTHON_BIN" cache_model.py; then
    echo "[INFO] Model caching failed or was cancelled."
    exit 1
fi

echo ""
echo "[STEP 2/2] Running local Qwen text retrieval evaluation..."
echo ""

"$PYTHON_BIN" run_local_retrieval.py \
    --checkpoint_file ./best_model.pt \
    --model_name Qwen/Qwen3-1.7B \
    --output_dir "$OUTPUT_DIR" \
    --n_samples "$N_SAMPLES" \
    --batch_size "$BATCH_SIZE" \
    --embed_batch_size "$EMBED_BATCH_SIZE"

echo ""
echo "[SUCCESS] Evaluation complete. Check $OUTPUT_DIR/"
