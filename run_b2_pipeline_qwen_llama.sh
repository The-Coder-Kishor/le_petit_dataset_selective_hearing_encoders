#!/bin/bash
# ============================================================
# B2 Run Script — Qwen + Llama only
#
# Runs ONLY the Qwen + Llama backbones through:
#   - EEG feature extraction (optional)
#   - Transcript alignment (parallel across 2 GPUs)
#   - Straight Inference (SI) training (parallel across 2 GPUs)
#   - (Optional) IT training
#   - (Optional) LoRA training
#
# Usage:
#   bash run_b2_pipeline_qwen_llama.sh
#
# Override GPU IDs:
#   GPU_QWEN=0 GPU_LLAMA=1 bash run_b2_pipeline_qwen_llama.sh
# ============================================================

set -euo pipefail

# Reduces OOM from fragmentation on smaller GPUs (safe to override).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN=${PYTHON_BIN:-python3}

GPU_QWEN=${GPU_QWEN:-${GPU0:-0}}
GPU_LLAMA=${GPU_LLAMA:-${GPU1:-1}}
echo "Using GPUs: $GPU_QWEN (Qwen) | $GPU_LLAMA (Llama)"

DATASET_ROOT="./le_petit_dataset/ds005345-download"
PREPROCESSED="preprocessed_data"
FEATURES="features"
ALIGNED="aligned"
CKPTS="checkpoints"
LOGS="logs"

EEG_DIM=128
LAYERS="8 16 24"

RESUME=${RESUME:-1}
SKIP_STEP1=${SKIP_STEP1:-1}   # features
SKIP_STEP2=${SKIP_STEP2:-1}   # alignment

ENABLE_IT=${ENABLE_IT:-0}
ENABLE_LORA=${ENABLE_LORA:-0}

mkdir -p "$LOGS"

QWEN_NAME="Qwen/Qwen3-1.7B";          QWEN_TAG="qwen3_1.7b";   QWEN_DIM=2048
LLAMA_NAME="meta-llama/Llama-3.2-1B"; LLAMA_TAG="llama3.2_1b"; LLAMA_DIM=2048

echo "Models:"
echo "  Qwen : $QWEN_NAME  (tag=$QWEN_TAG)"
echo "  Llama: $LLAMA_NAME (tag=$LLAMA_TAG)"

TRAIN_RESUME_ARG=""
if [ "$RESUME" = "1" ]; then
  echo "Resume mode: ON"
  TRAIN_RESUME_ARG="--resume_from latest"
else
  echo "Resume mode: OFF"
fi

ALIGN_RESUME_ARG=""
if [ "$RESUME" = "1" ]; then
  ALIGN_RESUME_ARG="--skip_existing"
fi

is_feature_done() {
  local sub="$1"
  [ -f "$FEATURES/$sub/eeg_embeddings.npy" ] && [ -f "$FEATURES/$sub/window_meta.csv" ]
}

is_align_done() {
  local model_tag="$1"
  for sub in $VALID_SUBJECTS; do
    local out_dir="$ALIGNED/$model_tag/$sub/$model_tag"
    if [ ! -f "$out_dir/llm_embeddings.npy" ] || [ ! -f "$out_dir/labels.npy" ] || [ ! -f "$out_dir/segments.json" ]; then
      return 1
    fi
  done
  return 0
}

is_train_done() {
  local strategy="$1"
  local model_tag="$2"
  local out_dir="$CKPTS/$strategy/$model_tag"
  if [ ! -f "$out_dir/history.json" ]; then
    return 1
  fi
  if [ "$strategy" = "SI" ] || [ "$strategy" = "IT" ]; then
    [ -f "$out_dir/best_model.pt" ]
    return $?
  fi
  if [ "$strategy" = "LoRA" ]; then
    [ -f "$out_dir/best_projector.pt" ] && [ -f "$out_dir/lora_adapter/adapter_config.json" ]
    return $?
  fi
  return 1
}

# ── Find valid subjects (have at least one .fif file) ────────
echo "Scanning for valid subjects in $PREPROCESSED ..."
VALID_SUBJECTS=""
shopt -s nullglob
subject_dirs=("$PREPROCESSED"/sub-*/)
if [ ${#subject_dirs[@]} -eq 0 ]; then
  echo "  [WARN] No subject folders found under $PREPROCESSED"
fi
for sub_dir in "${subject_dirs[@]}"; do
  sub=$(basename "$sub_dir")
  if [ -d "$sub_dir" ] && find "$sub_dir" -maxdepth 4 -type f -name "*.fif" | grep -q .; then
    VALID_SUBJECTS="$VALID_SUBJECTS $sub"
  else
    echo "  [SKIP] $sub (empty or no .fif files)"
  fi
done
shopt -u nullglob
VALID_SUBJECTS=$(echo "$VALID_SUBJECTS" | xargs)
COUNT=$(echo "$VALID_SUBJECTS" | wc -w)
echo "Valid subjects ($COUNT): $VALID_SUBJECTS"
[ "$COUNT" -eq 0 ] && echo "[ERROR] No valid subjects. Check $PREPROCESSED path and .fif placement." && exit 1

# ── STEP 1: EEG feature extraction ───────────────────────────
echo ""
echo "=== STEP 1: EEG feature extraction ==="
if [ "$SKIP_STEP1" = "1" ]; then
  echo "Step 1 forced skip (SKIP_STEP1=1)."
else
  FEATURE_DONE=1
  for sub in $VALID_SUBJECTS; do
    if ! is_feature_done "$sub"; then
      FEATURE_DONE=0
      break
    fi
  done
  if [ "$RESUME" = "1" ] && [ "$FEATURE_DONE" -eq 1 ]; then
    echo "Step 1 already complete for all subjects. Skipping."
  else
    "$PYTHON_BIN" b2_eeg_feature_extractor.py \
      --input_dir  "$PREPROCESSED" \
      --output_dir "$FEATURES" \
      --subjects   $VALID_SUBJECTS \
      2>&1 | tee "$LOGS/step1_features.log"
  fi
  echo "Step 1 complete."
fi

# ── STEP 2: Transcript alignment (Qwen || Llama in parallel) ──
echo ""
echo "=== STEP 2: Transcript alignment ==="
if [ "$SKIP_STEP2" = "1" ]; then
  echo "Step 2 forced skip (SKIP_STEP2=1)."
else
  PID_A_QWEN=""
  PID_A_LLAMA=""

  if [ "$RESUME" = "1" ] && is_align_done "$QWEN_TAG"; then
    echo "  [SKIP] Qwen alignment already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN "$PYTHON_BIN" b2_transcript_aligner.py \
      --features_dir "$FEATURES" --transcript_dir "$DATASET_ROOT/annotation" \
      --model_name "$QWEN_NAME" --model_tag "$QWEN_TAG" \
      --output_dir "$ALIGNED/$QWEN_TAG" --layers $LAYERS \
      --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG 2>&1 | tee "$LOGS/align_qwen.log" &
    PID_A_QWEN=$!
  fi

  if [ "$RESUME" = "1" ] && is_align_done "$LLAMA_TAG"; then
    echo "  [SKIP] Llama alignment already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_transcript_aligner.py \
      --features_dir "$FEATURES" --transcript_dir "$DATASET_ROOT/annotation" \
      --model_name "$LLAMA_NAME" --model_tag "$LLAMA_TAG" \
      --output_dir "$ALIGNED/$LLAMA_TAG" --layers $LAYERS \
      --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG 2>&1 | tee "$LOGS/align_llama.log" &
    PID_A_LLAMA=$!
  fi

  if [ -n "$PID_A_QWEN" ]; then wait $PID_A_QWEN; fi
  if [ -n "$PID_A_LLAMA" ]; then wait $PID_A_LLAMA; fi
  echo "Step 2 complete."
fi

# ── Backfill segments.json (no LLM re-alignment) ──────────────
echo ""
echo "Backfilling missing segments.json (no LLM re-alignment) ..."
"$PYTHON_BIN" b2_backfill_segments.py \
  --aligned_dir "$ALIGNED/$QWEN_TAG" \
  --model_tag "$QWEN_TAG" \
  --transcript_dir "$DATASET_ROOT/annotation" \
  --subjects $VALID_SUBJECTS \
  --task_map task_map.json 2>&1 | tee "$LOGS/backfill_segments_qwen.log"

"$PYTHON_BIN" b2_backfill_segments.py \
  --aligned_dir "$ALIGNED/$LLAMA_TAG" \
  --model_tag "$LLAMA_TAG" \
  --transcript_dir "$DATASET_ROOT/annotation" \
  --subjects $VALID_SUBJECTS \
  --task_map task_map.json 2>&1 | tee "$LOGS/backfill_segments_llama.log"

# ── STEP 3: SI training (parallel) ────────────────────────────
echo ""
echo "=== STEP 3: SI training ==="
PID_SI_QWEN=""
PID_SI_LLAMA=""

if [ "$RESUME" = "1" ] && is_train_done "SI" "$QWEN_TAG"; then
  echo "  [SKIP] SI $QWEN_TAG already complete."
else
  CUDA_VISIBLE_DEVICES=$GPU_QWEN "$PYTHON_BIN" b2_train_SI.py \
    --aligned_dir "$ALIGNED/$QWEN_TAG" --model_tag "$QWEN_TAG" \
    --model_name "$QWEN_NAME" \
    --eeg_dim "$EEG_DIM" --llm_dim "$QWEN_DIM" \
    --batch_size 4 --grad_accum_steps 16 --max_seq_len 256 \
    --output_dir "$CKPTS/SI/$QWEN_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/SI_qwen.log" &
  PID_SI_QWEN=$!
fi

if [ "$RESUME" = "1" ] && is_train_done "SI" "$LLAMA_TAG"; then
  echo "  [SKIP] SI $LLAMA_TAG already complete."
else
  CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_train_SI.py \
    --aligned_dir "$ALIGNED/$LLAMA_TAG" --model_tag "$LLAMA_TAG" \
    --model_name "$LLAMA_NAME" \
    --eeg_dim "$EEG_DIM" --llm_dim "$LLAMA_DIM" \
    --batch_size 4 --grad_accum_steps 16 --max_seq_len 256 \
    --output_dir "$CKPTS/SI/$LLAMA_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/SI_llama.log" &
  PID_SI_LLAMA=$!
fi

if [ -n "$PID_SI_QWEN" ]; then wait $PID_SI_QWEN; fi
if [ -n "$PID_SI_LLAMA" ]; then wait $PID_SI_LLAMA; fi
echo "Step 3 complete."

# ── STEP 4: IT training (optional) ────────────────────────────
echo ""
echo "=== STEP 4: IT training ==="
if [ "$ENABLE_IT" != "1" ]; then
  echo "  [SKIP] IT disabled (ENABLE_IT=0)."
else
  PID_IT_QWEN=""
  PID_IT_LLAMA=""

  if [ "$RESUME" = "1" ] && is_train_done "IT" "$QWEN_TAG"; then
    echo "  [SKIP] IT $QWEN_TAG already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN "$PYTHON_BIN" b2_train_IT.py \
      --aligned_dir "$ALIGNED/$QWEN_TAG" \
      --model_name "$QWEN_NAME" --model_tag "$QWEN_TAG" \
      --eeg_dim "$EEG_DIM" --llm_dim "$QWEN_DIM" \
      --batch_size 2 --acc_steps 16 --max_seq_len 256 \
      --output_dir "$CKPTS/IT/$QWEN_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/IT_qwen.log" &
    PID_IT_QWEN=$!
  fi

  if [ "$RESUME" = "1" ] && is_train_done "IT" "$LLAMA_TAG"; then
    echo "  [SKIP] IT $LLAMA_TAG already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_train_IT.py \
      --aligned_dir "$ALIGNED/$LLAMA_TAG" \
      --model_name "$LLAMA_NAME" --model_tag "$LLAMA_TAG" \
      --eeg_dim "$EEG_DIM" --llm_dim "$LLAMA_DIM" \
      --batch_size 2 --acc_steps 16 --max_seq_len 256 \
      --output_dir "$CKPTS/IT/$LLAMA_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/IT_llama.log" &
    PID_IT_LLAMA=$!
  fi

  if [ -n "$PID_IT_QWEN" ]; then wait $PID_IT_QWEN; fi
  if [ -n "$PID_IT_LLAMA" ]; then wait $PID_IT_LLAMA; fi
  echo "Step 4 complete."
fi

# ── STEP 5: LoRA training (optional) ──────────────────────────
echo ""
echo "=== STEP 5: LoRA training ==="
if [ "$ENABLE_LORA" != "1" ]; then
  echo "  [SKIP] LoRA disabled (ENABLE_LORA=0)."
else
  PID_LR_QWEN=""
  PID_LR_LLAMA=""

  if [ "$RESUME" = "1" ] && is_train_done "LoRA" "$QWEN_TAG"; then
    echo "  [SKIP] LoRA $QWEN_TAG already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN "$PYTHON_BIN" b2_train_LoRA.py \
      --aligned_dir "$ALIGNED/$QWEN_TAG" \
      --model_name "$QWEN_NAME" --model_tag "$QWEN_TAG" \
      --eeg_dim "$EEG_DIM" --llm_dim "$QWEN_DIM" \
      --lora_rank 16 --use_qlora false \
      --batch_size 4 --acc_steps 8 --max_seq_len 256 \
      --output_dir "$CKPTS/LoRA/$QWEN_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/LoRA_qwen.log" &
    PID_LR_QWEN=$!
  fi

  if [ "$RESUME" = "1" ] && is_train_done "LoRA" "$LLAMA_TAG"; then
    echo "  [SKIP] LoRA $LLAMA_TAG already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_train_LoRA.py \
      --aligned_dir "$ALIGNED/$LLAMA_TAG" \
      --model_name "$LLAMA_NAME" --model_tag "$LLAMA_TAG" \
      --eeg_dim "$EEG_DIM" --llm_dim "$LLAMA_DIM" \
      --lora_rank 16 --use_qlora false \
      --batch_size 4 --acc_steps 8 --max_seq_len 256 \
      --output_dir "$CKPTS/LoRA/$LLAMA_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/LoRA_llama.log" &
    PID_LR_LLAMA=$!
  fi

  if [ -n "$PID_LR_QWEN" ]; then wait $PID_LR_QWEN; fi
  if [ -n "$PID_LR_LLAMA" ]; then wait $PID_LR_LLAMA; fi
  echo "Step 5 complete."
fi

echo ""
echo "================================================"
echo " ALL DONE (Qwen + Llama)"
echo " Logs    : $LOGS/"
echo "================================================"

