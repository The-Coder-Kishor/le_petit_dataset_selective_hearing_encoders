#!/bin/bash
# ============================================================
# B2 Run Script — LLaDA on a subject subset
#
# Same as `run_b2_pipeline_llada_only.sh`, but you can restrict the run
# to a subset of subjects to speed up epochs / debugging.
#
# Usage:
#   SUBJECTS="sub-01 sub-02 sub-03" bash run_b2_pipeline_llada_subset.sh
#
# Or put one subject per line (comments allowed with #):
#   SUBJECTS_FILE=subjects_small.txt bash run_b2_pipeline_llada_subset.sh
#
# If neither SUBJECTS nor SUBJECTS_FILE is set, it falls back to scanning
# `preprocessed_data/sub-*/` like the full pipeline.
#
# Common overrides:
#   GPU_LLADA=0 RESUME=1 bash run_b2_pipeline_llada_subset.sh
#   SKIP_STEP1=0 SKIP_STEP2=0 bash run_b2_pipeline_llada_subset.sh
#   MAX_SEQ_LEN=192 bash run_b2_pipeline_llada_subset.sh
#   EARLY_STOPPING_PATIENCE=5 bash run_b2_pipeline_llada_subset.sh
# ============================================================

set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PYTHON_BIN=${PYTHON_BIN:-python3}

GPU_LLADA=${GPU_LLADA:-${GPU0:-"3,4,5,6,7"}}
echo "Using GPU(s): $GPU_LLADA (LLaDA)"

# Ensure all child processes see the selected GPUs by default.
# You can override per-call by prefixing `CUDA_VISIBLE_DEVICES=...`.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$GPU_LLADA}"

DATASET_ROOT="./le_petit_dataset/ds005345-download"
PREPROCESSED="preprocessed_data"
FEATURES="features"
ALIGNED="aligned"
CKPTS="checkpoints"
LOGS="logs"

EEG_DIM=128
LAYERS="8 16 24"

RESUME=${RESUME:-1}
SKIP_STEP1=${SKIP_STEP1:-1}
SKIP_STEP2=${SKIP_STEP2:-0}

ENABLE_IT=${ENABLE_IT:-0}
ENABLE_LORA=${ENABLE_LORA:-1}

# --- choose subset here (edit if you want) ---
# Default: subjects 1..10
SUBJECTS=${SUBJECTS:-"sub-01 sub-02 sub-04 sub-05 sub-06 sub-07 sub-08 sub-09 sub-10"}
# Alternative: put one subject per line (comments with # ok)
# SUBJECTS_FILE=${SUBJECTS_FILE:-"subjects_small.txt"}
# --------------------------------------------

# Allow pipeline-level overrides without editing the script.
MAX_SEQ_LEN=${MAX_SEQ_LEN:-192}
SI_BATCH_SIZE=${SI_BATCH_SIZE:-1}
SI_ACCUM=${SI_ACCUM:-32}
IT_BATCH_SIZE=${IT_BATCH_SIZE:-1}
IT_ACCUM=${IT_ACCUM:-32}
IT_MAX_SEQ_LEN=${IT_MAX_SEQ_LEN:-128}
NUM_WORKERS=${NUM_WORKERS:-0}
EARLY_STOPPING_PATIENCE=${EARLY_STOPPING_PATIENCE:-3}

mkdir -p "$LOGS"

LLADA_NAME="GSAI-ML/LLaDA-8B-Base"
LLADA_TAG="llada_8b"
LLADA_DIM=4096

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

read_subjects_file() {
  local path="$1"
  if [ ! -f "$path" ]; then
    echo "[ERROR] SUBJECTS_FILE not found: $path"
    exit 1
  fi
  # Strip comments + blank lines; join into space-separated list.
  awk '{ sub(/#.*/, ""); gsub(/^[ \t]+|[ \t]+$/, ""); if (length($0)>0) print $0 }' "$path" | xargs
}

validate_subjects() {
  local subs="$1"
  local out=""
  for sub in $subs; do
    if [ ! -d "$PREPROCESSED/$sub" ]; then
      echo "  [SKIP] $sub (missing folder: $PREPROCESSED/$sub)"
      continue
    fi
    if find "$PREPROCESSED/$sub" -maxdepth 4 -type f -name "*.fif" | grep -q .; then
      out="$out $sub"
    else
      echo "  [SKIP] $sub (no .fif files under $PREPROCESSED/$sub)"
    fi
  done
  echo "$out" | xargs
}

echo "Selecting subjects ..."
VALID_SUBJECTS=""
if [ -n "${SUBJECTS_FILE:-}" ]; then
  RAW_SUBJECTS="$(read_subjects_file "$SUBJECTS_FILE")"
  VALID_SUBJECTS="$(validate_subjects "$RAW_SUBJECTS")"
elif [ -n "${SUBJECTS:-}" ]; then
  VALID_SUBJECTS="$(validate_subjects "$SUBJECTS")"
else
  echo "No SUBJECTS/SUBJECTS_FILE provided; scanning $PREPROCESSED ..."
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
fi

COUNT=$(echo "$VALID_SUBJECTS" | wc -w | xargs)
echo "Valid subjects ($COUNT): $VALID_SUBJECTS"
[ "$COUNT" -eq 0 ] && echo "[ERROR] No valid subjects selected." && exit 1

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
    echo "Step 1 already complete for selected subjects. Skipping."
  else
    "$PYTHON_BIN" b2_eeg_feature_extractor.py \
      --input_dir  "$PREPROCESSED" \
      --output_dir "$FEATURES" \
      --subjects   $VALID_SUBJECTS \
      2>&1 | tee "$LOGS/step1_features_llada_subset.log"
  fi
  echo "Step 1 complete."
fi

echo ""
echo "=== STEP 2: Transcript alignment (LLaDA) ==="
if [ "$SKIP_STEP2" = "1" ]; then
  echo "Step 2 forced skip (SKIP_STEP2=1)."
else
  if [ "$RESUME" = "1" ] && is_align_done "$LLADA_TAG"; then
    echo "  [SKIP] LLaDA alignment already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_LLADA "$PYTHON_BIN" b2_transcript_aligner.py \
      --features_dir "$FEATURES" --transcript_dir "$DATASET_ROOT/annotation" \
      --model_name "$LLADA_NAME" --model_tag "$LLADA_TAG" \
      --output_dir "$ALIGNED/$LLADA_TAG" --layers $LAYERS \
      --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG \
      --prefer_8bit --embed_batch_size 1 2>&1 | tee "$LOGS/align_llada_subset.log"
  fi
  echo "Step 2 complete."
fi

echo ""
echo "Backfilling missing segments.json (no LLM re-alignment) ..."
"$PYTHON_BIN" b2_backfill_segments.py \
  --aligned_dir "$ALIGNED/$LLADA_TAG" \
  --model_tag "$LLADA_TAG" \
  --transcript_dir "$DATASET_ROOT/annotation" \
  --subjects $VALID_SUBJECTS \
  --task_map task_map.json 2>&1 | tee "$LOGS/backfill_segments_llada_subset.log"

# Verify aligned data exists before proceeding to training
if ! is_align_done "$LLADA_TAG"; then
  echo "[ERROR] Alignment verification failed. Check $ALIGNED/$LLADA_TAG for missing files."
  exit 1
fi

echo ""
echo "=== STEP 3: SI training (LLaDA) ==="
if [ "$RESUME" = "1" ] && is_train_done "SI" "$LLADA_TAG"; then
  echo "  [SKIP] SI $LLADA_TAG already complete."
else
  CUDA_VISIBLE_DEVICES=$GPU_LLADA "$PYTHON_BIN" b2_train_SI.py \
    --aligned_dir "$ALIGNED/$LLADA_TAG" --model_tag "$LLADA_TAG" \
    --model_name "$LLADA_NAME" \
    --eeg_dim "$EEG_DIM" --llm_dim "$LLADA_DIM" \
    --subjects "$VALID_SUBJECTS" \
    --batch_size "$SI_BATCH_SIZE" --grad_accum_steps "$SI_ACCUM" --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
    --early_stopping_patience "$EARLY_STOPPING_PATIENCE" \
    --output_dir "$CKPTS/SI/$LLADA_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/SI_llada_subset.log"
fi
echo "Step 3 complete."

echo ""
echo "=== STEP 4: IT training (LLaDA) ==="
if [ "$ENABLE_IT" != "1" ]; then
  echo "  [SKIP] IT disabled (ENABLE_IT=0)."
elif [ "$RESUME" = "1" ] && is_train_done "IT" "$LLADA_TAG"; then
  echo "  [SKIP] IT $LLADA_TAG already complete."
else
  CUDA_VISIBLE_DEVICES=$GPU_LLADA "$PYTHON_BIN" b2_train_IT.py \
    --aligned_dir "$ALIGNED/$LLADA_TAG" \
    --model_name "$LLADA_NAME" --model_tag "$LLADA_TAG" \
    --eeg_dim "$EEG_DIM" \
    --subjects "$VALID_SUBJECTS" \
    --batch_size "$IT_BATCH_SIZE" --acc_steps "$IT_ACCUM" --max_seq_len "$IT_MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
    --early_stopping_patience "$EARLY_STOPPING_PATIENCE" \
    --use_8bit_adam true \
    --output_dir "$CKPTS/IT/$LLADA_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/IT_llada_subset.log"
fi
echo "Step 4 complete."

echo ""
echo "=== STEP 5: QLoRA training (LLaDA) ==="
if [ "$ENABLE_LORA" != "1" ]; then
  echo "  [SKIP] LoRA disabled (ENABLE_LORA=0)."
elif [ "$RESUME" = "1" ] && is_train_done "LoRA" "$LLADA_TAG"; then
  echo "  [SKIP] LoRA $LLADA_TAG already complete."
else
  CUDA_VISIBLE_DEVICES=$GPU_LLADA "$PYTHON_BIN" b2_train_LoRA.py \
    --aligned_dir "$ALIGNED/$LLADA_TAG" \
    --model_name "$LLADA_NAME" --model_tag "$LLADA_TAG" \
    --eeg_dim "$EEG_DIM" \
    --subjects "$VALID_SUBJECTS" \
    --lora_rank 16 --use_qlora true \
    --batch_size 2 --acc_steps 16 --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
    --early_stopping_patience "$EARLY_STOPPING_PATIENCE" \
    --output_dir "$CKPTS/LoRA/$LLADA_TAG" $TRAIN_RESUME_ARG 2>&1 | tee "$LOGS/LoRA_llada_subset.log"
fi
echo "Step 5 complete."

echo ""
echo "================================================"
echo " ALL DONE (LLaDA subset)"
echo " Subjects : $VALID_SUBJECTS"
echo " Logs     : $LOGS/"
echo "================================================"

