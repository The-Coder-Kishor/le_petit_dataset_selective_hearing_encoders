#!/bin/bash
# ============================================================
# B2 Run Script — Qwen + Llama on a subject subset
#
# Same as `run_b2_pipeline_qwen_llama.sh`, but you can restrict the run
# to a subset of subjects to speed up epochs / debugging.
#
# Usage:
#   SUBJECTS="sub-01 sub-02 sub-03" bash run_b2_pipeline_qwen_llama_subset.sh
#
# Or put one subject per line (comments allowed with #):
#   SUBJECTS_FILE=subjects_small.txt bash run_b2_pipeline_qwen_llama_subset.sh
#
# If neither SUBJECTS nor SUBJECTS_FILE is set, it falls back to scanning
# `preprocessed_data/sub-*/` like the full pipeline.
#
# Common overrides:
#   GPU_QWEN=0 GPU_LLAMA=1 RESUME=1 bash run_b2_pipeline_qwen_llama_subset.sh
#   SKIP_STEP1=0 SKIP_STEP2=0 bash run_b2_pipeline_qwen_llama_subset.sh
#   MAX_SEQ_LEN=128 bash run_b2_pipeline_qwen_llama_subset.sh
# ============================================================

set -euo pipefail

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
SKIP_STEP1=${SKIP_STEP1:-1}
SKIP_STEP2=${SKIP_STEP2:-1}

ENABLE_IT=${ENABLE_IT:-1}
ENABLE_LORA=${ENABLE_LORA:-1}
EARLY_STOPPING=${EARLY_STOPPING:-1}
EARLY_STOP_PATIENCE=${EARLY_STOP_PATIENCE:-3}
EARLY_STOP_MIN_DELTA=${EARLY_STOP_MIN_DELTA:-0.0}

# --- choose subset here (edit if you want) ---
# Default: subjects 1..10
SUBJECTS=${SUBJECTS:-"sub-01 sub-02 sub-04 sub-05 sub-06 sub-07 sub-08 sub-09 sub-10"}
# Alternative: put one subject per line (comments with # ok)
# SUBJECTS_FILE=${SUBJECTS_FILE:-"subjects_small.txt"}
# --------------------------------------------

# Allow pipeline-level overrides without editing the script.
MAX_SEQ_LEN=${MAX_SEQ_LEN:-256}
SI_BATCH_SIZE=${SI_BATCH_SIZE:-4}
SI_ACCUM=${SI_ACCUM:-16}
NUM_WORKERS=${NUM_WORKERS:-2}

mkdir -p "$LOGS"

QWEN_NAME="Qwen/Qwen3-1.7B";          QWEN_TAG="qwen3_1.7b";   QWEN_DIM=2048
LLAMA_NAME="meta-llama/Llama-3.2-1B"; LLAMA_TAG="llama3.2_1b"; LLAMA_DIM=2048

TRAIN_RESUME_ARG=""
if [ "$RESUME" = "1" ]; then
  echo "Resume mode: ON"
  TRAIN_RESUME_ARG="--resume_from latest"
else
  echo "Resume mode: OFF"
fi

EARLY_STOP_ARGS=""
if [ "$EARLY_STOPPING" = "1" ]; then
  echo "Early stopping: ON (patience=$EARLY_STOP_PATIENCE, min_delta=$EARLY_STOP_MIN_DELTA)"
  EARLY_STOP_ARGS="--early_stop_patience $EARLY_STOP_PATIENCE --early_stop_min_delta $EARLY_STOP_MIN_DELTA"
else
  echo "Early stopping: OFF"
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
      2>&1 | tee "$LOGS/step1_features_subset.log"
  fi
  echo "Step 1 complete."
fi

echo ""
echo "=== STEP 2: Transcript alignment ==="
if [ "$SKIP_STEP2" = "1" ]; then
  echo "Step 2 forced skip (SKIP_STEP2=1)."
else
  PID_A_QWEN=""
  PID_A_LLAMA=""

  if [ "$RESUME" = "1" ] && is_align_done "$QWEN_TAG"; then
    echo "  [SKIP] Qwen alignment already complete (selected subjects)."
  else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN "$PYTHON_BIN" b2_transcript_aligner.py \
      --features_dir "$FEATURES" --transcript_dir "$DATASET_ROOT/annotation" \
      --model_name "$QWEN_NAME" --model_tag "$QWEN_TAG" \
      --output_dir "$ALIGNED/$QWEN_TAG" --layers $LAYERS \
      --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG 2>&1 | tee "$LOGS/align_qwen_subset.log" &
    PID_A_QWEN=$!
  fi

  if [ "$RESUME" = "1" ] && is_align_done "$LLAMA_TAG"; then
    echo "  [SKIP] Llama alignment already complete (selected subjects)."
  else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_transcript_aligner.py \
      --features_dir "$FEATURES" --transcript_dir "$DATASET_ROOT/annotation" \
      --model_name "$LLAMA_NAME" --model_tag "$LLAMA_TAG" \
      --output_dir "$ALIGNED/$LLAMA_TAG" --layers $LAYERS \
      --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG 2>&1 | tee "$LOGS/align_llama_subset.log" &
    PID_A_LLAMA=$!
  fi

  if [ -n "$PID_A_QWEN" ]; then wait $PID_A_QWEN; fi
  if [ -n "$PID_A_LLAMA" ]; then wait $PID_A_LLAMA; fi
  echo "Step 2 complete."
fi

echo ""
echo "Backfilling missing segments.json (no LLM re-alignment) ..."
"$PYTHON_BIN" b2_backfill_segments.py \
  --aligned_dir "$ALIGNED/$QWEN_TAG" \
  --model_tag "$QWEN_TAG" \
  --transcript_dir "$DATASET_ROOT/annotation" \
  --subjects $VALID_SUBJECTS \
  --task_map task_map.json 2>&1 | tee "$LOGS/backfill_segments_qwen_subset.log"

"$PYTHON_BIN" b2_backfill_segments.py \
  --aligned_dir "$ALIGNED/$LLAMA_TAG" \
  --model_tag "$LLAMA_TAG" \
  --transcript_dir "$DATASET_ROOT/annotation" \
  --subjects $VALID_SUBJECTS \
  --task_map task_map.json 2>&1 | tee "$LOGS/backfill_segments_llama_subset.log"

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
    --subjects "$VALID_SUBJECTS" \
    --batch_size "$SI_BATCH_SIZE" --grad_accum_steps "$SI_ACCUM" --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
    --output_dir "$CKPTS/SI/$QWEN_TAG" $TRAIN_RESUME_ARG $EARLY_STOP_ARGS 2>&1 | tee "$LOGS/SI_qwen_subset.log" &
  PID_SI_QWEN=$!
fi

if [ "$RESUME" = "1" ] && is_train_done "SI" "$LLAMA_TAG"; then
  echo "  [SKIP] SI $LLAMA_TAG already complete."
else
  CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_train_SI.py \
    --aligned_dir "$ALIGNED/$LLAMA_TAG" --model_tag "$LLAMA_TAG" \
    --model_name "$LLAMA_NAME" \
    --eeg_dim "$EEG_DIM" --llm_dim "$LLAMA_DIM" \
    --subjects "$VALID_SUBJECTS" \
    --batch_size "$SI_BATCH_SIZE" --grad_accum_steps "$SI_ACCUM" --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
    --output_dir "$CKPTS/SI/$LLAMA_TAG" $TRAIN_RESUME_ARG $EARLY_STOP_ARGS 2>&1 | tee "$LOGS/SI_llama_subset.log" &
  PID_SI_LLAMA=$!
fi

if [ -n "$PID_SI_QWEN" ]; then wait $PID_SI_QWEN; fi
if [ -n "$PID_SI_LLAMA" ]; then wait $PID_SI_LLAMA; fi
echo "Step 3 complete."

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
      --eeg_dim "$EEG_DIM" \
      --subjects "$VALID_SUBJECTS" \
      --batch_size 1 --acc_steps 32 --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
      --optimizer adamw8bit \
      --output_dir "$CKPTS/IT/$QWEN_TAG" $TRAIN_RESUME_ARG $EARLY_STOP_ARGS 2>&1 | tee "$LOGS/IT_qwen_subset.log" &
    PID_IT_QWEN=$!
  fi

  if [ "$RESUME" = "1" ] && is_train_done "IT" "$LLAMA_TAG"; then
    echo "  [SKIP] IT $LLAMA_TAG already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_train_IT.py \
      --aligned_dir "$ALIGNED/$LLAMA_TAG" \
      --model_name "$LLAMA_NAME" --model_tag "$LLAMA_TAG" \
      --eeg_dim "$EEG_DIM" \
      --subjects "$VALID_SUBJECTS" \
      --batch_size 1 --acc_steps 32 --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
      --optimizer adamw8bit \
      --output_dir "$CKPTS/IT/$LLAMA_TAG" $TRAIN_RESUME_ARG $EARLY_STOP_ARGS 2>&1 | tee "$LOGS/IT_llama_subset.log" &
    PID_IT_LLAMA=$!
  fi

  if [ -n "$PID_IT_QWEN" ]; then wait $PID_IT_QWEN; fi
  if [ -n "$PID_IT_LLAMA" ]; then wait $PID_IT_LLAMA; fi
  echo "Step 4 complete."
fi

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
      --eeg_dim "$EEG_DIM" \
      --subjects "$VALID_SUBJECTS" \
      --lora_rank 16 --use_qlora false \
      --batch_size 4 --acc_steps 8 --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
      --output_dir "$CKPTS/LoRA/$QWEN_TAG" $TRAIN_RESUME_ARG $EARLY_STOP_ARGS 2>&1 | tee "$LOGS/LoRA_qwen_subset.log" &
    PID_LR_QWEN=$!
  fi

  if [ "$RESUME" = "1" ] && is_train_done "LoRA" "$LLAMA_TAG"; then
    echo "  [SKIP] LoRA $LLAMA_TAG already complete."
  else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA "$PYTHON_BIN" b2_train_LoRA.py \
      --aligned_dir "$ALIGNED/$LLAMA_TAG" \
      --model_name "$LLAMA_NAME" --model_tag "$LLAMA_TAG" \
      --eeg_dim "$EEG_DIM" \
      --subjects "$VALID_SUBJECTS" \
      --lora_rank 16 --use_qlora false \
      --batch_size 4 --acc_steps 8 --max_seq_len "$MAX_SEQ_LEN" --num_workers "$NUM_WORKERS" \
      --output_dir "$CKPTS/LoRA/$LLAMA_TAG" $TRAIN_RESUME_ARG $EARLY_STOP_ARGS 2>&1 | tee "$LOGS/LoRA_llama_subset.log" &
    PID_LR_LLAMA=$!
  fi

  if [ -n "$PID_LR_QWEN" ]; then wait $PID_LR_QWEN; fi
  if [ -n "$PID_LR_LLAMA" ]; then wait $PID_LR_LLAMA; fi
  echo "Step 5 complete."
fi

echo ""
echo "================================================"
echo " ALL DONE (Qwen + Llama subset)"
echo " Subjects : $VALID_SUBJECTS"
echo " Logs     : $LOGS/"
echo "================================================"


