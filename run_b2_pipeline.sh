#!/bin/bash
# ============================================================
# B2 Master Run Script — Parallel across configurable GPUs
#
# Default mapping:
#   GPU_QWEN=0   (Qwen3)
#   GPU_LLAMA=1  (Llama)
#   GPU_LLADA=2  (LLaDA; heavier model)
#
# Empty/missing subject folders in preprocessed_data are
# automatically skipped.
#
# Usage:
#   bash run_b2_pipeline.sh
#
# To override GPU IDs:
#   GPU_QWEN=0 GPU_LLAMA=3 GPU_LLADA=2 bash run_b2_pipeline.sh
# ============================================================

set -euo pipefail

GPU_QWEN=${GPU_QWEN:-${GPU0:-0}}
GPU_LLAMA=${GPU_LLAMA:-${GPU1:-1}}
GPU_LLADA=${GPU_LLADA:-${GPU2:-2}}
echo "Using GPUs: $GPU_QWEN (Qwen3) | $GPU_LLAMA (Llama) | $GPU_LLADA (LLaDA)"

DATASET_ROOT="./le_petit_dataset/ds005345-download"
PREPROCESSED="preprocessed_data"
FEATURES="features"
ALIGNED="aligned"
CKPTS="checkpoints"
LOGS="logs"
EEG_DIM=128
RESUME=${RESUME:-1}

mkdir -p $LOGS

QWEN_NAME="Qwen/Qwen3-1.7B";          QWEN_TAG="qwen3_1.7b";   QWEN_DIM=2048
LLAMA_NAME="meta-llama/Llama-3.2-1B"; LLAMA_TAG="llama3.2_1b"; LLAMA_DIM=2048
LLADA_NAME="GSAI-ML/LLaDA-8B-Base";   LLADA_TAG="llada_8b";    LLADA_DIM=4096
LAYERS="8 16 24"

if [ "$RESUME" = "1" ]; then
    echo "Resume mode: ON"
else
    echo "Resume mode: OFF"
fi

is_feature_done() {
    local sub="$1"
    [ -f "$FEATURES/$sub/eeg_embeddings.npy" ] && [ -f "$FEATURES/$sub/window_meta.csv" ]
}

is_align_done() {
    local model_tag="$1"
    for sub in $VALID_SUBJECTS; do
        local out_dir="$ALIGNED/$model_tag/$sub/$model_tag"
        if [ ! -f "$out_dir/llm_embeddings.npy" ] || [ ! -f "$out_dir/labels.npy" ]; then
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
    if [ "$strategy" = "SI" ]; then
        [ -f "$out_dir/best_projector.pt" ]
        return $?
    fi
    if [ "$strategy" = "IT" ]; then
        [ -f "$out_dir/best_model.pt" ]
        return $?
    fi
    if [ "$strategy" = "LoRA" ]; then
        [ -f "$out_dir/best_projector.pt" ] && [ -f "$out_dir/lora_adapter/adapter_config.json" ]
        return $?
    fi
    return 1
}

TRAIN_RESUME_ARG=""
if [ "$RESUME" = "1" ]; then
    TRAIN_RESUME_ARG="--resume_from latest"
fi

ALIGN_RESUME_ARG=""
if [ "$RESUME" = "1" ]; then
    ALIGN_RESUME_ARG="--skip_existing"
fi

# ── Find valid subjects (have at least one .fif file) ────────
echo "Scanning for valid subjects in $PREPROCESSED ..."
VALID_SUBJECTS=""
for sub_dir in "$PREPROCESSED"/sub-*/; do
    sub=$(basename "$sub_dir")
    if [ -d "$sub_dir" ] && ls "$sub_dir"/*.fif 2>/dev/null | grep -q .; then
        VALID_SUBJECTS="$VALID_SUBJECTS $sub"
    else
        echo "  [SKIP] $sub (empty or no .fif files)"
    fi
done
VALID_SUBJECTS=$(echo $VALID_SUBJECTS | xargs)  # trim whitespace
COUNT=$(echo $VALID_SUBJECTS | wc -w)
echo "Valid subjects ($COUNT): $VALID_SUBJECTS"
[ "$COUNT" -eq 0 ] && echo "[ERROR] No valid subjects." && exit 1

# ── STEP 1: EEG feature extraction (sequential, CPU-bound) ───
echo ""
echo "=== STEP 1: EEG feature extraction ==="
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
    python b2_eeg_feature_extractor.py \
        --input_dir  $PREPROCESSED \
        --output_dir $FEATURES \
        --subjects   $VALID_SUBJECTS \
        2>&1 | tee $LOGS/step1_features.log
fi
echo "Step 1 complete."

# ── STEP 2: Transcript alignment (Qwen3 || Llama, then LLaDA) 
echo ""
echo "=== STEP 2: Transcript alignment ==="
PID_A_QWEN=""
PID_A_LLAMA=""
# PID_A_LLADA=""

if [ "$RESUME" = "1" ] && is_align_done "$QWEN_TAG"; then
    echo "  [SKIP] Qwen alignment already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN python b2_transcript_aligner.py \
        --features_dir $FEATURES --transcript_dir $DATASET_ROOT/annotation \
        --model_name $QWEN_NAME --model_tag $QWEN_TAG \
        --output_dir $ALIGNED/$QWEN_TAG --layers $LAYERS \
        --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG 2>&1 | tee $LOGS/align_qwen.log &
    PID_A_QWEN=$!
fi

if [ "$RESUME" = "1" ] && is_align_done "$LLAMA_TAG"; then
    echo "  [SKIP] Llama alignment already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA python b2_transcript_aligner.py \
        --features_dir $FEATURES --transcript_dir $DATASET_ROOT/annotation \
        --model_name $LLAMA_NAME --model_tag $LLAMA_TAG \
        --output_dir $ALIGNED/$LLAMA_TAG --layers $LAYERS \
        --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG 2>&1 | tee $LOGS/align_llama.log &
    PID_A_LLAMA=$!
fi

if [ -n "$PID_A_LLAMA" ]; then
    wait $PID_A_LLAMA
fi

# if [ "$RESUME" = "1" ] && is_align_done "$LLADA_TAG"; then
#     echo "  [SKIP] LLaDA alignment already complete."
# else
#     echo "  Llama alignment done. Starting LLaDA on GPU $GPU_LLADA..."
#     CUDA_VISIBLE_DEVICES=$GPU_LLADA python b2_transcript_aligner.py \
#         --features_dir $FEATURES --transcript_dir $DATASET_ROOT/stimuli \
#         --model_name $LLADA_NAME --model_tag $LLADA_TAG \
#         --output_dir $ALIGNED/$LLADA_TAG --layers $LAYERS \
#         --subjects $VALID_SUBJECTS $ALIGN_RESUME_ARG \
#         --prefer_8bit --embed_batch_size 1 2>&1 | tee $LOGS/align_llada.log &
#     PID_A_LLADA=$!
# fi

if [ -n "$PID_A_QWEN" ]; then wait $PID_A_QWEN; fi
# if [ -n "$PID_A_LLADA" ]; then wait $PID_A_LLADA; fi
echo "Step 2 complete."

# ── STEP 3: SI training ───────────────────────────────────────
echo ""
echo "=== STEP 3: SI training ==="
PID_SI_QWEN=""
PID_SI_LLAMA=""
# PID_SI_LLADA=""

if [ "$RESUME" = "1" ] && is_train_done "SI" "$QWEN_TAG"; then
    echo "  [SKIP] SI $QWEN_TAG already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN python b2_train_SI.py \
        --aligned_dir $ALIGNED/$QWEN_TAG --model_tag $QWEN_TAG \
        --eeg_dim $EEG_DIM --llm_dim $QWEN_DIM \
        --output_dir $CKPTS/SI/$QWEN_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/SI_qwen.log &
    PID_SI_QWEN=$!
fi

if [ "$RESUME" = "1" ] && is_train_done "SI" "$LLAMA_TAG"; then
    echo "  [SKIP] SI $LLAMA_TAG already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA python b2_train_SI.py \
        --aligned_dir $ALIGNED/$LLAMA_TAG --model_tag $LLAMA_TAG \
        --eeg_dim $EEG_DIM --llm_dim $LLAMA_DIM \
        --output_dir $CKPTS/SI/$LLAMA_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/SI_llama.log &
    PID_SI_LLAMA=$!
fi

if [ -n "$PID_SI_LLAMA" ]; then
    wait $PID_SI_LLAMA
fi
# if [ "$RESUME" = "1" ] && is_train_done "SI" "$LLADA_TAG"; then
#     echo "  [SKIP] SI $LLADA_TAG already complete."
# else
#     CUDA_VISIBLE_DEVICES=$GPU_LLADA python b2_train_SI.py \
#         --aligned_dir $ALIGNED/$LLADA_TAG --model_tag $LLADA_TAG \
#         --eeg_dim $EEG_DIM --llm_dim $LLADA_DIM \
#         --output_dir $CKPTS/SI/$LLADA_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/SI_llada.log &
#     PID_SI_LLADA=$!
# fi

if [ -n "$PID_SI_QWEN" ]; then wait $PID_SI_QWEN; fi
# if [ -n "$PID_SI_LLADA" ]; then wait $PID_SI_LLADA; fi
echo "Step 3 complete."

# ── STEP 4: IT training ───────────────────────────────────────
echo ""
echo "=== STEP 4: IT training ==="
PID_IT_QWEN=""
PID_IT_LLAMA=""
# PID_IT_LLADA=""

if [ "$RESUME" = "1" ] && is_train_done "IT" "$QWEN_TAG"; then
    echo "  [SKIP] IT $QWEN_TAG already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN python b2_train_IT.py \
        --aligned_dir $ALIGNED/$QWEN_TAG \
        --model_name $QWEN_NAME --model_tag $QWEN_TAG \
        --eeg_dim $EEG_DIM --llm_dim $QWEN_DIM \
        --batch_size 4 --acc_steps 8 \
        --output_dir $CKPTS/IT/$QWEN_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/IT_qwen.log &
    PID_IT_QWEN=$!
fi

if [ "$RESUME" = "1" ] && is_train_done "IT" "$LLAMA_TAG"; then
    echo "  [SKIP] IT $LLAMA_TAG already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA python b2_train_IT.py \
        --aligned_dir $ALIGNED/$LLAMA_TAG \
        --model_name $LLAMA_NAME --model_tag $LLAMA_TAG \
        --eeg_dim $EEG_DIM --llm_dim $LLAMA_DIM \
        --batch_size 4 --acc_steps 8 \
        --output_dir $CKPTS/IT/$LLAMA_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/IT_llama.log &
    PID_IT_LLAMA=$!
fi

if [ -n "$PID_IT_LLAMA" ]; then
    wait $PID_IT_LLAMA
fi
# if [ "$RESUME" = "1" ] && is_train_done "IT" "$LLADA_TAG"; then
#     echo "  [SKIP] IT $LLADA_TAG already complete."
# else
#     CUDA_VISIBLE_DEVICES=$GPU_LLADA python b2_train_IT.py \
#         --aligned_dir $ALIGNED/$LLADA_TAG \
#         --model_name $LLADA_NAME --model_tag $LLADA_TAG \
#         --eeg_dim $EEG_DIM --llm_dim $LLADA_DIM \
#         --batch_size 1 --acc_steps 32 \
#         --output_dir $CKPTS/IT/$LLADA_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/IT_llada.log &
#     PID_IT_LLADA=$!
# fi

if [ -n "$PID_IT_QWEN" ]; then wait $PID_IT_QWEN; fi
# if [ -n "$PID_IT_LLADA" ]; then wait $PID_IT_LLADA; fi
echo "Step 4 complete."

# ── STEP 5: LoRA / QLoRA training ────────────────────────────
echo ""
echo "=== STEP 5: LoRA training ==="
PID_LR_QWEN=""
PID_LR_LLAMA=""
# PID_LR_LLADA=""

if [ "$RESUME" = "1" ] && is_train_done "LoRA" "$QWEN_TAG"; then
    echo "  [SKIP] LoRA $QWEN_TAG already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_QWEN python b2_train_LoRA.py \
        --aligned_dir $ALIGNED/$QWEN_TAG \
        --model_name $QWEN_NAME --model_tag $QWEN_TAG \
        --eeg_dim $EEG_DIM --llm_dim $QWEN_DIM \
        --lora_rank 16 --use_qlora false \
        --batch_size 8 --acc_steps 4 \
        --output_dir $CKPTS/LoRA/$QWEN_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/LoRA_qwen.log &
    PID_LR_QWEN=$!
fi

if [ "$RESUME" = "1" ] && is_train_done "LoRA" "$LLAMA_TAG"; then
    echo "  [SKIP] LoRA $LLAMA_TAG already complete."
else
    CUDA_VISIBLE_DEVICES=$GPU_LLAMA python b2_train_LoRA.py \
        --aligned_dir $ALIGNED/$LLAMA_TAG \
        --model_name $LLAMA_NAME --model_tag $LLAMA_TAG \
        --eeg_dim $EEG_DIM --llm_dim $LLAMA_DIM \
        --lora_rank 16 --use_qlora false \
        --batch_size 8 --acc_steps 4 \
        --output_dir $CKPTS/LoRA/$LLAMA_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/LoRA_llama.log &
    PID_LR_LLAMA=$!
fi

if [ -n "$PID_LR_LLAMA" ]; then
    wait $PID_LR_LLAMA
fi
# if [ "$RESUME" = "1" ] && is_train_done "LoRA" "$LLADA_TAG"; then
#     echo "  [SKIP] LoRA $LLADA_TAG already complete."
# else
#     CUDA_VISIBLE_DEVICES=$GPU_LLADA python b2_train_LoRA.py \
#         --aligned_dir $ALIGNED/$LLADA_TAG \
#         --model_name $LLADA_NAME --model_tag $LLADA_TAG \
#         --eeg_dim $EEG_DIM --llm_dim $LLADA_DIM \
#         --lora_rank 16 --use_qlora true \
#         --batch_size 1 --acc_steps 32 \
#         --output_dir $CKPTS/LoRA/$LLADA_TAG $TRAIN_RESUME_ARG 2>&1 | tee $LOGS/LoRA_llada.log &
#     PID_LR_LLADA=$!
# fi

if [ -n "$PID_LR_QWEN" ]; then wait $PID_LR_QWEN; fi
# if [ -n "$PID_LR_LLADA" ]; then wait $PID_LR_LLADA; fi
echo "Step 5 complete."

# ── STEP 6: Aggregate results ─────────────────────────────────
echo ""
echo "=== STEP 6: Aggregate results ==="
python b2_evaluate.py --mode aggregate --checkpoints_dir $CKPTS \
    2>&1 | tee $LOGS/evaluation.log

echo ""
echo "================================================"
echo " ALL DONE"
echo " Results : $CKPTS/results_table.csv"
echo " Logs    : $LOGS/"
echo "================================================"
