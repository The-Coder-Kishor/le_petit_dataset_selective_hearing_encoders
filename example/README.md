# Qwen + Llama Training Pipeline

This folder contains a Jupyter notebook that implements the complete training pipeline from `run_b2_pipeline_qwen_llama.sh`.

## Notebook

- `qwen_it_only.ipynb`: Full end-to-end pipeline (despite the name, it includes Qwen + Llama for SI, IT, and LoRA).

## Pipeline Stages

1. **Step 1**: EEG feature extraction from preprocessed .fif files
2. **Step 2**: Transcript alignment + LLM hidden-state extraction (Qwen & Llama)
3. **Backfill**: Fill missing `segments.json` files
4. **Step 3**: SI (Supervised Instruction) training
5. **Step 4**: IT (Instruction Tuning) training
6. **Step 5**: LoRA training (with optional QLoRA)
7. **Optional Eval**: Decoder evaluation for trained checkpoints

## Input Requirements

The notebook expects:
- **Preprocessed EEG**: `preprocessed_data/sub-*/` with `.fif` files
- **Task mapping**: `qwen_llama_training/task_map.json`
- **Transcripts**: Dataset annotation directory with word-level timings

## Configuration

Key toggles in the config cell:

- **SMOKE_TEST**: Use first 2 subjects and 1 epoch for quick testing (default: `True`)
- **RESUME**: Skip steps that are already complete (default: `True`)
- **SKIP_STEP1 / SKIP_STEP2**: Force-skip feature extraction or alignment (default: `True`)
- **ENABLE_IT / ENABLE_LORA**: Toggle IT and LoRA training (default: `True`)
- **RUN_EVAL**: Enable decoder evaluation (default: `False`)

## Quick Start

1. Open the notebook
2. Adjust `SUBJECTS` and other config as needed
3. Run all cells from top to bottom

For a full training run:
- Set `SMOKE_TEST = False`
- Set `SKIP_STEP1 = False` and `SKIP_STEP2 = False`
- Keep `RESUME = True` to skip completed steps on re-runs
