# Team-4 EEG Decoding Models

## How to Run the Code

### Prerequisites
1. Ensure all dependencies are installed from the respective `requirements.txt` files

### Step 1: Preprocess EEG Data
Start by preprocessing the EEG data:
```bash
python preproc/preproc_eeg.py
```
This will generate derivative `.fif` files needed for model training.

### Step 2: Train Models

#### For Qwen and Llama Models
Navigate to the qwen_llama_training directory and run the training pipeline:
```bash
cd qwen_llama_training
bash run_b2_pipeline_qwen_llama.sh
```

#### For LLADA Models
Navigate to the llada_training directory and run the training pipeline:
```bash
cd llada_training
bash run_b2_pipeline_llada_subset.sh
```

### Step 3: Evaluate Models
After training completes, run the decoder evaluations:
```bash
# Navigate to the appropriate training directory
python b2_decoder_eval.py --checkpoint_dir <path_to_checkpoint>
```

This will generate evaluation results for all trained models and save them in the `evals/` directory.

## Decoder Evaluation (b2_decoder_eval.py)

### Common Flags (Both LLADA and Qwen/Llama)

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--checkpoint_dir` | str | **Required** | Path to the model checkpoint directory (e.g., `checkpoints/SI/llada_8b`) |
| `--strategy` | choice | None | Training strategy: `SI` (Standard Instruction), `IT` (Instruction Tuning), `LoRA`, or `QLoRA`. Auto-detected if not provided |
| `--model_name` | str | Auto | Base LLM model name. Defaults to `GSAI-ML/LLaDA-8B-Base` (LLADA) or `Qwen/Qwen3-1.7B` (Qwen/Llama) |
| `--aligned_dir` | str | Auto | Path to aligned embeddings directory. Defaults to `aligned/llada_8b` or `aligned/qwen3_1.7b` |
| `--split` | choice | `test` | Dataset split to evaluate: `val` or `test` |
| `--eeg_dim` | int | None | EEG feature dimension (auto-detected from checkpoint) |
| `--hidden_dim` | int | None | Hidden layer dimension (auto-detected from checkpoint) |
| `--proj_layers` | int | None | Number of projection layers (auto-detected from checkpoint) |
| `--prefix_len` | int | None | Prefix length for decoder (auto-detected from checkpoint) |
| `--layer_idx` | int | None | LLM layer index for prefix injection (auto-detected from checkpoint) |

### Inference/Generation Flags

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--batch_size` | int | 8 (LLADA), 32 (Qwen/Llama) | Batch size for evaluation |
| `--num_workers` | int | 2 (LLADA), 4 (Qwen/Llama) | Number of dataloader workers for parallel data loading |
| `--max_seq_len` | int | 256 | Maximum input sequence length |
| `--max_new_tokens` | int | 64 | Maximum number of tokens to generate |
| `--num_beams` | int | 1 | Beam search width (1 = greedy decoding) |
| `--do_sample` | int | 0 | Enable sampling-based decoding (0=disabled, 1=enabled) |
| `--temperature` | float | 0.8 | Sampling temperature (higher = more random) |
| `--top_p` | float | 0.95 | Nucleus sampling parameter (probability mass) |

### Evaluation & Output Flags

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--limit` | int | 0 | If >0, evaluate only first N examples (useful for testing) |
| `--sample_count` | int | 3 (LLADA), 2 (Qwen/Llama) | Number of example outputs to print and save |

### LoRA/QLoRA-Specific Flags

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--lora_rank` | int | None | LoRA rank (auto-detected from checkpoint) |
| `--target_modules` | str | None | Target modules for LoRA (auto-detected from checkpoint) |

### Qwen/Llama-Only Flags

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--subjects` | list | None | Specific subject IDs to evaluate (e.g., `01 02 04` or `sub-01 sub-02`) |
| `--skip_loss` | int | 1 | Skip loss/perplexity computation (1=skip, 0=compute) |
| `--compute_meteor` | int | 0 | Compute METEOR metric (0=disabled, 1=enabled) - slower |
| `--compute_embedding_cosine` | int | 0 | Compute embedding cosine similarity (0=disabled, 1=enabled) - expensive |

### Example Usage

**LLADA SI Evaluation:**
```bash
cd llada_training
python b2_decoder_eval.py --checkpoint_dir checkpoints/SI/llada_8b --split test --batch_size 16
```

**Qwen LoRA Evaluation with Limited Examples:**
```bash
cd qwen_llama_training
python b2_decoder_eval.py --checkpoint_dir checkpoints/LoRA/qwen3_1.7b --strategy LoRA --limit 100 --sample_count 5
```

**Llama IT Evaluation with Subject Filtering:**
```bash
cd qwen_llama_training
python b2_decoder_eval.py --checkpoint_dir checkpoints/IT/llama_70b --subjects 01 02 04 --batch_size 4
```

### Evaluation Metrics

The decoder evaluation produces the following metrics:

- **Retrieval Metrics**: Recall@1, Recall@5, Recall@10, Recall@50, Mean Reciprocal Rank (MRR)
- **Text Generation Metrics**: BLEU (SacreBLEU), ROUGE-1/2/L, Exact Match, Token F1, METEOR (optional)
- **Loss Metrics**: Perplexity on reference text (Qwen/Llama only by default)
- **Embedding Metrics**: Cosine similarity between predicted and reference embeddings (Qwen/Llama, optional)

## GPU Requirements

### LLADA Evaluation
- **Minimum GPU Memory**: 24 GB VRAM (for single GPU evaluation)
- **Recommended**: 40+ GB VRAM (for batch evaluation with larger sequences)
- **Default GPU Assignment**: GPUs 3, 4, 5, 6, 7 (configurable via `GPU_LLADA` environment variable)
- **Model Size**: LLaDA-8B requires ~16 GB alone
- **Data Precision**: FP16 (float16) used when GPU available, FP32 (float32) on CPU

### Qwen/Llama Evaluation
- **Minimum GPU Memory**: 
  - Qwen 1.7B: 8-12 GB VRAM
  
- **Default GPU Assignment**: GPU 0 (Qwen), GPU 1 (Llama) - configurable via `GPU_QWEN`, `GPU_LLAMA`
- **Batch Size Defaults**: 32 (Qwen/Llama) vs 8 (LLADA) - adjust down if out of memory
- **Data Precision**: FP16 on GPU, FP32 on CPU with CUDA memory optimization enabled

### Memory Optimization Tips
1. **Reduce batch size** if encountering OOM errors: `--batch_size 4` or `--batch_size 2`
2. **Reduce max_seq_len** to decrease memory footprint: `--max_seq_len 128` 
3. **Enable PyTorch memory optimization** (already set by default in scripts):
   ```bash
   export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
   ```
4. **Use specific GPUs** via environment variable:
   ```bash
   GPU_LLADA=0,1 python b2_decoder_eval.py --checkpoint_dir ...  # LLADA
   GPU_QWEN=0 GPU_LLAMA=1 python b2_decoder_eval.py --checkpoint_dir ...  # Qwen/Llama
   ```
5. **Skip expensive metrics** to speed up evaluation and reduce memory:
   - LLADA: N/A (fixed metrics)
   - Qwen/Llama: `--skip_loss 1 --compute_meteor 0 --compute_embedding_cosine 0`

## LitCoder like interface
after all the evals are run and they are moved to the evals folder like in this repo. On opening the index.html you can see the results in a LitCoder like web ui.

## Directory Structure

- **preproc/**: EEG preprocessing scripts
- **qwen_llama_training/**: Training code for Qwen and Llama models
- **llada_training/**: Training code for LLADA models
- **evals/**: Evaluation results organized by model type
- **qwen_embedding_top_k_ret_single/**: Retrieval and embedding scripts
- **ret_results/**: Retrieval evaluation results
- **reports/**: Generated reports
