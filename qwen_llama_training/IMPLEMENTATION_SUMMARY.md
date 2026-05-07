# Qwen/Llama Training - Decoder Evaluation Implementation

## Summary

Created comprehensive decoder evaluation script for `qwen_llama_training` that matches and extends the functionality of `llada_training/b2_decoder_eval.py`.

## Files Created

### 1. **qwen_llama_training/b2_decoder_eval.py**
   - Main evaluation script (~650 lines)
   - Full feature parity with llada_training version, adapted for Qwen/Llama models

### 2. **qwen_llama_training/DECODER_EVAL_README.md**
   - Comprehensive usage documentation
   - Feature overview
   - Usage examples for SI, IT, and LoRA strategies

## Key Features Implemented

### ✅ Multiple Training Strategies
- **SI** (Supervised Learning) - Base model unchanged
- **IT** (Instruction Tuning) - Fine-tuned model weights
- **LoRA** - Low-rank adapters with automatic detection and loading

### ✅ LoRA Adapter Handling
- Auto-detects and loads from `<checkpoint_dir>/lora_adapter/`
- Fallback reconstruction if adapter directory missing
- Proper weight application via `PeftModel`

### ✅ Retrieval Metrics
- r@1, r@5, r@10, r@50
- MRR (Mean Reciprocal Rank)
- Computed via mean-pooled decoder prefix vs aligned LLM embeddings

### ✅ Comprehensive Text Metrics
- **ROUGE**: rouge1, rouge2, rougeL, rougeLsum
- **SacreBLEU**: Standard MT evaluation metric
- **METEOR**: Harmonic mean based metric
- **Exact Match**: Percentage of exact predictions
- **Token F1**: Token-level precision/recall
- **Embedding Cosine Similarity**: Semantic similarity between pred/ref embeddings
- **Length Metrics**: Prediction vs reference length analysis
- **Loss & Perplexity**: Generation quality via NLL

### ✅ Output & Examples
- JSON output with all metrics and generation parameters
- CSV output for error analysis
- Display of sample predictions with EEG previews
- Full history logging to checkpoint directory

## Quick Start

```bash
# SI Strategy (base model)
python b2_decoder_eval.py --checkpoint_dir checkpoints/SI/qwen3_1.7b

# IT Strategy (fine-tuned)
python b2_decoder_eval.py --checkpoint_dir checkpoints/IT/qwen3_1.7b --strategy IT

# LoRA Strategy (with low-rank adapters)
python b2_decoder_eval.py --checkpoint_dir checkpoints/LoRA/qwen3_1.7b --strategy LoRA
```

## Configuration Defaults

- Model: `Qwen/Qwen3-1.7B`
- Aligned dir: `aligned/qwen3_1.7b`
- Batch size: 8
- Generation: beam_size=1, max_tokens=64, no sampling
- Examples: 3 samples displayed

## Auto-Loading from Checkpoint History

The script intelligently loads from `history.json`:
- Training strategy (if not specified)
- Model name and hyperparameters
- LoRA configuration
- Aligned directory path

CLI arguments override these settings when provided.

## Enhanced Features Over llada_training Version

1. **Embedding-based Cosine Similarity**: Computes semantic similarity between predicted and reference text embeddings
2. **Better Error Handling**: Gracefully handles missing embeddings for embedding_cosine metric
3. **Extended Documentation**: Detailed README with all parameters and examples
4. **Flexible Defaults**: Qwen-specific defaults while maintaining llada compatibility

## Dependencies

Already in requirements.txt:
- torch, transformers, accelerate
- peft (for LoRA support)
- evaluate, sacrebleu, rouge-score, nltk (for text metrics)
- pandas (for CSV output)

All dependencies are compatible and no new installations required.
