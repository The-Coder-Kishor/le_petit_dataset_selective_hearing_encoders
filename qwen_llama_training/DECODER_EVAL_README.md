## Decoder Evaluation for Qwen/Llama Training

A comprehensive evaluation script (`b2_decoder_eval.py`) has been created for the `qwen_llama_training` folder.

### Features

#### 1. **Multiple Training Strategies**
- **SI** (Supervised Learning): Base model only
- **IT** (Instruction Tuning): Fine-tuned LM weights
- **LoRA**: Low-rank adapters with automatic loading from `lora_adapter/` directory

#### 2. **Retrieval Metrics** (via mean-pooled prefix)
- r@1, r@5, r@10, r@50
- MRR (Mean Reciprocal Rank)

#### 3. **Comprehensive Text Metrics**
- **ROUGE**: rouge1, rouge2, rougeL, rougeLsum
- **SacreBLEU**: Machine translation metric
- **METEOR**: Harmonic mean of precision and recall
- **Exact Match**: Percentage of exact matches
- **Token F1**: Token-level F1 score
- **Embedding Cosine Similarity**: Semantic similarity via model embeddings
- **Length Metrics**: avg_pred_len, avg_ref_len, length_ratio
- **Generation Loss & Perplexity**: avg_nll, perplexity

#### 4. **LoRA Adapter Handling**
- Automatically detects and loads from `<checkpoint_dir>/lora_adapter/`
- Reconstructs LoRA configuration if adapter directory doesn't exist
- Properly applies LoRA weights to base model

#### 5. **Output Files**
- `decoder_eval_{split}.json` - Complete metrics and examples
- `decoder_eval_{split}.csv` - Per-example predictions and references

### Usage Examples

#### SI Strategy
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/SI/qwen3_1.7b \
    --model_name Qwen/Qwen3-1.7B \
    --aligned_dir aligned/qwen3_1.7b \
    --split test
```

#### IT Strategy
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/IT/qwen3_1.7b \
    --strategy IT \
    --model_name Qwen/Qwen3-1.7B \
    --aligned_dir aligned/qwen3_1.7b \
    --split test
```

#### Evaluate Specific Subjects (sub01, sub02, sub04)
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/LoRA/qwen3_1.7b \
    --strategy LoRA \
    --model_name Qwen/Qwen3-1.7B \
    --aligned_dir aligned/qwen3_1.7b \
    --lora_rank 16 \
    --target_modules "q_proj,k_proj,v_proj,o_proj" \
    --split test
```

#### Filter by Subject IDs
You can evaluate only specific subjects using `--subjects`:
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/IT/qwen3_1.7b \
    --strategy IT \
    --subjects 01 02 04 \
    --split test
```

Or use full subject names (sub-01, sub-02, sub-04):
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/IT/qwen3_1.7b \
    --strategy IT \
    --subjects sub-01 sub-02 sub-04 \
    --split test
```

#### Evaluate Specific Subjects (sub01, sub02, sub04)
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/IT/qwen3_1.7b \
    --strategy IT \
    --subjects 01 02 04 \
    --split test
```

Or with full subject names:
```bash
python b2_decoder_eval.py \
    --checkpoint_dir checkpoints/IT/qwen3_1.7b \
    --strategy IT \
    --subjects sub-01 sub-02 sub-04 \
    --split test
```

### Key Parameters

- `--checkpoint_dir`: Path to checkpoint directory (required)
- `--strategy`: SI, IT, LoRA, or QLoRA (auto-detected if omitted)
- `--model_name`: Qwen model (auto-detected from history.json if available)
- `--aligned_dir`: Path to aligned embeddings directory
- `--split`: Evaluation split (val or test, default: test)
- `--subjects`: Subject IDs to evaluate (e.g., `01 02 04` or `sub-01 sub-02 sub-04`). If omitted, evaluates all available subjects.
- `--batch_size`: Batch size for evaluation (default: 8)
- `--max_new_tokens`: Max tokens to generate (default: 64)
- `--num_beams`: Beam size for generation (default: 1, set >1 for beam search)
- `--do_sample`: Enable sampling (0 or 1, default: 0)
- `--temperature`: Sampling temperature (default: 0.8)
- `--top_p`: Nucleus sampling parameter (default: 0.95)
- `--limit`: Limit evaluation to first N examples (default: 0 = no limit)
- `--sample_count`: Number of examples to display (default: 3)

### Output Example

```
Decoder evaluation — IT | checkpoints/IT/qwen3_1.7b
Retrieval metrics (mean-pooled prefix):
  r@1     : 0.4523
  r@5     : 0.6234
  r@10    : 0.7145
  r@50    : 0.8901
  mrr     : 0.5512

Text metrics:
  sacrebleu             : 23.4567
  rouge1                : 0.3456
  rouge2                : 0.1234
  rougeL                : 0.3234
  rougeLsum             : 0.3312
  meteor                : 0.3456
  exact_match           : 0.1200
  token_f1              : 0.4567
  embedding_cosine      : 0.7234
  avg_nll               : 2.1234
  perplexity            : 8.3567

Examples:
  Example 0 | label=1
    EEG preview: [0.0234, -0.0123, 0.0456, ...]
    Ref: the quick brown fox
    Pred: the quick brown fox jumps

Saved → checkpoints/IT/qwen3_1.7b/decoder_eval_test.json
Saved → checkpoints/IT/qwen3_1.7b/decoder_eval_test.csv
```

### Notes

1. The script automatically detects training strategy from checkpoint structure
2. LoRA adapters are loaded from `lora_adapter/` if available, otherwise reconstructed
3. Embedding-based cosine similarity may fail silently if the model doesn't support hidden state extraction
4. Set `--num_workers` to 0 on Windows if you encounter multi-processing issues
5. Use `--limit` for quick testing on a subset of data

### Configuration Auto-Loading

The script automatically loads from `history.json` in the checkpoint directory:
- Training strategy
- Model name
- Aligned directory path
- EEG dimension, hidden dimension, etc.
- LoRA hyperparameters

Values passed as command-line arguments override history.json settings.
