# Local Qwen Text Retrieval Evaluation

This setup evaluates your IT checkpoint using Qwen embeddings for Chinese text retrieval.

## Quick Start

### Windows
```batch
run_local_retrieval.bat
```

### Bash / WSL / Linux
```bash
bash run_local_retrieval.sh
```

## What Happens

**First run (5-15 minutes):**
- Downloads and caches the Qwen model (~3.4GB)
- This happens only once; subsequent runs will be fast

**After caching:**
- Generates 100 sample predictions from your IT checkpoint
- Encodes all predictions + references with Qwen
- Computes top-1/5/10 retrieval metrics
- Saves results to `local_retrieval_output/`

## Output Files

- `local_retrieval_results.json` — retrieval metrics (top1, top5, top10, MRR)
- `local_predictions.csv` — sample predictions and references
- `local_qwen_embeddings.npz` — embedding matrices (predictions + references)

## Customize

**More samples, smaller batches (use less VRAM):**
```bash
N_SAMPLES=500 BATCH_SIZE=8 bash run_local_retrieval.sh
```

**Windows (edit the bat file or run directly):**
```batch
python run_local_retrieval.py --n_samples 500 --batch_size 8
```

## Troubleshooting

### Script hangs on first run
- The script is downloading the Qwen model. This is normal and takes 5-15 minutes depending on internet speed.
- You can cancel with **Ctrl+C** and retry later. The partially downloaded model will be cached.

### Out of Memory (OOM)
- Reduce `--batch_size` (default 16, try 4 or 8)
- Reduce `--n_samples` (default 100)

### Model not downloading
- Check your internet connection
- The script uses HuggingFace Hub, which may be blocked on some networks
- If needed, pre-download the model manually from https://huggingface.co/Qwen/Qwen3-1.7B

## Files

- `cache_model.py` — Pre-cache script (called automatically on first run)
- `run_local_retrieval.py` — Main evaluation script
- `run_local_retrieval.bat` — Windows launcher
- `run_local_retrieval.sh` — Bash/Linux launcher
