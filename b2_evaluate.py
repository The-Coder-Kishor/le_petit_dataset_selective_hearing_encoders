"""
B2 — Evaluation & Results Aggregator
======================================
Loads all history.json files from checkpoints/ and produces:
  - results_table.csv   (model × strategy × metric)
  - results_plot.png    (bar chart, top-k MRR)

Also runs final test-set evaluation for a given checkpoint.
Optionally aggregates generation-based text metrics from `text_eval_*.json`
written by `b2_text_evaluate.py`.

Usage:
    # Aggregate all training histories
    python b2_evaluate.py --mode aggregate --checkpoints_dir checkpoints

    # Run test eval for one checkpoint
    python b2_evaluate.py --mode test \\
        --checkpoint checkpoints/SI/qwen3_1.7b \\
        --strategy SI \\
        --aligned_dir aligned/qwen3_1.7b \\
        --eeg_dim 128 --llm_dim 2048
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm.auto import tqdm

from b2_model import EEGDecoderDataset, EEGProjector, retrieval_metrics


# ── Aggregate mode ─────────────────────────────────────────────────────────

def aggregate(checkpoints_dir: str):
    root = Path(checkpoints_dir)
    records = []

    history_files = sorted(root.rglob("history.json"))
    for history_file in tqdm(history_files, total=len(history_files), desc="Aggregating histories", unit="file"):
        with open(history_file) as f:
            data = json.load(f)

        strategy  = data.get("strategy", history_file.parent.parent.name)
        model_tag = data.get("model_tag", history_file.parent.name)
        history   = data.get("history", [])

        if not history:
            continue

        best = max(history, key=lambda r: r.get("mrr", 0))
        records.append({
            "model":     model_tag,
            "strategy":  strategy,
            "best_epoch": best["epoch"],
            "train_loss": best["train_loss"],
            "top1":       best.get("top1",  None),
            "top5":       best.get("top5",  None),
            "top10":      best.get("top10", None),
            "mrr":        best.get("mrr",   None),
        })

    df = pd.DataFrame(records)
    out_csv = root / "results_table.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved → {out_csv}")

    # Aggregate any available text-eval metrics (ROUGE/BLEU/...)
    text_records = []
    for text_file in sorted(root.rglob("text_eval_*.json")):
        try:
            with open(text_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue

        metrics = data.get("metrics", {}) or {}
        text_records.append({
            "checkpoint": str(text_file.parent),
            "model_name": data.get("model_name"),
            "strategy": data.get("strategy"),
            "split": data.get("split"),
            "n": data.get("n"),
            **{k: metrics.get(k) for k in sorted(metrics.keys())},
        })

    if text_records:
        tdf = pd.DataFrame(text_records)
        out_text_csv = root / "text_results_table.csv"
        tdf.to_csv(out_text_csv, index=False)
        print(f"\nSaved → {out_text_csv}")

    # Plot
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        for ax, metric in zip(axes, ["mrr", "top5"]):
            pivot = df.pivot(index="model", columns="strategy", values=metric)
            pivot.plot(kind="bar", ax=ax)
            ax.set_title(metric.upper())
            ax.set_xlabel("")
            ax.set_ylabel(metric)
            ax.legend(title="Strategy")
            ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()
        fig.savefig(root / "results_plot.png", dpi=150)
        print(f"Saved → {root / 'results_plot.png'}")
    except Exception as e:
        print(f"[WARN] Plotting failed: {e}")


# ── Test mode ───────────────────────────────────────────────────────────────

def run_test(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = EEGDecoderDataset(args.aligned_dir, layer_idx=args.layer_idx,
                                 split="test")
    test_dl = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False)

    # Load projector
    proj = EEGProjector(args.eeg_dim, args.llm_dim).to(device)
    ckpt_file = Path(args.checkpoint)
    state_dict_path = ckpt_file / "best_projector.pt"
    if not state_dict_path.exists():
        state_dict_path = ckpt_file / "best_model.pt"

    ck = torch.load(state_dict_path, map_location=device)
    if "proj" in ck:
        proj.load_state_dict(ck["proj"])
    else:
        proj.load_state_dict(ck)
    proj.eval()

    # Gallery = all test LLM embeddings
    gallery_llm, gallery_lab = [], []
    for _, llm, lab in tqdm(test_dl, total=len(test_dl), desc="Building test gallery", unit="batch"):
        gallery_llm.append(llm)
        gallery_lab.append(lab)
    all_llm = torch.cat(gallery_llm).to(device)
    all_lab = torch.cat(gallery_lab)

    projs = []
    with torch.no_grad():
        for eeg, _, _ in tqdm(test_dl, total=len(test_dl), desc="Projecting EEG (test)", unit="batch"):
            projs.append(proj(eeg.to(device)))
    projs = torch.cat(projs, dim=0)

    metrics = retrieval_metrics(projs, all_llm, all_lab.to(device), ks=(1, 5, 10, 20))
    print(f"\nTest results — {args.strategy} | {args.checkpoint}")
    for k, v in metrics.items():
        print(f"  {k:8s}: {v:.4f}")

    out = {"strategy": args.strategy, "checkpoint": str(args.checkpoint),
           "test_metrics": {k: round(v, 4) for k, v in metrics.items()}}
    with open(Path(args.checkpoint) / "test_results.json", "w") as f:
        json.dump(out, f, indent=2)


# ── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",             choices=["aggregate", "test"], default="aggregate")
    parser.add_argument("--checkpoints_dir",  default="checkpoints")
    parser.add_argument("--checkpoint",       default=None)
    parser.add_argument("--strategy",         default="SI")
    parser.add_argument("--aligned_dir",      default="aligned/qwen3_1.7b")
    parser.add_argument("--eeg_dim",          type=int, default=128)
    parser.add_argument("--llm_dim",          type=int, default=2048)
    parser.add_argument("--layer_idx",        type=int, default=-1)
    args = parser.parse_args()

    if args.mode == "aggregate":
        aggregate(args.checkpoints_dir)
    else:
        run_test(args)