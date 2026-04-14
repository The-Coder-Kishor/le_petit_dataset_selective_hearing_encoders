"""
B2 Strategy 1 — Straight Inference (SI)
========================================
LLM is fully frozen. Only the EEGProjector is trained.
This gives the cleanest baseline: any gain = better EEG features,
not LLM adaptation.

Usage:
    python b2_train_SI.py \\
        --aligned_dir aligned/qwen3_1.7b \\
        --model_tag qwen3_1.7b \\
        --eeg_dim 128 \\
        --llm_dim 2048 \\
        --output_dir checkpoints/SI/qwen3_1.7b
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm.auto import tqdm

from b2_model import EEGDecoderDataset, EEGProjector, contrastive_loss, retrieval_metrics


def _resolve_resume_path(resume_from: str, out_dir: Path) -> Path | None:
    if not resume_from or str(resume_from).lower() == "none":
        return None
    if str(resume_from).lower() == "latest":
        p = out_dir / "latest_checkpoint.pt"
        return p if p.exists() else None
    p = Path(resume_from)
    return p if p.exists() else None


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out    = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Data ───────────────────────────────────────────────────────────────
    train_ds = EEGDecoderDataset(args.aligned_dir, layer_idx=args.layer_idx, split="train")
    val_ds   = EEGDecoderDataset(args.aligned_dir, layer_idx=args.layer_idx, split="val")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ── Model ──────────────────────────────────────────────────────────────
    proj = EEGProjector(
        eeg_dim=args.eeg_dim, llm_dim=args.llm_dim,
        hidden_dim=args.hidden_dim, n_layers=args.proj_layers
    ).to(device)
    print(f"EEGProjector params: {sum(p.numel() for p in proj.parameters()):,}")

    opt   = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Pre-compute gallery of all LLM embeddings for retrieval eval
    gallery_llm, gallery_lab = [], []
    for _, llm, lab in tqdm(val_dl, total=len(val_dl), desc="Building val gallery", unit="batch"):
        gallery_llm.append(llm.cpu())
        gallery_lab.append(lab.cpu())
    all_llm = torch.cat(gallery_llm, dim=0)
    all_lab = torch.cat(gallery_lab)

    history = []
    best_mrr = 0.0
    start_epoch = 1
    ckpt_dir = out / "epoch_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resume_path = _resolve_resume_path(args.resume_from, out)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        proj.load_state_dict(ckpt["proj"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        history = ckpt.get("history", [])
        best_mrr = float(ckpt.get("best_mrr", 0.0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    epoch_pbar = tqdm(range(start_epoch, args.epochs + 1), desc="Training epochs", unit="epoch")
    for epoch in epoch_pbar:
        # ── Train ──────────────────────────────────────────────────────────
        proj.train()
        train_loss = 0.0
        train_pbar = tqdm(train_dl, total=len(train_dl), desc=f"Epoch {epoch:03d} [train]", leave=False, unit="batch")
        for step, (eeg, llm, _) in enumerate(train_pbar, start=1):
            eeg, llm = eeg.to(device), llm.to(device)
            proj_out  = proj(eeg)
            loss      = contrastive_loss(proj_out, llm, temperature=args.temperature)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
            train_loss += loss.item()
            train_pbar.set_postfix(loss=f"{train_loss / step:.4f}", lr=f"{opt.param_groups[0]['lr']:.2e}")
        train_loss /= len(train_dl)
        sched.step()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ── Val ────────────────────────────────────────────────────────────
        proj.eval()
        val_projs = []
        with torch.no_grad():
            val_pbar = tqdm(val_dl, total=len(val_dl), desc=f"Epoch {epoch:03d} [val]", leave=False, unit="batch")
            for eeg, _, _ in val_pbar:
                val_projs.append(proj(eeg.to(device)).detach().cpu())
        val_projs = torch.cat(val_projs, dim=0)
        metrics   = retrieval_metrics(val_projs, all_llm, all_lab)
        del val_projs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        row = {"epoch": epoch, "train_loss": round(train_loss, 4), **{k: round(v, 4) for k, v in metrics.items()}}
        history.append(row)
        epoch_pbar.set_postfix(loss=f"{train_loss:.4f}", mrr=f"{metrics.get('mrr', 0.0):.4f}", top5=f"{metrics.get('top5', 0.0):.4f}")
        print(f"Ep {epoch:03d}  loss={train_loss:.4f}  " +
              "  ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

        if metrics["mrr"] > best_mrr:
            best_mrr = metrics["mrr"]
            torch.save(proj.state_dict(), out / "best_projector.pt")
            print(f"  ✓ saved best (MRR={best_mrr:.4f})")

        if (epoch % args.save_every == 0) or (epoch == args.epochs):
            state = {
                "epoch": epoch,
                "best_mrr": best_mrr,
                "history": history,
                "proj": proj.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
            }
            epoch_file = ckpt_dir / f"epoch_{epoch:03d}.pt"
            latest_file = out / "latest_checkpoint.pt"
            torch.save(state, epoch_file)
            torch.save(state, latest_file)

    with open(out / "history.json", "w") as f:
        json.dump({"strategy": "SI", "model_tag": args.model_tag,
                   "args": vars(args), "history": history}, f, indent=2)
    print(f"\nDone. Best MRR: {best_mrr:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned_dir",  default="aligned/qwen3_1.7b")
    parser.add_argument("--model_tag",    default="qwen3_1.7b")
    parser.add_argument("--eeg_dim",      type=int,   default=128)
    parser.add_argument("--llm_dim",      type=int,   default=2048)
    parser.add_argument("--hidden_dim",   type=int,   default=512)
    parser.add_argument("--proj_layers",  type=int,   default=3)
    parser.add_argument("--layer_idx",    type=int,   default=-1)
    parser.add_argument("--batch_size",   type=int,   default=64)
    parser.add_argument("--epochs",       type=int,   default=50)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--temperature",  type=float, default=0.07)
    parser.add_argument("--output_dir",   default="checkpoints/SI/qwen3_1.7b")
    parser.add_argument("--resume_from",  default="none", help="none | latest | /path/to/checkpoint.pt")
    parser.add_argument("--save_every",   type=int, default=1)
    train(parser.parse_args())