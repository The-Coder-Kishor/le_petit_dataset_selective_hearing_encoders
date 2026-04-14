"""
B2 Strategy 2 — Instruction Tuning (IT)
=========================================
EEGProjector + a small LLM decoder head are jointly trained.
The LLM backbone stays mostly frozen; only the cross-attention
projection head (or a small language-model head) is updated.
This is appropriate when the task interface (EEG → text retrieval)
benefits from task-specific adaptation.

On 2×V100 16 GB:
  - Use float16 + gradient checkpointing
  - Keep LLM ≤ 8B with full IT; larger → use LoRA script instead
  - Effective batch via gradient accumulation (acc_steps=4 → eff_bs=32)

Usage:
    python b2_train_IT.py \\
        --aligned_dir aligned/qwen3_1.7b \\
        --model_name Qwen/Qwen3-1.7B \\
        --model_tag qwen3_1.7b \\
        --eeg_dim 128 \\
        --output_dir checkpoints/IT/qwen3_1.7b
"""

import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from transformers import AutoTokenizer, AutoModel
from transformers.modeling_utils import PreTrainedModel
from tqdm.auto import tqdm

from b2_model import EEGDecoderDataset, EEGProjector, contrastive_loss, retrieval_metrics


def enable_llada_compat(model_name: str):
    if "llada" not in model_name.lower():
        return
    if not getattr(torch.nn.Module, "_llada_tied_patch", False) and not hasattr(torch.nn.Module, "all_tied_weights_keys"):
        @property
        def _all_tied_weights_keys(self):
            keys = getattr(self, "_tied_weights_keys", None)
            if keys is None:
                return {}
            if isinstance(keys, dict):
                return keys
            if isinstance(keys, (list, tuple, set)):
                return {k: True for k in keys}
            return {}
        torch.nn.Module.all_tied_weights_keys = _all_tied_weights_keys
    torch.nn.Module._llada_tied_patch = True

    if not getattr(PreTrainedModel, "_llada_finalize_patch", False):
        raw_attr = PreTrainedModel.__dict__.get("_finalize_model_loading")
        is_classmethod = isinstance(raw_attr, classmethod)
        is_staticmethod = isinstance(raw_attr, staticmethod)
        if is_classmethod or is_staticmethod:
            _orig_finalize = raw_attr.__func__
        else:
            _orig_finalize = raw_attr

        def _patched_finalize(*args, **kwargs):
            try:
                return _orig_finalize(*args, **kwargs)
            except TypeError as exc:
                msg = str(exc)
                if "tie_weights" not in msg or "unexpected keyword argument" not in msg:
                    raise
                print("[WARN] Applying tie_weights compatibility fallback for remote model.")

                model = None
                for a in args:
                    if isinstance(a, torch.nn.Module):
                        model = a
                        break
                if model is None:
                    model = kwargs.get("model", None)

                try:
                    if model is not None:
                        model.tie_weights()
                except Exception:
                    pass

                if "loading_info" in kwargs:
                    return kwargs["loading_info"]
                for a in reversed(args):
                    if hasattr(a, "missing_keys"):
                        return a
                return None

        if is_classmethod:
            PreTrainedModel._finalize_model_loading = classmethod(_patched_finalize)
        elif is_staticmethod:
            PreTrainedModel._finalize_model_loading = staticmethod(_patched_finalize)
        else:
            PreTrainedModel._finalize_model_loading = _patched_finalize
        PreTrainedModel._llada_finalize_patch = True


def _resolve_resume_path(resume_from: str, out_dir: Path) -> Path | None:
    if not resume_from or str(resume_from).lower() == "none":
        return None
    if str(resume_from).lower() == "latest":
        p = out_dir / "latest_checkpoint.pt"
        return p if p.exists() else None
    p = Path(resume_from)
    return p if p.exists() else None


class EEGDecoderIT(nn.Module):
    """
    EEGProjector → shared LLM encoder space.
    LLM is loaded in float16, projector in float32.
    Only projector + small LLM head adapter are trained.
    """

    def __init__(self, llm_model, eeg_dim: int, llm_dim: int,
                 hidden_dim: int = 512):
        super().__init__()
        self.llm  = llm_model                            # frozen
        self.proj = EEGProjector(eeg_dim, llm_dim, hidden_dim)
        # Optional: small learned temperature
        self.log_temp = nn.Parameter(torch.tensor([-2.0]))

    def forward(self, eeg: torch.Tensor,
                input_ids=None, attention_mask=None) -> dict:
        proj_eeg = self.proj(eeg)                        # (B, D_llm)

        if input_ids is not None:
            with torch.no_grad():
                out = self.llm(input_ids=input_ids,
                               attention_mask=attention_mask)
                mask = attention_mask.unsqueeze(-1).float()
                llm_emb = (out.last_hidden_state * mask).sum(1) / mask.sum(1)
        else:
            llm_emb = None

        return {"proj_eeg": proj_eeg, "llm_emb": llm_emb,
                "temperature": self.log_temp.exp()}


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out    = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ── Data ───────────────────────────────────────────────────────────────
    train_ds = EEGDecoderDataset(args.aligned_dir, layer_idx=args.layer_idx, split="train")
    val_ds   = EEGDecoderDataset(args.aligned_dir, layer_idx=args.layer_idx, split="val")
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=2)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ── LLM (frozen) ───────────────────────────────────────────────────────
    print(f"Loading LLM: {args.model_name}")
    enable_llada_compat(args.model_name)
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs = dict(
        trust_remote_code=True,
        dtype=torch.float16,
    )
    try:
        llm = AutoModel.from_pretrained(
            args.model_name,
            device_map="auto",
            **load_kwargs,
        )
    except AttributeError as exc:
        if "all_tied_weights_keys" not in str(exc):
            raise
        print("[WARN] Auto device-map failed for this model; retrying without accelerate sharding.")
        try:
            llm = AutoModel.from_pretrained(
                args.model_name,
                device_map=None,
                low_cpu_mem_usage=True,
                **load_kwargs,
            )
        except Exception:
            print("[WARN] Plain load also failed; retrying with the most conservative path.")
            llm = AutoModel.from_pretrained(
                args.model_name,
                device_map=None,
                low_cpu_mem_usage=False,
                **load_kwargs,
            )

    if next(llm.parameters()).device.type != device.type:
        try:
            llm = llm.to(device)
        except Exception as exc:
            print(f"[WARN] Could not move LLM to {device}: {exc}. Keeping current placement.")

    # Freeze all LLM params
    for p in llm.parameters():
        p.requires_grad = False
    # Enable gradient checkpointing to save VRAM
    if hasattr(llm, "gradient_checkpointing_enable"):
        llm.gradient_checkpointing_enable()

    # ── Combined model ─────────────────────────────────────────────────────
    model = EEGDecoderIT(llm, eeg_dim=args.eeg_dim,
                          llm_dim=args.llm_dim, hidden_dim=args.hidden_dim)
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,}")

    opt   = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else torch.amp.GradScaler()

    # Build gallery (LLM embeddings for val segments)
    gallery_llm, gallery_lab = [], []
    for _, llm_emb, lab in tqdm(val_dl, total=len(val_dl), desc="Building val gallery", unit="batch"):
        gallery_llm.append(llm_emb.cpu())
        gallery_lab.append(lab.cpu())
    all_llm = torch.cat(gallery_llm, dim=0)
    all_lab = torch.cat(gallery_lab)

    history = []
    best_mrr = 0.0
    acc_steps = args.acc_steps
    start_epoch = 1
    ckpt_dir = out / "epoch_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resume_path = _resolve_resume_path(args.resume_from, out)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        model.proj.load_state_dict(ckpt["proj"])
        model.log_temp.data.copy_(ckpt["log_temp"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        history = ckpt.get("history", [])
        best_mrr = float(ckpt.get("best_mrr", 0.0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    epoch_pbar = tqdm(range(start_epoch, args.epochs + 1), desc="Training epochs", unit="epoch")
    for epoch in epoch_pbar:
        model.train()
        model.llm.eval()    # keep BN/dropout off in frozen LLM
        train_loss = 0.0
        opt.zero_grad()

        train_pbar = tqdm(train_dl, total=len(train_dl), desc=f"Epoch {epoch:03d} [train]", leave=False, unit="batch")
        for step, (eeg, llm_emb_gt, _) in enumerate(train_pbar):
            eeg        = eeg.to(device)
            llm_emb_gt = llm_emb_gt.to(device)

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                model_out = model(eeg)
                temp = model_out["temperature"]
                loss = contrastive_loss(model_out["proj_eeg"], llm_emb_gt, temp.item())
                loss = loss / acc_steps

            scaler.scale(loss).backward()

            if (step + 1) % acc_steps == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()

            train_loss += loss.item() * acc_steps
            train_pbar.set_postfix(loss=f"{train_loss / (step + 1):.4f}", lr=f"{opt.param_groups[0]['lr']:.2e}")

        train_loss /= len(train_dl)
        sched.step()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Val
        model.eval()
        val_projs = []
        with torch.no_grad():
            val_pbar = tqdm(val_dl, total=len(val_dl), desc=f"Epoch {epoch:03d} [val]", leave=False, unit="batch")
            for eeg, _, _ in val_pbar:
                model_out = model(eeg.to(device))
                val_projs.append(model_out["proj_eeg"].detach().cpu())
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
            torch.save({"proj": model.proj.state_dict(),
                        "log_temp": model.log_temp.data},
                       out / "best_model.pt")
            print(f"  ✓ saved best (MRR={best_mrr:.4f})")

        if (epoch % args.save_every == 0) or (epoch == args.epochs):
            state = {
                "epoch": epoch,
                "best_mrr": best_mrr,
                "history": history,
                "proj": model.proj.state_dict(),
                "log_temp": model.log_temp.data.detach().clone(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
            }
            epoch_file = ckpt_dir / f"epoch_{epoch:03d}.pt"
            latest_file = out / "latest_checkpoint.pt"
            torch.save(state, epoch_file)
            torch.save(state, latest_file)

    with open(out / "history.json", "w") as f:
        json.dump({"strategy": "IT", "model_tag": args.model_tag,
                   "args": vars(args), "history": history}, f, indent=2)
    print(f"\nDone. Best MRR: {best_mrr:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned_dir",  default="aligned/qwen3_1.7b")
    parser.add_argument("--model_name",   default="Qwen/Qwen3-1.7B")
    parser.add_argument("--model_tag",    default="qwen3_1.7b")
    parser.add_argument("--eeg_dim",      type=int,   default=128)
    parser.add_argument("--llm_dim",      type=int,   default=2048)
    parser.add_argument("--hidden_dim",   type=int,   default=512)
    parser.add_argument("--layer_idx",    type=int,   default=-1)
    parser.add_argument("--batch_size",   type=int,   default=8)
    parser.add_argument("--acc_steps",    type=int,   default=4)
    parser.add_argument("--epochs",       type=int,   default=30)
    parser.add_argument("--lr",           type=float, default=1e-4)
    parser.add_argument("--output_dir",   default="checkpoints/IT/qwen3_1.7b")
    parser.add_argument("--resume_from",  default="none", help="none | latest | /path/to/checkpoint.pt")
    parser.add_argument("--save_every",   type=int,   default=1)
    train(parser.parse_args())