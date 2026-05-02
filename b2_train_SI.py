"""
B2 Strategy 1 — Straight Inference (SI)
========================================
The LLM backbone is frozen and the EEG encoder learns a causal-LM prefix
that reconstructs the transcript text for each EEG window.

Usage:
    python b2_train_SI.py \
        --aligned_dir aligned/qwen3_1.7b \
        --model_name Qwen/Qwen3-1.7B \
        --model_tag qwen3_1.7b \
        --eeg_dim 128 \
        --output_dir checkpoints/SI/qwen3_1.7b

VRAM: logits scale with batch × seq_len × vocab. For 11 GB cards (e.g. RTX 2080 Ti)
use ``--batch_size`` 2--4, ``--max_seq_len`` 128--256, and ``--grad_accum_steps``
to recover effective batch size. One process uses a single GPU (set
``CUDA_VISIBLE_DEVICES``); this repo maps parallel jobs to GPUs 0--2 in
``run_b2_pipeline.sh``, leaving GPU 3 free unless you override.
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
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel

from b2_model import EEGDecoderDataset, EEGPrefixDecoder, decoder_lm_loss, get_lm_hidden_size
from b2_llada_compat import enable_llada_compat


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

    # Perf knobs (safe no-ops on older GPUs).
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True  # helps on Ampere+
        except Exception:
            pass
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

    # ── Data ───────────────────────────────────────────────────────────────
    subject_list = None
    if getattr(args, "subjects", None):
        subject_list = [s for s in str(args.subjects).split() if s.strip()]

    train_ds = EEGDecoderDataset(
        args.aligned_dir,
        layer_idx=args.layer_idx,
        subject_list=subject_list,
        split="train",
        include_text=True,
    )
    val_ds   = EEGDecoderDataset(
        args.aligned_dir,
        layer_idx=args.layer_idx,
        subject_list=subject_list,
        split="val",
        include_text=True,
    )
    dl_kw = dict(
        num_workers=int(args.num_workers),
        pin_memory=bool(torch.cuda.is_available()),
    )
    if dl_kw["num_workers"] > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 2
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  **dl_kw)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, **dl_kw)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ── Decoder LLM ────────────────────────────────────────────────────────
    print(f"Loading causal LM: {args.model_name}")
    enable_llada_compat(args.model_name)
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    load_kw = {"trust_remote_code": True, "torch_dtype": dtype}
    llm = None
    # Prefer a causal-LM wrapper when available, but fall back to AutoModel
    # for diffusion-style LLaDA variants (e.g. LLaDA-MoE advertises AutoModel).
    for loader in (AutoModelForCausalLM, AutoModel):
        try:
            try:
                llm = loader.from_pretrained(args.model_name, attn_implementation="sdpa", **load_kw)
            except Exception as exc_sdpa:
                msg = str(exc_sdpa)
                if "scaled_dot_product_attention" in msg or "attn_implementation" in msg:
                    print(f"[WARN] sdpa load failed ({exc_sdpa}); retrying eager attention.")
                    llm = loader.from_pretrained(args.model_name, attn_implementation="eager", **load_kw)
                else:
                    print(f"[WARN] sdpa load failed ({exc_sdpa}); retrying default attention.")
                    llm = loader.from_pretrained(args.model_name, **load_kw)
            break
        except Exception as exc:
            llm = None
            last_exc = exc
    if llm is None:
        raise last_exc
    if next(llm.parameters()).device.type != device.type:
        llm = llm.to(device)
    if hasattr(llm, "gradient_checkpointing_enable"):
        try:
            llm.gradient_checkpointing_enable()
        except ValueError as exc:
            # Some remote architectures (e.g. LLaDA) expose the method but don't support it.
            print(f"[WARN] Gradient checkpointing unavailable for {llm.__class__.__name__}: {exc}")
    if hasattr(llm, "config"):
        llm.config.use_cache = False
    for p in llm.parameters():
        p.requires_grad = False

    hidden_size = get_lm_hidden_size(llm)
    decoder = EEGPrefixDecoder(
        eeg_dim=args.eeg_dim,
        lm_hidden_dim=hidden_size,
        prefix_len=args.prefix_len,
        hidden_dim=args.hidden_dim,
        n_layers=args.proj_layers,
    ).to(device)
    print(f"EEGPrefixDecoder params: {sum(p.numel() for p in decoder.parameters()):,}")

    opt   = torch.optim.AdamW(decoder.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    history = []
    best_val_loss = float("inf")
    start_epoch = 1
    ckpt_dir = out / "epoch_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resume_path = _resolve_resume_path(args.resume_from, out)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        decoder.load_state_dict(ckpt["decoder"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        history = ckpt.get("history", [])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    epoch_pbar = tqdm(range(start_epoch, args.epochs + 1), desc="Training epochs", unit="epoch")
    for epoch in epoch_pbar:
        # ── Train ──────────────────────────────────────────────────────────
        decoder.train()
        train_loss = 0.0
        accum = max(1, int(args.grad_accum_steps))
        opt.zero_grad(set_to_none=True)
        train_pbar = tqdm(train_dl, total=len(train_dl), desc=f"Epoch {epoch:03d} [train]", leave=False, unit="batch")
        for step, (eeg, _, _, texts) in enumerate(train_pbar, start=1):
            eeg = eeg.to(device)
            prefix = decoder(eeg)
            loss = decoder_lm_loss(
                llm,
                tok,
                prefix,
                list(texts),
                pad_token_id=tok.pad_token_id,
                max_length=args.max_seq_len,
            )
            loss = loss / accum
            loss.backward()
            if step % accum == 0 or step == len(train_dl):
                nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            train_loss += loss.item() * accum
            train_pbar.set_postfix(loss=f"{train_loss / step:.4f}", lr=f"{opt.param_groups[0]['lr']:.2e}")
        train_loss /= len(train_dl)
        sched.step()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ── Val ────────────────────────────────────────────────────────────
        decoder.eval()
        val_losses = []
        with torch.no_grad():
            val_pbar = tqdm(val_dl, total=len(val_dl), desc=f"Epoch {epoch:03d} [val]", leave=False, unit="batch")
            for eeg, _, _, texts in val_pbar:
                prefix = decoder(eeg.to(device))
                val_loss = decoder_lm_loss(
                    llm,
                    tok,
                    prefix,
                    list(texts),
                    pad_token_id=tok.pad_token_id,
                    max_length=args.max_seq_len,
                )
                val_losses.append(float(val_loss.item()))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        val_loss = float(sum(val_losses) / max(len(val_losses), 1))
        ppl = float(np.exp(min(val_loss, 20.0)))
        row = {"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val_loss, 4), "ppl": round(ppl, 4)}
        history.append(row)
        epoch_pbar.set_postfix(loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}", ppl=f"{ppl:.2f}")
        print(f"Ep {epoch:03d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  ppl={ppl:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"decoder": decoder.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, out / "best_model.pt")
            print(f"  ✓ saved best (val_loss={best_val_loss:.4f})")

        if (epoch % args.save_every == 0) or (epoch == args.epochs):
            state = {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "history": history,
                "decoder": decoder.state_dict(),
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
    print(f"\nDone. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned_dir",  default="aligned/qwen3_1.7b")
    parser.add_argument("--model_name",   default="Qwen/Qwen3-1.7B")
    parser.add_argument("--model_tag",    default="qwen3_1.7b")
    parser.add_argument("--eeg_dim",      type=int,   default=128)
    parser.add_argument("--llm_dim",      type=int,   default=2048)
    parser.add_argument("--hidden_dim",   type=int,   default=512)
    parser.add_argument("--proj_layers",  type=int,   default=3)
    parser.add_argument("--prefix_len",   type=int,   default=8)
    parser.add_argument("--layer_idx",    type=int,   default=-1)
    parser.add_argument(
        "--subjects",
        default="",
        help='Optional space-separated subset, e.g. "sub-01 sub-02". Empty = all found under aligned_dir.',
    )
    parser.add_argument("--batch_size",   type=int,   default=4)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader workers. Increase if CPU has headroom (common: 4-8).",
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=16,
        help="Micro-batch gradient accumulation (effective batch ≈ batch_size * this).",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=256,
        help="Tokenizer truncation cap; lowers LM logits memory vs full model max length.",
    )
    parser.add_argument("--epochs",       type=int,   default=50)
    parser.add_argument("--lr",           type=float, default=1e-3)
    parser.add_argument("--temperature",  type=float, default=0.07)
    parser.add_argument("--output_dir",   default="checkpoints/SI/qwen3_1.7b")
    parser.add_argument("--resume_from",  default="none", help="none | latest | /path/to/checkpoint.pt")
    parser.add_argument("--save_every",   type=int, default=1)
    train(parser.parse_args())