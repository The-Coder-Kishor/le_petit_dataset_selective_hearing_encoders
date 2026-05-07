"""
B2 Strategy 2 — Instruction Tuning (IT)
=========================================
The EEG prefix decoder is trained jointly with the causal-LM backbone on
transcript text targets, so the language model can adapt to the EEG
conditioning task.

Hardware notes:
  - 2×V100 16 GB: float16 + checkpointing; acc_steps for effective batch.
  - 4×RTX 2080 Ti (11 GB, Turing): prefer fp16 (no fast bf16); small micro-batch,
    ``--max_seq_len`` 256, SDPA if available. Set ``CUDA_VISIBLE_DEVICES`` per job.

Usage:
    python b2_train_IT.py \
        --aligned_dir aligned/qwen3_1.7b \
        --model_name Qwen/Qwen3-1.7B \
        --model_tag qwen3_1.7b \
        --eeg_dim 128 \
        --output_dir checkpoints/IT/qwen3_1.7b
"""

import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.modeling_utils import PreTrainedModel
from tqdm.auto import tqdm

from b2_model import EEGDecoderDataset, EEGPrefixDecoder, decoder_lm_loss, get_lm_hidden_size

try:
    import bitsandbytes as bnb  # type: ignore
except Exception:
    bnb = None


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


def _build_optimizer(parameters, args):
    optimizer_name = str(args.optimizer).lower()
    if optimizer_name in {"adamw8bit", "paged_adamw8bit", "8bit"}:
        if bnb is None:
            print("[WARN] bitsandbytes is unavailable; falling back to torch.optim.AdamW.")
        else:
            optimizer_cls = getattr(bnb.optim, "PagedAdamW8bit", None)
            if optimizer_cls is None:
                optimizer_cls = getattr(bnb.optim, "AdamW8bit", None)
            if optimizer_cls is not None:
                print(f"Using optimizer: {optimizer_cls.__name__}")
                return optimizer_cls(parameters, lr=args.lr, weight_decay=1e-4)
            print("[WARN] bitsandbytes optimizer class missing; falling back to torch.optim.AdamW.")
    return torch.optim.AdamW(parameters, lr=args.lr, weight_decay=1e-4)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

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
    val_ds = EEGDecoderDataset(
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
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **dl_kw)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **dl_kw)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ── Causal LM ─────────────────────────────────────────────────────────
    print(f"Loading causal LM: {args.model_name}")
    enable_llada_compat(args.model_name)
    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if torch.cuda.is_available():
        lm_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        lm_dtype = torch.float32
    load_kwargs = dict(trust_remote_code=True, torch_dtype=lm_dtype)
    try:
        llm = AutoModelForCausalLM.from_pretrained(
            args.model_name, attn_implementation="sdpa", **load_kwargs
        )
    except Exception as exc:
        print(f"[WARN] sdpa load failed ({exc}); retrying default attention.")
        try:
            llm = AutoModelForCausalLM.from_pretrained(args.model_name, **load_kwargs)
        except AttributeError as exc2:
            if "all_tied_weights_keys" not in str(exc2):
                raise
            print("[WARN] Initial load failed; retrying without accelerate sharding.")
            llm = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                device_map=None,
                low_cpu_mem_usage=True,
                **load_kwargs,
            )

    if next(llm.parameters()).device.type != device.type:
        try:
            llm = llm.to(device)
        except Exception as exc:
            print(f"[WARN] Could not move LLM to {device}: {exc}. Keeping current placement.")

    if hasattr(llm, "gradient_checkpointing_enable"):
        llm.gradient_checkpointing_enable()
    if hasattr(llm, "config"):
        llm.config.use_cache = False

    hidden_size = get_lm_hidden_size(llm)
    decoder = EEGPrefixDecoder(
        eeg_dim=args.eeg_dim,
        lm_hidden_dim=hidden_size,
        prefix_len=args.prefix_len,
        hidden_dim=args.hidden_dim,
        n_layers=args.proj_layers,
    ).to(device)
    print(f"EEGPrefixDecoder params: {sum(p.numel() for p in decoder.parameters()):,}")

    trainable = [p for p in list(llm.parameters()) + list(decoder.parameters()) if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,}")

    opt = _build_optimizer(trainable, args)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_grad_scaler = torch.cuda.is_available() and lm_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None

    history = []
    best_val_loss = float("inf")
    no_improve_epochs = 0
    acc_steps = args.acc_steps
    start_epoch = 1
    ckpt_dir = out / "epoch_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resume_path = _resolve_resume_path(args.resume_from, out)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        decoder.load_state_dict(ckpt["decoder"])
        if "llm" in ckpt:
            llm.load_state_dict(ckpt["llm"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        if scaler is not None and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        history = ckpt.get("history", [])
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    epoch_pbar = tqdm(range(start_epoch, args.epochs + 1), desc="Training epochs", unit="epoch")
    for epoch in epoch_pbar:
        llm.train()
        decoder.train()
        train_loss = 0.0
        opt.zero_grad()

        train_pbar = tqdm(train_dl, total=len(train_dl), desc=f"Epoch {epoch:03d} [train]", leave=False, unit="batch")
        for step, (eeg, _, _, texts) in enumerate(train_pbar):
            eeg = eeg.to(device)

            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available(), dtype=lm_dtype if torch.cuda.is_available() else None):
                prefix = decoder(eeg)
                loss = decoder_lm_loss(
                    llm,
                    tok,
                    prefix,
                    list(texts),
                    pad_token_id=tok.pad_token_id,
                    max_length=args.max_seq_len,
                )
                loss = loss / acc_steps

            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % acc_steps == 0:
                if scaler is not None:
                    scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                if scaler is not None:
                    scaler.update()
                opt.zero_grad()

            train_loss += loss.item() * acc_steps
            train_pbar.set_postfix(loss=f"{train_loss / (step + 1):.4f}", lr=f"{opt.param_groups[0]['lr']:.2e}")

        train_loss /= len(train_dl)
        sched.step()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Val
        llm.eval()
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

        val_loss = float(sum(val_losses) / max(len(val_losses), 1))
        ppl = float(np.exp(min(val_loss, 20.0)))

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "ppl": round(ppl, 4),
        }
        history.append(row)
        epoch_pbar.set_postfix(loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}", ppl=f"{ppl:.2f}")
        print(f"Ep {epoch:03d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  ppl={ppl:.2f}")

        if val_loss < (best_val_loss - float(args.early_stop_min_delta)):
            best_val_loss = val_loss
            no_improve_epochs = 0
            torch.save({"decoder": decoder.state_dict(), "llm": llm.state_dict()}, out / "best_model.pt")
            print(f"  ✓ saved best (val_loss={best_val_loss:.4f})")
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= max(0, int(args.early_stop_patience)):
                print(
                    f"  ⏹ early stopping after {no_improve_epochs} epochs without val_loss improvement "
                    f"(patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta})"
                )
                break

        if (epoch % args.save_every == 0) or (epoch == args.epochs):
            state = {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "history": history,
                "decoder": decoder.state_dict(),
                "llm": llm.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
            }
            if scaler is not None:
                state["scaler"] = scaler.state_dict()
            epoch_file = ckpt_dir / f"epoch_{epoch:03d}.pt"
            latest_file = out / "latest_checkpoint.pt"
            torch.save(state, epoch_file)
            torch.save(state, latest_file)

    with open(out / "history.json", "w") as f:
        json.dump({"strategy": "IT", "model_tag": args.model_tag,
                   "args": vars(args), "history": history}, f, indent=2)
    print(f"\nDone. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned_dir", default="aligned/qwen3_1.7b")
    parser.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--model_tag", default="qwen3_1.7b")
    parser.add_argument("--eeg_dim", type=int, default=128)
    parser.add_argument("--llm_dim", type=int, default=2048, help="Legacy compatibility; no longer used.")
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--layer_idx", type=int, default=-1)
    parser.add_argument(
        "--subjects",
        default="",
        help='Optional space-separated subset, e.g. "sub-01 sub-02". Empty = all found under aligned_dir.',
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader workers. Increase if CPU has headroom (common: 4-8).",
    )
    parser.add_argument("--acc_steps", type=int, default=8)
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=256,
        help="Tokenizer truncation for LM targets (lowers logits memory).",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--proj_layers", type=int, default=3)
    parser.add_argument("--prefix_len", type=int, default=8)
    parser.add_argument("--optimizer", default="adamw8bit", help="adamw8bit | adamw")
    parser.add_argument("--early_stop_patience", type=int, default=3)
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0)
    parser.add_argument("--output_dir", default="checkpoints/IT/qwen3_1.7b")
    parser.add_argument("--resume_from", default="none", help="none | latest | /path/to/checkpoint.pt")
    parser.add_argument("--save_every", type=int, default=1)
    train(parser.parse_args())


