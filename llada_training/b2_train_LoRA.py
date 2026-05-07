"""
B2 Strategy 3 — LoRA / QLoRA Adaptation
==========================================
Adds trainable LoRA adapters to the LLM's attention projections.
QLoRA is activated automatically for models ≥ 8B (4-bit quantization)
to fit within 2×V100 16 GB.

Model-size guidance for 2×V100 (32 GB combined):
  ≤ 4B   → LoRA  float16,  rank 16
  8B     → QLoRA 4-bit,    rank 16
  14B    → QLoRA 4-bit,    rank 8   (tight, use batch_size=1 acc_steps=16)
  32B    → OOM on 2×V100; skip or use CPU offload

Install:
    pip install peft bitsandbytes accelerate

Usage:
    python b2_train_LoRA.py \\
        --aligned_dir aligned/qwen3_1.7b \\
        --model_name Qwen/Qwen3-1.7B \\
        --model_tag qwen3_1.7b \\
        --lora_rank 16 \\
        --use_qlora false \\
        --output_dir checkpoints/LoRA/qwen3_1.7b

    # For 8B model (QLoRA)
    python b2_train_LoRA.py \\
        --model_name Qwen/Qwen3-8B \\
        --model_tag qwen3_8b \\
        --lora_rank 16 \\
        --use_qlora true \\
        --batch_size 2 --acc_steps 8
"""

import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.modeling_utils import PreTrainedModel
from peft import LoraConfig, get_peft_model, TaskType, get_peft_model_state_dict, set_peft_model_state_dict
from tqdm.auto import tqdm
import numpy as np
from b2_model import EEGDecoderDataset, EEGPrefixDecoder, decoder_lm_loss, get_lm_hidden_size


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


def _restore_early_stopping_state(ckpt: dict, history: list[dict], default_best: float) -> tuple[float, int]:
    best_val_loss = float(ckpt.get("best_val_loss", default_best))
    no_improve = int(ckpt.get("epochs_without_improvement", 0))
    if history and "epochs_without_improvement" not in ckpt:
        best_val_loss = float("inf")
        no_improve = 0
        for row in history:
            val_loss = float(row.get("val_loss", float("inf")))
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
            else:
                no_improve += 1
    return best_val_loss, no_improve


def load_model_with_lora(model_name: str, lora_rank: int, use_qlora: bool,
                          target_modules: list):
    """Load LLM with LoRA or QLoRA adapters."""
    enable_llada_compat(model_name)
    bnb_config = None
    if use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        print("  QLoRA: 4-bit quantization enabled")

    load_kwargs = dict(
        trust_remote_code=True,
        quantization_config=bnb_config,
        dtype=torch.float16 if not use_qlora else None,
    )

    try:
        if use_qlora:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                low_cpu_mem_usage=True,
                **load_kwargs,
            )
        else:
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    attn_implementation="sdpa",
                    device_map="auto",
                    low_cpu_mem_usage=True,
                    **load_kwargs,
                )
            except Exception as exc:
                print(f"[WARN] sdpa load failed ({exc}); retrying without sdpa using auto device map.")
                model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                    **load_kwargs,
                )
    except AttributeError as exc:
        if "all_tied_weights_keys" not in str(exc):
            raise
        print("[WARN] Auto device-map failed for this model; retrying without accelerate sharding.")
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map=None,
                low_cpu_mem_usage=True,
                **load_kwargs,
            )
        except Exception:
            print("[WARN] Plain load also failed; retrying with the most conservative path.")
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map=None,
                low_cpu_mem_usage=False,
                **load_kwargs,
            )

    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()     # needed for gradient checkpointing + PEFT
        except Exception as exc:
            print(f"[WARN] gradient_checkpointing_enable not supported for this model: {exc}; continuing without checkpointing.")

    if hasattr(model, "config"):
        # LLaDA's config may not define use_cache, but its forward path reads it.
        # Set it explicitly so PEFT/accelerate forwards do not crash.
        if not hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        else:
            model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out    = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    use_qlora = str(args.use_qlora).lower() == "true"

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
    else:
        # When num_workers=0, disable pinned memory to reduce system RAM pressure
        dl_kw["pin_memory"] = False
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  **dl_kw)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, **dl_kw)
    print(f"Train: {len(train_ds)}  |  Val: {len(val_ds)}")

    # ── LLM + LoRA ─────────────────────────────────────────────────────────
    target_modules = args.target_modules.split(",")
    llm = load_model_with_lora(args.model_name, args.lora_rank,
                                use_qlora, target_modules)

    tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # ── EEG prefix decoder ────────────────────────────────────────────────
    hidden_size = get_lm_hidden_size(llm)
    decoder = EEGPrefixDecoder(
        eeg_dim=args.eeg_dim,
        lm_hidden_dim=hidden_size,
        prefix_len=args.prefix_len,
        hidden_dim=args.hidden_dim,
        n_layers=args.proj_layers,
    ).to(device)

    # Collect trainable params (LoRA + decoder)
    lora_params = [p for p in llm.parameters()    if p.requires_grad]
    proj_params = [p for p in decoder.parameters() if p.requires_grad]
    print(f"LoRA params: {sum(p.numel() for p in lora_params):,}  "
          f"| Decoder params: {sum(p.numel() for p in proj_params):,}")

    opt = torch.optim.AdamW(
        [{"params": proj_params, "lr": args.lr_proj},
         {"params": lora_params, "lr": args.lr_lora}],
        weight_decay=1e-4,
    )
    sched  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    history  = []
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    start_epoch = 1
    ckpt_dir = out / "epoch_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    resume_path = _resolve_resume_path(args.resume_from, out)
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device)
        decoder.load_state_dict(ckpt["decoder"])
        set_peft_model_state_dict(llm, ckpt["lora"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        history = ckpt.get("history", [])
        best_val_loss, epochs_without_improvement = _restore_early_stopping_state(ckpt, history, float("inf"))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch}")

    patience = max(0, int(getattr(args, "early_stopping_patience", 0)))
    if patience > 0:
        print(f"Early stopping: enabled (patience={patience})")
    else:
        print("Early stopping: disabled")

    epoch_pbar = tqdm(range(start_epoch, args.epochs + 1), desc="Training epochs", unit="epoch")
    for epoch in epoch_pbar:
        llm.train(); decoder.train()
        train_loss = 0.0
        opt.zero_grad()

        train_pbar = tqdm(train_dl, total=len(train_dl), desc=f"Epoch {epoch:03d} [train]", leave=False, unit="batch")
        for step, (eeg, _, _, texts) in enumerate(train_pbar):
            eeg        = eeg.to(device)

            with torch.cuda.amp.autocast():
                prefix = decoder(eeg)
                loss     = decoder_lm_loss(
                    llm,
                    tok,
                    prefix,
                    list(texts),
                    pad_token_id=tok.pad_token_id,
                    max_length=args.max_seq_len,
                )
                loss     = loss / args.acc_steps

            scaler.scale(loss).backward()

            if (step + 1) % args.acc_steps == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(proj_params + lora_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()

            train_loss += loss.item() * args.acc_steps
            train_pbar.set_postfix(loss=f"{train_loss / (step + 1):.4f}", lr_proj=f"{opt.param_groups[0]['lr']:.2e}", lr_lora=f"{opt.param_groups[1]['lr']:.2e}")

        train_loss /= len(train_dl)
        sched.step()

        # Val
        llm.eval(); decoder.eval()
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

        row = {"epoch": epoch, "train_loss": round(train_loss, 4),
               "val_loss": round(val_loss, 4), "ppl": round(ppl, 4)}
        history.append(row)
        epoch_pbar.set_postfix(loss=f"{train_loss:.4f}", val_loss=f"{val_loss:.4f}", ppl=f"{ppl:.2f}")
        print(f"Ep {epoch:03d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  ppl={ppl:.2f}")

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            llm.save_pretrained(str(out / "lora_adapter"))
            torch.save({"decoder": decoder.state_dict(), "lora": get_peft_model_state_dict(llm)}, out / "best_model.pt")
            print(f"  ✓ saved best (val_loss={best_val_loss:.4f})")
        else:
            epochs_without_improvement += 1

        stop_now = patience > 0 and epochs_without_improvement >= patience
        if stop_now:
            print(f"  [EARLY STOP] no val_loss improvement for {epochs_without_improvement} epoch(s); stopping.")

        if (epoch % args.save_every == 0) or (epoch == args.epochs) or stop_now:
            state = {
                "epoch": epoch,
                "best_val_loss": best_val_loss,
                "epochs_without_improvement": epochs_without_improvement,
                "history": history,
                "decoder": decoder.state_dict(),
                "lora": get_peft_model_state_dict(llm),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "scaler": scaler.state_dict(),
            }
            epoch_file = ckpt_dir / f"epoch_{epoch:03d}.pt"
            latest_file = out / "latest_checkpoint.pt"
            torch.save(state, epoch_file)
            torch.save(state, latest_file)

        if stop_now:
            break

    with open(out / "history.json", "w") as f:
        json.dump({"strategy": "QLoRA" if use_qlora else "LoRA",
                   "model_tag": args.model_tag,
                   "lora_rank": args.lora_rank,
                   "args": vars(args), "history": history}, f, indent=2)
    print(f"\nDone. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned_dir",     default="aligned/qwen3_1.7b")
    parser.add_argument("--model_name",      default="Qwen/Qwen3-1.7B")
    parser.add_argument("--model_tag",       default="qwen3_1.7b")
    parser.add_argument("--eeg_dim",         type=int,   default=128)
    parser.add_argument("--hidden_dim",      type=int,   default=512)
    parser.add_argument("--layer_idx",       type=int,   default=-1)
    parser.add_argument(
        "--subjects",
        default="",
        help='Optional space-separated subset, e.g. "sub-01 sub-02". Empty = all found under aligned_dir.',
    )
    parser.add_argument("--lora_rank",       type=int,   default=16)
    # Common attention projection names across Qwen3/Llama/LLaDA
    parser.add_argument("--target_modules",  default="q_proj,k_proj,v_proj,o_proj")
    parser.add_argument("--use_qlora",       default="false")
    parser.add_argument("--batch_size",      type=int,   default=4)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="DataLoader workers. Increase if CPU has headroom (common: 4-8).",
    )
    parser.add_argument("--acc_steps",       type=int,   default=8)
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=256,
        help="Tokenizer truncation for LM targets (lowers logits memory).",
    )
    parser.add_argument("--epochs",          type=int,   default=30)
    parser.add_argument("--lr_proj",         type=float, default=1e-3)
    parser.add_argument("--lr_lora",         type=float, default=2e-4)
    parser.add_argument("--proj_layers",     type=int,   default=3)
    parser.add_argument("--prefix_len",      type=int,   default=8)
    parser.add_argument("--output_dir",      default="checkpoints/LoRA/qwen3_1.7b")
    parser.add_argument("--resume_from",     default="none", help="none | latest | /path/to/checkpoint.pt")
    parser.add_argument("--save_every",      type=int, default=1)
    parser.add_argument("--early_stopping_patience", type=int, default=0,
                        help="Stop after this many consecutive epochs without val_loss improvement. 0 disables.")
    train(parser.parse_args())
