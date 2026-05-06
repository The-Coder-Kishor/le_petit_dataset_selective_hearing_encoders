"""
B2 — Full checkpoint evaluation
===============================
Evaluates trained SI / IT / LoRA checkpoints without assuming a projector-only
state dict.

What it does:
    - Loads the training checkpoint structure written by b2_train_SI.py,
        b2_train_IT.py, and b2_train_LoRA.py.
    - Reports training-history stats from history.json (best epoch, train_loss,
        val_loss, ppl).
    - Computes text-generation metrics (ROUGE / BLEU / optional METEOR) from the
        trained decoder checkpoints.
    - Optionally computes retrieval metrics (top1 / top5 / top10 / MRR) if you
        point it at a separate projector checkpoint that is actually compatible
        with b2_model.EEGProjector.

This script is intentionally separate from b2_evaluate.py because the training
artifacts in this repo are not projector-only state dicts.

Important limitation:
    A decoder checkpoint does not, by itself, define retrieval top-k or MRR.
    Those metrics require a ranking problem over a candidate embedding pool.
    In this repo, that ranking path is implemented for projector checkpoints, not
    for the decoder-only generation checkpoints.

Usage examples:
    # Evaluate one trained checkpoint directory
    python b2_full_evaluate.py \
        --checkpoint_dir checkpoints/LoRA/qwen3_1.7b \
        --aligned_dir aligned/qwen3_1.7b \
        --model_name Qwen/Qwen3-1.7B \
        --split test

    # Evaluate and also attempt retrieval scoring from a projector checkpoint
    python b2_full_evaluate.py \
        --checkpoint_dir checkpoints/SI/qwen3_1.7b \
        --retrieval_checkpoint checkpoints/projector/qwen3_1.7b \
        --aligned_dir aligned/qwen3_1.7b \
        --model_name Qwen/Qwen3-1.7B

Outputs:
    <checkpoint_dir>/full_eval_<split>.json
    <checkpoint_dir>/full_eval_<split>.csv
    <checkpoint_dir>/retrieval_eval_<split>.json   (only if retrieval ran)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from b2_llada_compat import enable_llada_compat
from b2_model import EEGDecoderDataset, EEGPrefixDecoder, EEGProjector, get_lm_hidden_size, retrieval_metrics


def _load_metrics():
    try:
        import evaluate  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing dependency for text metrics. Install with:\n"
            "  pip install evaluate sacrebleu rouge-score nltk\n"
            f"Original import error: {type(e).__name__}: {e}"
        )

    rouge = evaluate.load("rouge")
    sacrebleu = evaluate.load("sacrebleu")
    meteor = None
    try:
        meteor = evaluate.load("meteor")
    except Exception:
        meteor = None
    return rouge, sacrebleu, meteor


def _compute_text_metrics(preds: list[str], refs: list[str]) -> dict[str, float]:
    rouge, sacrebleu, meteor = _load_metrics()

    preds = [str(p).strip() for p in preds]
    refs = [str(r).strip() for r in refs]
    refs_nested = [[r] for r in refs]

    out: dict[str, float] = {}

    rouge_res = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
    for k in ("rouge1", "rouge2", "rougeL", "rougeLsum"):
        if k in rouge_res and rouge_res[k] is not None:
            out[k] = float(rouge_res[k])

    bleu_res = sacrebleu.compute(predictions=preds, references=refs_nested)
    if "score" in bleu_res:
        out["sacrebleu"] = float(bleu_res["score"])

    if meteor is not None:
        try:
            meteor_res = meteor.compute(predictions=preds, references=refs)
            if "meteor" in meteor_res:
                out["meteor"] = float(meteor_res["meteor"])
        except Exception:
            pass

    return out


def _find_checkpoint_file(checkpoint_dir: Path) -> Path:
    for name in ("best_model.pt", "latest_checkpoint.pt", "epoch_001.pt"):
        p = checkpoint_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find a checkpoint in {checkpoint_dir}")


def _load_history_metadata(checkpoint_dir: Path) -> dict[str, Any]:
    history_file = checkpoint_dir / "history.json"
    if not history_file.exists():
        return {}
    try:
        with open(history_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _summarize_history(metadata: dict[str, Any]) -> dict[str, Any]:
    history = metadata.get("history", []) if isinstance(metadata, dict) else []
    if not history:
        return {}

    best = max(history, key=lambda row: row.get("val_loss", row.get("mrr", 0.0)))
    summary = {
        "strategy": metadata.get("strategy"),
        "model_tag": metadata.get("model_tag"),
        "best_epoch": best.get("epoch"),
        "train_loss": best.get("train_loss"),
        "val_loss": best.get("val_loss"),
        "ppl": best.get("ppl"),
        "history_len": len(history),
    }
    return summary


def _load_lm_and_tokenizer(model_name: str, device: torch.device, torch_dtype: torch.dtype):
    enable_llada_compat(model_name)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    ).to(device)
    if hasattr(llm, "config"):
        llm.config.use_cache = True
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False
    return llm, tok


def _load_lora_model(
    *,
    model_name: str,
    device: torch.device,
    torch_dtype: torch.dtype,
    ckpt: dict[str, Any],
    lora_rank: int,
    target_modules: list[str],
):
    enable_llada_compat(model_name)
    try:
        from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "LoRA evaluation requires `peft`. Install with:\n"
            "  pip install peft\n"
            f"Original import error: {type(e).__name__}: {e}"
        )

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    ).to(device)
    if hasattr(base, "config"):
        base.config.use_cache = True

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_rank * 2,
        target_modules=target_modules,
        lora_dropout=0.0,
        bias="none",
    )
    llm = get_peft_model(base, lora_cfg)
    if "lora" not in ckpt:
        raise KeyError("LoRA checkpoint missing key 'lora'")
    set_peft_model_state_dict(llm, ckpt["lora"])

    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False
    return llm, tok


@torch.no_grad()
def _generate_from_prefix(
    *,
    llm,
    tok,
    prefix: torch.Tensor,
    max_new_tokens: int,
    num_beams: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
):
    bos_id = tok.bos_token_id
    if bos_id is None:
        bos_id = tok.eos_token_id
    if bos_id is None:
        raise RuntimeError("Tokenizer has neither bos_token_id nor eos_token_id.")

    bos = torch.full((prefix.shape[0], 1), int(bos_id), device=prefix.device, dtype=torch.long)
    bos_emb = llm.get_input_embeddings()(bos)
    prefix = prefix.to(device=bos_emb.device, dtype=bos_emb.dtype)

    inputs_embeds = torch.cat([prefix, bos_emb], dim=1)
    attn = torch.ones((inputs_embeds.shape[0], inputs_embeds.shape[1]), device=inputs_embeds.device, dtype=torch.long)

    gen_ids = llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )

    start = prefix.shape[1] + 1
    gen_text = tok.batch_decode(gen_ids[:, start:], skip_special_tokens=True)
    return [t.strip() for t in gen_text]


def _infer_prefix_decoder_args(metadata: dict[str, Any], args: argparse.Namespace) -> dict[str, int]:
    train_args = metadata.get("args", {}) if isinstance(metadata, dict) else {}
    return {
        "eeg_dim": int(train_args.get("eeg_dim", args.eeg_dim)),
        "hidden_dim": int(train_args.get("hidden_dim", args.hidden_dim)),
        "prefix_len": int(train_args.get("prefix_len", args.prefix_len)),
        "n_layers": int(train_args.get("proj_layers", args.proj_layers)),
    }


def evaluate_text(args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_path = _find_checkpoint_file(ckpt_dir)
    ckpt = torch.load(ckpt_path, map_location=device)
    metadata = _load_history_metadata(ckpt_dir)

    if "strategy" in metadata:
        strategy = str(metadata["strategy"]).upper()
    else:
        strategy = str(args.strategy).upper()

    history_summary = _summarize_history(metadata)

    ds = EEGDecoderDataset(
        args.aligned_dir,
        layer_idx=args.layer_idx,
        split=args.split,
        include_text=True,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    prefix_cfg = _infer_prefix_decoder_args(metadata, args)
    llm = None
    tok = None

    if strategy == "SI":
        llm, tok = _load_lm_and_tokenizer(args.model_name, device, torch_dtype)
        hidden = get_lm_hidden_size(llm)
        decoder = EEGPrefixDecoder(
            eeg_dim=prefix_cfg["eeg_dim"],
            lm_hidden_dim=hidden,
            prefix_len=prefix_cfg["prefix_len"],
            hidden_dim=prefix_cfg["hidden_dim"],
            n_layers=prefix_cfg["n_layers"],
        ).to(device)
        if "decoder" not in ckpt:
            raise KeyError("Checkpoint missing key 'decoder'")
        decoder.load_state_dict(ckpt["decoder"])
        decoder.eval()
        for p in decoder.parameters():
            p.requires_grad = False
    elif strategy == "IT":
        llm, tok = _load_lm_and_tokenizer(args.model_name, device, torch_dtype)
        hidden = get_lm_hidden_size(llm)
        decoder = EEGPrefixDecoder(
            eeg_dim=prefix_cfg["eeg_dim"],
            lm_hidden_dim=hidden,
            prefix_len=prefix_cfg["prefix_len"],
            hidden_dim=prefix_cfg["hidden_dim"],
            n_layers=prefix_cfg["n_layers"],
        ).to(device)
        if "decoder" not in ckpt:
            raise KeyError("Checkpoint missing key 'decoder'")
        decoder.load_state_dict(ckpt["decoder"])
        if "llm" in ckpt:
            llm.load_state_dict(ckpt["llm"])
        decoder.eval()
        for p in decoder.parameters():
            p.requires_grad = False
    elif strategy in {"LORA", "QLORA"}:
        base_llm, _ = _load_lm_and_tokenizer(args.model_name, device, torch_dtype)
        hidden = get_lm_hidden_size(base_llm)
        del base_llm
        decoder = EEGPrefixDecoder(
            eeg_dim=prefix_cfg["eeg_dim"],
            lm_hidden_dim=hidden,
            prefix_len=prefix_cfg["prefix_len"],
            hidden_dim=prefix_cfg["hidden_dim"],
            n_layers=prefix_cfg["n_layers"],
        ).to(device)
        if "decoder" not in ckpt:
            raise KeyError("Checkpoint missing key 'decoder'")
        decoder.load_state_dict(ckpt["decoder"])
        lora_rank = int(metadata.get("lora_rank", args.lora_rank))
        target_modules = [m.strip() for m in str(args.target_modules).split(",") if m.strip()]
        llm, tok = _load_lora_model(
            model_name=args.model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            lora_rank=lora_rank,
            target_modules=target_modules,
        )
        decoder.eval()
        for p in decoder.parameters():
            p.requires_grad = False
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    preds: list[str] = []
    refs: list[str] = []
    rows: list[dict[str, str]] = []

    seen = 0
    pbar = tqdm(dl, total=len(dl), desc=f"Text eval [{strategy}|{args.split}]", unit="batch")
    for eeg, _, _, text in pbar:
        eeg = eeg.to(device)
        ref_batch = [str(t) for t in text]

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            prefix = decoder(eeg)
            pred_batch = _generate_from_prefix(
                llm=llm,
                tok=tok,
                prefix=prefix,
                max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams,
                do_sample=bool(args.do_sample),
                temperature=float(args.temperature),
                top_p=float(args.top_p),
            )

        preds.extend(pred_batch)
        refs.extend(ref_batch)
        for pr, rf in zip(pred_batch, ref_batch):
            rows.append({"pred": pr, "ref": rf})

        seen += len(ref_batch)
        if args.limit and seen >= int(args.limit):
            break

    if args.limit:
        preds = preds[: int(args.limit)]
        refs = refs[: int(args.limit)]
        rows = rows[: int(args.limit)]

    metrics = _compute_text_metrics(preds, refs)
    all_metrics = {**history_summary, **metrics}
    out_json = ckpt_dir / f"full_eval_{args.split}.json"
    payload = {
        "strategy": strategy,
        "model_name": args.model_name,
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_file": str(ckpt_path),
        "aligned_dir": args.aligned_dir,
        "split": args.split,
        "n": len(preds),
        "history": history_summary,
        "metrics": {k: (round(float(v), 6) if isinstance(v, (int, float)) else v) for k, v in all_metrics.items()},
        "gen_args": {
            "max_new_tokens": int(args.max_new_tokens),
            "num_beams": int(args.num_beams),
            "do_sample": bool(args.do_sample),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    try:
        import pandas as pd  # type: ignore

        out_csv = ckpt_dir / f"full_eval_{args.split}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    except Exception:
        pass

    if history_summary:
        print("\nTraining history:")
        for k in ("best_epoch", "train_loss", "val_loss", "ppl", "history_len"):
            if k in history_summary:
                print(f"  {k:10s}: {history_summary[k]}")

    print("\nText metrics:")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"\nSaved → {out_json}")


def evaluate_retrieval(args: argparse.Namespace):
    if not args.retrieval_checkpoint:
        return None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = Path(args.retrieval_checkpoint)
    ckpt_path = _find_checkpoint_file(ckpt_dir)
    ckpt = torch.load(ckpt_path, map_location=device)
    metadata = _load_history_metadata(ckpt_dir)

    if "proj" not in ckpt:
        raise KeyError(
            "Retrieval scoring currently requires a projector checkpoint with key 'proj'. "
            "The trained SI/IT/LoRA checkpoints in this repo only store 'decoder' (and optionally 'llm' / 'lora')."
        )

    test_ds = EEGDecoderDataset(args.aligned_dir, layer_idx=args.layer_idx, split=args.split)
    test_dl = DataLoader(test_ds, batch_size=64, shuffle=False)

    llm = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).to(device)
    hidden = get_lm_hidden_size(llm)

    proj = EEGProjector(args.eeg_dim, hidden).to(device)
    proj.load_state_dict(ckpt["proj"])
    proj.eval()

    gallery_llm, gallery_lab = [], []
    for _, llm_emb, lab in tqdm(test_dl, total=len(test_dl), desc="Building test gallery", unit="batch"):
        gallery_llm.append(llm_emb)
        gallery_lab.append(lab)
    all_llm = torch.cat(gallery_llm).to(device)
    all_lab = torch.cat(gallery_lab)

    projs = []
    with torch.no_grad():
        for eeg, _, _ in tqdm(test_dl, total=len(test_dl), desc="Projecting EEG (test)", unit="batch"):
            projs.append(proj(eeg.to(device)))
    projs = torch.cat(projs, dim=0)

    metrics = retrieval_metrics(projs, all_llm, all_lab.to(device), ks=(1, 5, 10, 20))
    out_json = ckpt_dir / f"retrieval_eval_{args.split}.json"
    payload = {
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_file": str(ckpt_path),
        "aligned_dir": args.aligned_dir,
        "split": args.split,
        "strategy": metadata.get("strategy", args.strategy),
        "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nRetrieval metrics:")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"\nSaved → {out_json}")
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_dir", required=True, help="Trained SI / IT / LoRA checkpoint directory")
    p.add_argument("--retrieval_checkpoint", default=None, help="Optional projector checkpoint directory for top-k/MRR")
    p.add_argument("--strategy", choices=["SI", "IT", "LoRA", "QLoRA"], default="SI")
    p.add_argument("--aligned_dir", default="aligned/qwen3_1.7b")
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")

    p.add_argument("--eeg_dim", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--proj_layers", type=int, default=3)
    p.add_argument("--prefix_len", type=int, default=8)
    p.add_argument("--layer_idx", type=int, default=-1)

    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj")

    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--do_sample", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--limit", type=int, default=0, help="If >0, evaluate only first N examples")

    args = p.parse_args()
    evaluate_text(args)
    if args.retrieval_checkpoint:
        evaluate_retrieval(args)
