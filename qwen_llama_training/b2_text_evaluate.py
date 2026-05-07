"""
B2 — Text generation evaluation (ROUGE/BLEU/...)
================================================
Evaluates SI / IT / (Q)LoRA decoders by generating transcript text
conditioned on EEG prefixes and comparing to ground-truth segment text.

This complements `b2_evaluate.py` which currently evaluates retrieval metrics.

Usage:
  python b2_text_evaluate.py ^
    --strategy SI ^
    --checkpoint_dir checkpoints/SI/qwen3_1.7b ^
    --aligned_dir aligned/qwen3_1.7b ^
    --model_name Qwen/Qwen3-1.7B

Outputs:
  <checkpoint_dir>/text_eval_<split>.json
  <checkpoint_dir>/text_eval_<split>.csv
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from b2_model import EEGDecoderDataset, EEGPrefixDecoder, get_lm_hidden_size
from b2_llada_compat import enable_llada_compat


def _load_metrics():
    """
    Prefer HuggingFace `evaluate` for canonical metrics.
    Falls back to a clear error message if not installed.
    """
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
    # `sacrebleu` expects list-of-references per prediction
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
    for name in ("best_model.pt", "best_projector.pt", "latest_checkpoint.pt"):
        p = checkpoint_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find checkpoint in {checkpoint_dir}")


def _load_si_or_it_model(
    *,
    model_name: str,
    device: torch.device,
    torch_dtype: torch.dtype,
    ckpt: dict[str, Any] | None,
    load_llm_state: bool,
):
    enable_llada_compat(model_name)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
    )
    llm = llm.to(device)

    if load_llm_state and ckpt is not None and "llm" in ckpt:
        llm.load_state_dict(ckpt["llm"])

    if hasattr(llm, "config"):
        llm.config.use_cache = True  # generation path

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
        from peft import LoraConfig, get_peft_model, TaskType, set_peft_model_state_dict  # type: ignore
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
        lora_dropout=0.0,  # eval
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
    prefix: torch.Tensor,  # (B, P, H)
    max_new_tokens: int,
    num_beams: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
):
    # Add a single BOS (or EOS) token embedding so generation has a concrete start token.
    bos_id = tok.bos_token_id
    if bos_id is None:
        bos_id = tok.eos_token_id
    if bos_id is None:
        raise RuntimeError("Tokenizer has neither bos_token_id nor eos_token_id.")

    bos = torch.full((prefix.shape[0], 1), int(bos_id), device=prefix.device, dtype=torch.long)
    bos_emb = llm.get_input_embeddings()(bos)

    # IMPORTANT: match dtype/device with the LM embeddings
    prefix = prefix.to(device=bos_emb.device, dtype=bos_emb.dtype)

    inputs_embeds = torch.cat([prefix, bos_emb], dim=1)  # (B, P+1, H)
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

    # `generate` returns token IDs including a dummy prefix length. We only decode newly generated tokens.
    start = prefix.shape[1] + 1
    gen_text = tok.batch_decode(gen_ids[:, start:], skip_special_tokens=True)
    return [t.strip() for t in gen_text]


def evaluate_text(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_path = _find_checkpoint_file(ckpt_dir)
    ckpt = torch.load(ckpt_path, map_location=device) if ckpt_path.suffix == ".pt" else None

    # Dataset provides ground-truth segment text via segments.json
    ds = EEGDecoderDataset(
        args.aligned_dir,
        layer_idx=args.layer_idx,
        split=args.split,
        include_text=True,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    # Load model
    strategy = str(args.strategy).upper()
    if strategy in ("SI",):
        llm, tok = _load_si_or_it_model(
            model_name=args.model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            load_llm_state=False,
        )
    elif strategy in ("IT",):
        llm, tok = _load_si_or_it_model(
            model_name=args.model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            load_llm_state=True,
        )
    elif strategy in ("LORA", "QLORA"):
        llm, tok = _load_lora_model(
            model_name=args.model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            lora_rank=int(args.lora_rank),
            target_modules=[m.strip() for m in args.target_modules.split(",") if m.strip()],
        )
    else:
        raise ValueError(f"Unknown strategy: {args.strategy}")

    # Load EEG prefix decoder
    hidden = get_lm_hidden_size(llm)
    decoder = EEGPrefixDecoder(
        eeg_dim=args.eeg_dim,
        lm_hidden_dim=hidden,
        prefix_len=args.prefix_len,
        hidden_dim=args.hidden_dim,
        n_layers=args.proj_layers,
    ).to(device)

    if ckpt is None or "decoder" not in ckpt:
        raise KeyError(f"Checkpoint {ckpt_path} missing key 'decoder'")
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()

    preds: list[str] = []
    refs: list[str] = []
    rows = []

    seen = 0
    pbar = tqdm(dl, total=len(dl), desc=f"Gen-eval [{strategy}|{args.split}]", unit="batch")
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

    out_json = ckpt_dir / f"text_eval_{args.split}.json"
    payload = {
        "strategy": strategy,
        "model_name": args.model_name,
        "aligned_dir": args.aligned_dir,
        "split": args.split,
        "n": len(preds),
        "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
        "gen_args": {
            "max_new_tokens": int(args.max_new_tokens),
            "num_beams": int(args.num_beams),
            "do_sample": bool(args.do_sample),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Also write per-example outputs (handy for error analysis)
    try:
        import pandas as pd  # type: ignore

        out_csv = ckpt_dir / f"text_eval_{args.split}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    except Exception:
        pass

    print("\nText metrics:")
    for k, v in metrics.items():
        print(f"  {k:10s}: {v:.4f}")
    print(f"\nSaved → {out_json}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--strategy", choices=["SI", "IT", "LoRA", "QLoRA"], required=True)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--aligned_dir", default="aligned/qwen3_1.7b")
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")

    p.add_argument("--eeg_dim", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--proj_layers", type=int, default=3)
    p.add_argument("--prefix_len", type=int, default=8)
    p.add_argument("--layer_idx", type=int, default=-1)

    # LoRA loading
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj")

    # Evaluation split and generation settings
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--do_sample", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--limit", type=int, default=0, help="If >0, evaluate only first N examples")

    evaluate_text(p.parse_args())


