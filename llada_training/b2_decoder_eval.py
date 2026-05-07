"""
B2 — Unified decoder evaluation
================================
Loads a trained SI / IT / LoRA checkpoint from the LLaDA subset pipeline,
restores the decoder, and reports:
    - retrieval metrics: r@1, r@5, r@10, r@50, MRR
  - text metrics: sacrebleu, rouge, meteor, exact match, token F1
  - generation loss / perplexity on the reference text
  - a few example decoder outputs

For LoRA/QLoRA runs, the script will load the saved `lora_adapter/` directory
when it exists and then apply the weights from `best_model.pt`.

Retrieval is computed by mean-pooling the decoder prefix and comparing it
against the aligned LLM embedding gallery.

Usage:
    python b2_decoder_eval.py --checkpoint_dir checkpoints/SI/llada_8b
    python b2_decoder_eval.py --checkpoint_dir checkpoints/IT/llada_8b
    python b2_decoder_eval.py --checkpoint_dir checkpoints/LoRA/llada_8b

Expected pipeline layout:
    checkpoints/SI/llada_8b/best_model.pt
    checkpoints/IT/llada_8b/best_model.pt
    checkpoints/LoRA/llada_8b/best_model.pt
    checkpoints/LoRA/llada_8b/lora_adapter/
    aligned/llada_8b/
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from b2_llada_compat import enable_llada_compat
from b2_model import EEGDecoderDataset, EEGPrefixDecoder, decoder_lm_loss, get_lm_hidden_size, retrieval_metrics


DEFAULT_LLADA_MODEL = "GSAI-ML/LLaDA-8B-Base"
DEFAULT_LLADA_TAG = "llada_8b"
DEFAULT_LLADA_ALIGNED_DIR = f"aligned/{DEFAULT_LLADA_TAG}"


def _load_metrics():
    try:
        import evaluate  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Missing dependencies for text metrics. Install with:\n"
            "  pip install evaluate sacrebleu rouge-score nltk\n"
            f"Original import error: {type(exc).__name__}: {exc}"
        )

    rouge = evaluate.load("rouge")
    sacrebleu = evaluate.load("sacrebleu")
    meteor = None
    try:
        meteor = evaluate.load("meteor")
    except Exception:
        meteor = None
    return rouge, sacrebleu, meteor


def _token_f1(pred: str, ref: str) -> float:
    pred_tokens = pred.lower().split()
    ref_tokens = ref.lower().split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum(min(pred_counts[t], ref_counts[t]) for t in pred_counts.keys())
    precision = overlap / max(len(pred_tokens), 1)
    recall = overlap / max(len(ref_tokens), 1)
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _compute_text_metrics(preds: list[str], refs: list[str]) -> dict[str, float]:
    rouge, sacrebleu, meteor = _load_metrics()

    preds = [str(p).strip() for p in preds]
    refs = [str(r).strip() for r in refs]
    refs_nested = [[r] for r in refs]

    out: dict[str, float] = {}

    rouge_res = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
    for key in ("rouge1", "rouge2", "rougeL", "rougeLsum"):
        if key in rouge_res and rouge_res[key] is not None:
            out[key] = float(rouge_res[key])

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

    exact_match = [float(p == r) for p, r in zip(preds, refs)]
    out["exact_match"] = float(np.mean(exact_match)) if exact_match else 0.0
    out["token_f1"] = float(np.mean([_token_f1(p, r) for p, r in zip(preds, refs)])) if preds else 0.0
    out["avg_pred_len"] = float(np.mean([len(p.split()) for p in preds])) if preds else 0.0
    out["avg_ref_len"] = float(np.mean([len(r.split()) for r in refs])) if refs else 0.0
    out["length_ratio"] = out["avg_pred_len"] / max(out["avg_ref_len"], 1e-8)
    return out


def _find_checkpoint_file(checkpoint_dir: Path) -> Path:
    for name in ("best_model.pt", "latest_checkpoint.pt"):
        candidate = checkpoint_dir / name
        if candidate.exists():
            return candidate

    epoch_dir = checkpoint_dir / "epoch_checkpoints"
    if epoch_dir.exists():
        candidates = sorted(epoch_dir.glob("epoch_*.pt"))
        if candidates:
            return candidates[-1]

    raise FileNotFoundError(f"Could not find a checkpoint in {checkpoint_dir}")


def _load_history_config(checkpoint_dir: Path) -> dict[str, Any]:
    history_file = checkpoint_dir / "history.json"
    if not history_file.exists():
        return {}
    try:
        with open(history_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _coalesce(value, fallback):
    return fallback if value is None else value


def _format_retrieval_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {
        "r@1": float(metrics.get("top1", 0.0)),
        "r@5": float(metrics.get("top5", 0.0)),
        "r@10": float(metrics.get("top10", 0.0)),
        "r@50": float(metrics.get("top50", 0.0)),
        "mrr": float(metrics.get("mrr", 0.0)),
    }


def _load_base_lm(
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
    ).to(device)

    if load_llm_state and ckpt is not None and "llm" in ckpt:
        llm.load_state_dict(ckpt["llm"])

    if hasattr(llm, "config"):
        llm.config.use_cache = True

    llm.eval()
    for param in llm.parameters():
        param.requires_grad = False
    return llm, tok


def _load_lora_lm(
    *,
    model_name: str,
    device: torch.device,
    torch_dtype: torch.dtype,
    ckpt: dict[str, Any],
    lora_rank: int,
    target_modules: list[str],
    adapter_dir: Path | None,
):
    enable_llada_compat(model_name)
    try:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model, set_peft_model_state_dict  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "LoRA evaluation requires `peft`. Install with:\n"
            "  pip install peft\n"
            f"Original import error: {type(exc).__name__}: {exc}"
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

    if adapter_dir is not None and adapter_dir.exists():
        llm = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    else:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_rank * 2,
            target_modules=target_modules,
            lora_dropout=0.0,
            bias="none",
        )
        llm = get_peft_model(base, lora_cfg)

    if "lora" in ckpt:
        set_peft_model_state_dict(llm, ckpt["lora"])

    llm.eval()
    for param in llm.parameters():
        param.requires_grad = False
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
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    if bos_id is None:
        raise RuntimeError("Tokenizer has neither bos_token_id nor eos_token_id.")

    bos = torch.full((prefix.shape[0], 1), int(bos_id), device=prefix.device, dtype=torch.long)
    bos_emb = llm.get_input_embeddings()(bos)
    prefix = prefix.to(device=bos_emb.device, dtype=bos_emb.dtype)

    inputs_embeds = torch.cat([prefix, bos_emb], dim=1)
    attention_mask = torch.ones(inputs_embeds.shape[:2], device=inputs_embeds.device, dtype=torch.long)

    gen_ids = llm.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        num_beams=num_beams,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )

    start = prefix.shape[1] + 1
    decoded = tok.batch_decode(gen_ids[:, start:], skip_special_tokens=True)
    return [text.strip() for text in decoded]


def _preview_eeg(eeg: torch.Tensor, n: int = 8) -> list[float]:
    values = eeg.detach().cpu().flatten().tolist()[:n]
    return [round(float(v), 4) for v in values]


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    checkpoint_dir = Path(args.checkpoint_dir)
    ckpt_path = _find_checkpoint_file(checkpoint_dir)
    ckpt = torch.load(ckpt_path, map_location=device)
    history = _load_history_config(checkpoint_dir)
    history_args = history.get("args", {}) if isinstance(history, dict) else {}

    strategy = str(_coalesce(args.strategy, history.get("strategy") if isinstance(history, dict) else None) or "").upper()
    if not strategy:
        strategy = "LORA" if "lora" in ckpt else ("IT" if "llm" in ckpt else "SI")
    model_name = _coalesce(args.model_name, history_args.get("model_name"))
    if model_name is None:
        model_name = DEFAULT_LLADA_MODEL

    aligned_dir = _coalesce(args.aligned_dir, history_args.get("aligned_dir"))
    if aligned_dir is None:
        aligned_dir = DEFAULT_LLADA_ALIGNED_DIR

    layer_idx = int(_coalesce(args.layer_idx, history_args.get("layer_idx")) or -1)
    eeg_dim = int(_coalesce(args.eeg_dim, history_args.get("eeg_dim")) or 128)
    hidden_dim = int(_coalesce(args.hidden_dim, history_args.get("hidden_dim")) or 512)
    proj_layers = int(_coalesce(args.proj_layers, history_args.get("proj_layers")) or 3)
    prefix_len = int(_coalesce(args.prefix_len, history_args.get("prefix_len")) or 8)
    lora_rank = int(_coalesce(args.lora_rank, history_args.get("lora_rank")) or 16)
    target_modules = str(_coalesce(args.target_modules, history_args.get("target_modules")) or "q_proj,k_proj,v_proj,o_proj")
    target_modules_list = [part.strip() for part in target_modules.split(",") if part.strip()]

    batch_size = int(args.batch_size)
    num_workers = int(args.num_workers)
    max_new_tokens = int(args.max_new_tokens)
    num_beams = int(args.num_beams)
    do_sample = bool(int(args.do_sample))
    temperature = float(args.temperature)
    top_p = float(args.top_p)
    sample_count = int(args.sample_count)
    max_seq_len = int(args.max_seq_len)

    ds = EEGDecoderDataset(
        aligned_dir,
        layer_idx=layer_idx,
        split=args.split,
        include_text=True,
    )
    dl_kw = dict(
        num_workers=num_workers,
        pin_memory=bool(torch.cuda.is_available()),
    )
    if num_workers > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 2
    else:
        dl_kw["pin_memory"] = False

    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, **dl_kw)

    if strategy in ("SI",):
        llm, tok = _load_base_lm(
            model_name=model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=None,
            load_llm_state=False,
        )
    elif strategy in ("IT",):
        llm, tok = _load_base_lm(
            model_name=model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            load_llm_state=True,
        )
    elif strategy in ("LORA", "QLORA"):
        adapter_dir = checkpoint_dir / "lora_adapter"
        llm, tok = _load_lora_lm(
            model_name=model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            lora_rank=lora_rank,
            target_modules=target_modules_list,
            adapter_dir=adapter_dir,
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    hidden_size = get_lm_hidden_size(llm)
    decoder = EEGPrefixDecoder(
        eeg_dim=eeg_dim,
        lm_hidden_dim=hidden_size,
        prefix_len=prefix_len,
        hidden_dim=hidden_dim,
        n_layers=proj_layers,
    ).to(device)
    if "decoder" not in ckpt:
        raise KeyError(f"Checkpoint {ckpt_path} is missing the key 'decoder'")
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()

    gallery_llm: list[torch.Tensor] = []
    gallery_lab: list[torch.Tensor] = []
    query_vectors: list[torch.Tensor] = []
    preds: list[str] = []
    refs: list[str] = []
    losses: list[float] = []
    rows: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []

    seen = 0
    pbar = tqdm(dl, total=len(dl), desc=f"Eval [{strategy}|{args.split}]", unit="batch")
    for eeg, llm_emb, lab, text in pbar:
        gallery_llm.append(llm_emb)
        gallery_lab.append(lab)

        eeg = eeg.to(device)
        ref_batch = [str(item) for item in text]

        with (torch.amp.autocast("cuda", dtype=torch.float16) if torch.cuda.is_available() else nullcontext()):
            prefix = decoder(eeg)
            query_vectors.append(prefix.mean(dim=1))
            losses.append(
                float(
                    decoder_lm_loss(
                        llm,
                        tok,
                        prefix,
                        ref_batch,
                        pad_token_id=tok.pad_token_id,
                        max_length=max_seq_len,
                    ).item()
                )
            )
            pred_batch = _generate_from_prefix(
                llm=llm,
                tok=tok,
                prefix=prefix,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
            )

        preds.extend(pred_batch)
        refs.extend(ref_batch)

        batch_lab = lab.tolist()
        for idx, (eeg_item, pred, ref, label_value) in enumerate(zip(eeg, pred_batch, ref_batch, batch_lab)):
            rows.append(
                {
                    "label": int(label_value),
                    "pred": pred,
                    "ref": ref,
                    "eeg_preview": json.dumps(_preview_eeg(eeg_item)),
                }
            )
            if len(examples) < sample_count:
                examples.append(
                    {
                        "index": seen + idx,
                        "label": int(label_value),
                        "eeg_preview": _preview_eeg(eeg_item),
                        "reference": ref,
                        "prediction": pred,
                    }
                )

        seen += len(ref_batch)
        if args.limit and seen >= int(args.limit):
            break

    if args.limit:
        limit = int(args.limit)
        preds = preds[:limit]
        refs = refs[:limit]
        rows = rows[:limit]
        examples = examples[:sample_count]

    retrieval_query = torch.cat(query_vectors, dim=0)
    gallery = torch.cat(gallery_llm, dim=0)
    labels = torch.cat(gallery_lab, dim=0)
    retrieval = retrieval_metrics(retrieval_query, gallery, labels, ks=(1, 5, 10, 50))
    retrieval_report = _format_retrieval_metrics(retrieval)

    text_metrics = _compute_text_metrics(preds, refs)
    avg_loss = float(np.mean(losses)) if losses else 0.0
    text_metrics["avg_nll"] = avg_loss
    text_metrics["perplexity"] = float(np.exp(min(avg_loss, 20.0)))

    out_json = checkpoint_dir / f"decoder_eval_{args.split}.json"
    payload = {
        "strategy": strategy,
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_file": str(ckpt_path),
        "model_name": model_name,
        "aligned_dir": aligned_dir,
        "split": args.split,
        "n": len(preds),
        "retrieval": {k: round(float(v), 6) for k, v in retrieval.items()},
        "retrieval_report": {k: round(float(v), 6) for k, v in retrieval_report.items()},
        "text_metrics": {k: round(float(v), 6) for k, v in text_metrics.items()},
        "gen_args": {
            "batch_size": batch_size,
            "max_new_tokens": max_new_tokens,
            "num_beams": num_beams,
            "do_sample": do_sample,
            "temperature": temperature,
            "top_p": top_p,
            "limit": int(args.limit),
            "sample_count": sample_count,
        },
        "examples": examples,
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    try:
        import pandas as pd  # type: ignore

        out_csv = checkpoint_dir / f"decoder_eval_{args.split}.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False)
    except Exception:
        out_csv = None

    print(f"\nDecoder evaluation — {strategy} | {checkpoint_dir}")
    print("Retrieval metrics (mean-pooled prefix):")
    for key in ("r@1", "r@5", "r@10", "r@50", "mrr"):
        print(f"  {key:8s}: {retrieval_report[key]:.4f}")

    print("\nText metrics:")
    for key in ("sacrebleu", "rouge1", "rouge2", "rougeL", "rougeLsum", "meteor", "exact_match", "token_f1", "avg_nll", "perplexity"):
        if key in text_metrics:
            print(f"  {key:10s}: {text_metrics[key]:.4f}")

    print("\nExamples:")
    for sample in examples:
        print(f"  Example {sample['index']} | label={sample['label']}")
        print(f"    EEG preview: {sample['eeg_preview']}")
        print(f"    Ref: {sample['reference']}")
        print(f"    Pred: {sample['prediction']}")

    print(f"\nSaved → {out_json}")
    if out_csv is not None:
        print(f"Saved → {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--strategy", choices=["SI", "IT", "LoRA", "QLoRA"], default=None)
    parser.add_argument("--model_name", default=None, help=f"Defaults to {DEFAULT_LLADA_MODEL}.")
    parser.add_argument("--aligned_dir", default=None, help=f"Defaults to {DEFAULT_LLADA_ALIGNED_DIR}.")
    parser.add_argument("--split", choices=["val", "test"], default="test")

    parser.add_argument("--eeg_dim", type=int, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--proj_layers", type=int, default=None)
    parser.add_argument("--prefix_len", type=int, default=None)
    parser.add_argument("--layer_idx", type=int, default=None)

    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--target_modules", default=None)

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--do_sample", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--limit", type=int, default=0, help="If >0, evaluate only the first N examples.")
    parser.add_argument("--sample_count", type=int, default=3, help="How many decoded examples to print and save.")

    evaluate(parser.parse_args())