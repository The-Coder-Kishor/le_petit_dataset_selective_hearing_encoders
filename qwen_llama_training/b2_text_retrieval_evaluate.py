"""
B2 — Text generation + Qwen semantic retrieval evaluation
==========================================================
Runs inference for SI / IT / LoRA checkpoints, then embeds the generated
Chinese outputs and reference texts with Qwen hidden states to score semantic
retrieval.

Outputs per checkpoint:
  - text_retrieval_eval_<split>.json   (generation + retrieval metrics)
  - text_retrieval_eval_<split>.csv    (per-example pred/ref text)
  - qwen_text_embeddings_<split>.npz   (pred/ref embedding matrices)

This is intended for the "top-10 retrieval" use case where exact token overlap
metrics are less informative for Chinese text.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from b2_model import EEGDecoderDataset, EEGPrefixDecoder, retrieval_metrics, get_lm_hidden_size
from b2_text_evaluate import (
    _compute_text_metrics,
    _find_checkpoint_file,
    _generate_from_prefix,
    _load_lora_model,
    _load_si_or_it_model,
)


@torch.no_grad()
def _encode_texts_with_qwen(
    *,
    llm,
    tok,
    texts: list[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> torch.Tensor:
    embeddings: list[torch.Tensor] = []

    for start in range(0, len(texts), batch_size):
        batch = [str(t) for t in texts[start:start + batch_size]]
        enc = tok(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}

        outputs = llm(**enc, output_hidden_states=True, return_dict=True)
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is not None and len(hidden_states) > 0:
            hidden = hidden_states[-1]
        else:
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None:
                raise RuntimeError("Qwen embedding pass did not return hidden states.")

        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        embeddings.append(F.normalize(pooled, dim=-1).detach().cpu())

    return torch.cat(embeddings, dim=0)


def evaluate_text_retrieval(args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_path = _find_checkpoint_file(ckpt_dir)
    ckpt = torch.load(ckpt_path, map_location=device)

    ds = EEGDecoderDataset(
        args.aligned_dir,
        layer_idx=args.layer_idx,
        split=args.split,
        include_text=True,
    )
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    strategy = str(args.strategy).upper()
    if strategy == "SI":
        llm, tok = _load_si_or_it_model(
            model_name=args.model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            load_llm_state=False,
        )
    elif strategy == "IT":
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

    hidden = get_lm_hidden_size(llm)
    decoder = EEGPrefixDecoder(
        eeg_dim=args.eeg_dim,
        lm_hidden_dim=hidden,
        prefix_len=args.prefix_len,
        hidden_dim=args.hidden_dim,
        n_layers=args.proj_layers,
    ).to(device)

    if "decoder" not in ckpt:
        raise KeyError(f"Checkpoint {ckpt_path} missing key 'decoder'")
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()

    preds: list[str] = []
    refs: list[str] = []
    rows: list[dict[str, str]] = []

    seen = 0
    pbar = tqdm(dl, total=len(dl), desc=f"Qwen-retrieval [{strategy}|{args.split}]", unit="batch")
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

    text_metrics = _compute_text_metrics(preds, refs)

    pred_embeddings = _encode_texts_with_qwen(
        llm=llm,
        tok=tok,
        texts=preds,
        device=device,
        batch_size=args.embed_batch_size,
        max_length=args.embed_max_length,
    )
    ref_embeddings = _encode_texts_with_qwen(
        llm=llm,
        tok=tok,
        texts=refs,
        device=device,
        batch_size=args.embed_batch_size,
        max_length=args.embed_max_length,
    )

    labels = torch.arange(len(preds), device=pred_embeddings.device)
    retrieval = retrieval_metrics(pred_embeddings, ref_embeddings, labels, ks=(1, 5, 10))

    out_json = ckpt_dir / f"text_retrieval_eval_{args.split}.json"
    payload = {
        "strategy": strategy,
        "model_name": args.model_name,
        "aligned_dir": args.aligned_dir,
        "checkpoint_dir": str(ckpt_dir),
        "checkpoint_file": str(ckpt_path),
        "split": args.split,
        "n": len(preds),
        "text_metrics": {k: round(float(v), 6) for k, v in text_metrics.items()},
        "retrieval_metrics": {k: round(float(v), 6) for k, v in retrieval.items()},
        "gen_args": {
            "max_new_tokens": int(args.max_new_tokens),
            "num_beams": int(args.num_beams),
            "do_sample": bool(args.do_sample),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
        },
        "embed_args": {
            "batch_size": int(args.embed_batch_size),
            "max_length": int(args.embed_max_length),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_csv = ckpt_dir / f"text_retrieval_eval_{args.split}.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pred", "ref"])
        writer.writeheader()
        writer.writerows(rows)

    out_npz = ckpt_dir / f"qwen_text_embeddings_{args.split}.npz"
    np.savez_compressed(
        out_npz,
        pred_embeddings=pred_embeddings.numpy(),
        ref_embeddings=ref_embeddings.numpy(),
    )

    print("\nText metrics:")
    for k, v in text_metrics.items():
        print(f"  {k:10s}: {v:.4f}")

    print("\nQwen retrieval metrics:")
    for k, v in retrieval.items():
        print(f"  {k:10s}: {v:.4f}")

    print(f"\nSaved → {out_json}")
    print(f"Saved → {out_csv}")
    print(f"Saved → {out_npz}")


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

    p.add_argument("--embed_batch_size", type=int, default=16)
    p.add_argument("--embed_max_length", type=int, default=256)

    evaluate_text_retrieval(p.parse_args())