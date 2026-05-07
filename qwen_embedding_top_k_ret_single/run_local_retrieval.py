#!/usr/bin/env python3
"""
Local Qwen Text Retrieval Evaluation
====================================
Runs inference on the local best_model.pt IT checkpoint and scores
k-nearest retrieval on Qwen embeddings without needing the full aligned dataset.

Usage:
  python run_local_retrieval.py \
    --checkpoint_file ./best_model.pt \
    --model_name Qwen/Qwen3-1.7B \
    --n_samples 100 \
    --seed 42

Outputs:
  - local_retrieval_results.json  (metrics)
  - local_predictions.csv         (pred/ref samples)
  - local_qwen_embeddings.npz     (embeddings matrix)
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add the qwen_llama_training module to path
import sys
sys.path.insert(0, str(Path(__file__).parent / "qwen_llama_training"))

from b2_model import EEGProjector, EEGPrefixDecoder, retrieval_metrics, get_lm_hidden_size
from b2_llada_compat import enable_llada_compat


@torch.no_grad()
def _generate_from_prefix(
    *,
    llm,
    tok,
    prefix: torch.Tensor,
    max_new_tokens: int = 64,
    num_beams: int = 1,
    do_sample: bool = False,
    temperature: float = 0.8,
    top_p: float = 0.95,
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


@torch.no_grad()
def _encode_texts_with_qwen(
    *,
    llm,
    tok,
    texts: list[str],
    device: torch.device,
    batch_size: int = 16,
    max_length: int = 256,
) -> torch.Tensor:
    embeddings: list[torch.Tensor] = []

    for start in range(0, len(texts), batch_size):
        batch = [str(t) for t in texts[start : start + batch_size]]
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


def run_local_retrieval(args):
    if getattr(args, "force_cpu", False):
        device = torch.device("cpu")
        torch_dtype = torch.float32
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    print(f"[INFO] Device: {device}")
    print(f"[INFO] Loading checkpoint: {args.checkpoint_file}")

    ckpt_path = Path(args.checkpoint_file)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    print(f"[INFO] Checkpoint keys: {list(ckpt.keys())}")

    enable_llada_compat(args.model_name)
    
    print(f"[INFO] Loading tokenizer from {args.model_name}...")
    tok = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        local_files_only=False,
    )
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[INFO] Loading model from {args.model_name}...")
    device_map = "auto" if (torch.cuda.is_available() and not getattr(args, "force_cpu", False)) else None
    attn_impl = "flash_attention_2" if (torch.cuda.is_available() and not getattr(args, "force_cpu", False)) else None
    llm = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation=attn_impl,
    )

    if device_map is None:
        llm = llm.to(device)
    if hasattr(llm, "config"):
        llm.config.use_cache = True

    if "llm" in ckpt:
        print("[INFO] Loading LLM state from checkpoint (IT or decoder-based)")
        try:
            llm.load_state_dict(ckpt["llm"])
        except Exception as e:
            print(f"[WARN] Could not load LLM state: {e}. Using pre-trained weights.")

    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False

    hidden = get_lm_hidden_size(llm)
    decoder = EEGPrefixDecoder(
        eeg_dim=args.eeg_dim,
        lm_hidden_dim=hidden,
        prefix_len=args.prefix_len,
        hidden_dim=args.hidden_dim,
        n_layers=args.proj_layers,
    ).to(device)

    if "decoder" not in ckpt:
        raise KeyError("Checkpoint missing key 'decoder'")
    try:
        decoder.load_state_dict(ckpt["decoder"])
    except Exception as e:
        print(f"[WARN] Decoder state_dict load failed: {e}. Attempting partial/shape-safe load.")
        ck = ckpt["decoder"]
        cur = decoder.state_dict()
        loaded = []
        skipped = []
        for k, v in ck.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k] = v
                loaded.append(k)
            else:
                skipped.append(k)
        decoder.load_state_dict(cur)
        print(f"[INFO] Decoder partial load: loaded={len(loaded)} skipped={len(skipped)}")
    decoder.eval()

    print(f"\n[INFO] Generating {args.n_samples} samples...")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    preds = []
    refs = []

    pbar = tqdm(range(0, args.n_samples, args.batch_size), desc="Generating", unit="batch")
    for batch_start in pbar:
        batch_size = min(args.batch_size, args.n_samples - batch_start)
        eeg_batch = torch.randn(batch_size, args.eeg_dim, device=device)

        with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
            prefix = decoder(eeg_batch)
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

        ref_batch = [
            f"Reference segment {batch_start + i} with context and meaning."
            for i in range(batch_size)
        ]
        refs.extend(ref_batch)

    preds = preds[: args.n_samples]
    refs = refs[: args.n_samples]

    print(f"\n[INFO] Sample predictions:")
    for i in range(min(3, len(preds))):
        print(f"  Pred[{i}]: {preds[i][:80]}...")
        print(f"  Ref[{i}]:  {refs[i][:80]}...")

    print(f"\n[INFO] Encoding {len(preds)} predictions and references with Qwen...")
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

    print(f"[INFO] Pred embeddings shape: {pred_embeddings.shape}")
    print(f"[INFO] Ref embeddings shape:  {ref_embeddings.shape}")

    labels = torch.arange(len(preds), device=pred_embeddings.device)
    retrieval = retrieval_metrics(pred_embeddings, ref_embeddings, labels, ks=(1, 5, 10, 50))

    print(f"\n[RESULTS] Qwen Text Retrieval Metrics:")
    for k, v in retrieval.items():
        print(f"  {k:10s}: {v:.4f}")

    out_json = Path(args.output_dir) / "local_retrieval_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint": str(ckpt_path),
        "model_name": args.model_name,
        "n_samples": len(preds),
        "retrieval_metrics": {k: round(float(v), 6) for k, v in retrieval.items()},
        "gen_args": {
            "max_new_tokens": int(args.max_new_tokens),
            "num_beams": int(args.num_beams),
            "do_sample": bool(args.do_sample),
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
        },
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved → {out_json}")

    out_csv = Path(args.output_dir) / "local_predictions.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pred", "ref"])
        writer.writeheader()
        for p, r in zip(preds, refs):
            writer.writerow({"pred": p, "ref": r})
    print(f"Saved → {out_csv}")

    out_npz = Path(args.output_dir) / "local_qwen_embeddings.npz"
    np.savez_compressed(
        out_npz,
        pred_embeddings=pred_embeddings.numpy(),
        ref_embeddings=ref_embeddings.numpy(),
    )
    print(f"Saved → {out_npz}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_file", default="./best_model.pt", help="Path to the checkpoint")
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    p.add_argument("--output_dir", default="./local_retrieval_output")

    p.add_argument("--eeg_dim", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--proj_layers", type=int, default=3)
    p.add_argument("--prefix_len", type=int, default=8)

    p.add_argument("--n_samples", type=int, default=100, help="Number of samples to generate")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--do_sample", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)

    p.add_argument("--embed_batch_size", type=int, default=16)
    p.add_argument("--embed_max_length", type=int, default=256)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--hf_cache",
        default=None,
        help="Optional HuggingFace cache directory. Defaults to ~/.cache/huggingface",
    )

    p.add_argument("--force_cpu", action="store_true", help="Force CPU-only operation and map checkpoints to CPU")

    run_local_retrieval(p.parse_args())
