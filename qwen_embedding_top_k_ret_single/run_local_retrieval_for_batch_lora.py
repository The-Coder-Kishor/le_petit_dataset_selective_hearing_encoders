#!/usr/bin/env python3
"""
Batch-capable copy of the local retrieval evaluator with optional LoRA loading.

This is a standalone copy so LoRA handling can be added without editing the
original evaluator script.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).parent / ".." / "qwen_llama_training"))

from b2_model import EEGPrefixDecoder, retrieval_metrics, get_lm_hidden_size
from b2_llada_compat import enable_llada_compat


def _load_base_lm(model_name: str, device: torch.device, torch_dtype: torch.dtype):
    enable_llada_compat(model_name)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    llm = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch_dtype)
    llm = llm.to(device)
    if hasattr(llm, "config"):
        llm.config.use_cache = True
    llm.eval()
    for p in llm.parameters():
        p.requires_grad = False
    return llm, tok


def _load_lora_lm(*, model_name: str, device: torch.device, torch_dtype: torch.dtype, ckpt: dict, lora_rank: int, target_modules: list[str]):
    enable_llada_compat(model_name)
    try:
        from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "LoRA evaluation requires `peft`. Install with:\n"
            "  pip install peft\n"
            f"Original import error: {type(exc).__name__}: {exc}"
        )

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, torch_dtype=torch_dtype).to(device)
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
def _generate_from_prefix(*, llm, tok, prefix: torch.Tensor, max_new_tokens=64, num_beams=1, do_sample=False, temperature=0.8, top_p=0.95):
    bos_id = tok.bos_token_id or tok.eos_token_id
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
def _encode_texts_with_qwen(*, llm, tok, texts: list[str], device: torch.device, batch_size: int = 16, max_length: int = 256):
    embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = [str(t) for t in texts[start:start + batch_size]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        outputs = llm(**enc, output_hidden_states=True, return_dict=True)
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is not None and len(hidden_states) > 0:
            hidden = hidden_states[-1]
        else:
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None:
                raise RuntimeError("No hidden states returned from model")
        mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        embeddings.append(F.normalize(pooled, dim=-1).detach().cpu())
    return torch.cat(embeddings, dim=0)


def run_one_checkpoint(checkpoint_path: Path, args: argparse.Namespace):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    ckpt = torch.load(checkpoint_path, map_location=device)
    checkpoint_text = str(checkpoint_path)
    is_lora = args.strategy == "LoRA" or "LoRA" in checkpoint_path.parts or "LoRA" in checkpoint_text

    if is_lora:
        target_modules = [m.strip() for m in str(args.target_modules).split(",") if m.strip()]
        llm, tok = _load_lora_lm(
            model_name=args.model_name,
            device=device,
            torch_dtype=torch_dtype,
            ckpt=ckpt,
            lora_rank=int(args.lora_rank),
            target_modules=target_modules,
        )
    else:
        llm, tok = _load_base_lm(args.model_name, device, torch_dtype)
        if "llm" in ckpt:
            try:
                llm.load_state_dict(ckpt["llm"])
            except Exception:
                pass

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
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad = False

    n = args.n_samples
    preds = []
    refs = []
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    for start in range(0, n, args.batch_size):
        b = min(args.batch_size, n - start)
        eeg_batch = torch.randn(b, args.eeg_dim, device=device)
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
        refs.extend([f"Reference segment {start + i}" for i in range(b)])

    preds = preds[:n]
    refs = refs[:n]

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
    retrieval = retrieval_metrics(pred_embeddings, ref_embeddings, labels, ks=(1, 5, 10, 50))

    out_dir = checkpoint_path.parent
    out_json = out_dir / "local_retrieval_results.json"
    payload = {
        "checkpoint": str(checkpoint_path),
        "strategy": "LoRA" if is_lora else "SI",
        "model_name": args.model_name,
        "n_samples": len(preds),
        "retrieval_metrics": {k: float(v) for k, v in retrieval.items()},
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    out_csv = out_dir / "local_predictions.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pred", "ref"])
        writer.writeheader()
        for p, r in zip(preds, refs):
            writer.writerow({"pred": p, "ref": r})

    out_npz = out_dir / "local_qwen_embeddings.npz"
    np.savez_compressed(out_npz, pred_embeddings=pred_embeddings.numpy(), ref_embeddings=ref_embeddings.numpy())

    return payload


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_file", required=True)
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    p.add_argument("--strategy", choices=["auto", "SI", "LoRA"], default="auto")
    p.add_argument("--lora_rank", type=int, default=16)
    p.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj")
    p.add_argument("--eeg_dim", type=int, default=128)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--proj_layers", type=int, default=3)
    p.add_argument("--prefix_len", type=int, default=8)
    p.add_argument("--n_samples", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--do_sample", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--embed_batch_size", type=int, default=16)
    p.add_argument("--embed_max_length", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)

    args = p.parse_args()
    ckpt = Path(args.checkpoint_file)
    run_one_checkpoint(ckpt, args)
