"""
B2 — Shared EEG Projector Model and Dataset
============================================
The EEGProjector maps EEG embeddings into the LLM's semantic space.
It is a lightweight MLP trained on top of frozen EEG features.

Used by:
  b2_train_SI.py      — straight inference (no LLM gradient)
  b2_train_IT.py      — instruction tuning (LLM decoder unfrozen)
  b2_train_LoRA.py    — LoRA adapters on the LLM

Dataset assumes files produced by b2_transcript_aligner.py.
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset


# ═══════════════════════════════════════════════════════════════════════════
# DATASET
# ═══════════════════════════════════════════════════════════════════════════

class EEGDecoderDataset(Dataset):
    """
    Returns (eeg_emb, llm_emb, label) triples.

    eeg_emb : (D_eeg,)            — PCA/bandpower EEG feature
    llm_emb : (n_layers, D_llm)   — frozen LLM hidden states for the
                                     corresponding story segment
    label   : int                 — segment index (retrieval target)
    """

    def __init__(self, aligned_dir: str, layer_idx: int = -1,
                 subject_list: list = None, split: str = "train",
                 val_frac: float = 0.15, seed: int = 42,
                 include_text: bool = False):
        """
        aligned_dir   : root of b2_transcript_aligner output
        layer_idx     : which LLM layer to use (-1 = last)
        subject_list  : list of "sub-XX" strings; None = all found
        split         : "train" | "val" | "test"
        """
        import os
        from pathlib import Path

        root = Path(aligned_dir)
        subs = subject_list or sorted([d.name for d in root.iterdir()
                                       if d.is_dir() and d.name.startswith("sub-")])
        self.include_text = include_text

        def _resolve_eeg_path(sub: str):
            candidates = [
                root.parent / "features" / sub / "eeg_embeddings.npy",
                root.parent.parent / "features" / sub / "eeg_embeddings.npy",
                Path("features") / sub / "eeg_embeddings.npy",
            ]
            for p in candidates:
                if p.exists():
                    return p
            return candidates[0]

        def _resolve_subject_paths(sub: str):
            """Support both flat and nested aligned layouts.

            Expected layouts:
              root/sub-XX/llm_embeddings.npy
              root/sub-XX/<model_tag>/llm_embeddings.npy

            The second form is what the current aligner writes.
            """
            subject_root = root / sub
            if not subject_root.exists():
                return None, None, None

            direct_llm = subject_root / "llm_embeddings.npy"
            direct_lab = subject_root / "labels.npy"
            if direct_llm.exists() and direct_lab.exists():
                eeg_path = _resolve_eeg_path(sub)
                return eeg_path, direct_llm, direct_lab

            preferred_dir = subject_root / root.name
            preferred_llm = preferred_dir / "llm_embeddings.npy"
            preferred_lab = preferred_dir / "labels.npy"
            if preferred_llm.exists() and preferred_lab.exists():
                eeg_path = _resolve_eeg_path(sub)
                return eeg_path, preferred_llm, preferred_lab

            for llm_path in sorted(subject_root.rglob("llm_embeddings.npy")):
                lab_path = llm_path.with_name("labels.npy")
                if lab_path.exists():
                    eeg_path = _resolve_eeg_path(sub)
                    return eeg_path, llm_path, lab_path

            return None, None, None

        eeg_list, llm_list, lab_list = [], [], []
        text_list = []

        for sub in subs:
            eeg_path, llm_path, lab_path = _resolve_subject_paths(sub)

            if not eeg_path or not llm_path or not lab_path:
                continue

            if not (eeg_path.exists() and llm_path.exists() and lab_path.exists()):
                continue

            eeg = np.load(eeg_path).astype(np.float32)   # (N, D_eeg)
            llm = np.load(llm_path).astype(np.float32)   # (N, L, D_llm)
            lab = np.load(lab_path).astype(np.int64)      # (N,)

            # Pick the requested layer
            llm = llm[:, layer_idx, :]                    # (N, D_llm)

            # Remove windows with no label
            valid = lab >= 0
            eeg, llm, lab = eeg[valid], llm[valid], lab[valid]

            if self.include_text:
                segment_texts = _load_segment_texts(root, llm_path=llm_path)
                if segment_texts is None:
                    raise RuntimeError(
                        f"include_text=True requires segments.json for subject {sub}. "
                        f"Expected it near {llm_path.parent} or at aligned root {root}."
                    )
                sub_text = [
                    segment_texts[int(i)] if 0 <= int(i) < len(segment_texts) else ""
                    for i in lab.tolist()
                ]
                text_list.append(np.array(sub_text, dtype=object))

            eeg_list.append(eeg)
            llm_list.append(llm)
            lab_list.append(lab)

        if not eeg_list:
            raise RuntimeError(
                f"No data found in {aligned_dir}. "
                f"Expected per-subject files like sub-XX/llm_embeddings.npy or sub-XX/<model_tag>/llm_embeddings.npy."
            )

        eeg_all = np.concatenate(eeg_list, axis=0)
        llm_all = np.concatenate(llm_list, axis=0)
        lab_all = np.concatenate(lab_list, axis=0)
        text_all = np.concatenate(text_list, axis=0) if self.include_text else None

        # Train / val / test split (deterministic)
        rng  = np.random.default_rng(seed)
        idx  = rng.permutation(len(eeg_all))
        n    = len(idx)
        nval = int(n * val_frac)
        ntes = int(n * val_frac)

        if split == "train":
            sel = idx[:n - nval - ntes]
        elif split == "val":
            sel = idx[n - nval - ntes: n - ntes]
        else:
            sel = idx[n - ntes:]

        self.eeg = torch.from_numpy(eeg_all[sel])
        self.llm = torch.from_numpy(llm_all[sel])
        self.lab = torch.from_numpy(lab_all[sel])
        self.text = None
        if self.include_text:
            self.text = [str(t) for t in text_all[sel].tolist()]

    def __len__(self):
        return len(self.lab)

    def __getitem__(self, i):
        if self.include_text:
            return self.eeg[i], self.llm[i], self.lab[i], self.text[i]
        return self.eeg[i], self.llm[i], self.lab[i]


def _load_segment_texts(aligned_dir: Path, llm_path: Path | None = None) -> list[str] | None:
    candidates = []
    if llm_path is not None:
        candidates.extend([
            llm_path.parent / "segments.json",
            llm_path.parent.parent / "segments.json",
            llm_path.parent.parent.parent / "segments.json",
        ])

    candidates.extend([
        aligned_dir / "segments.json",
        aligned_dir.parent / "segments.json",
        aligned_dir.parent.parent / "segments.json",
    ])

    seen = set()
    for path in candidates:
        key = str(path.resolve()) if path.exists() else str(path)
        if key in seen:
            continue
        seen.add(key)
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                segments = json.load(f)
        except Exception:
            continue
        texts = [str(seg.get("text", "")).strip() for seg in segments if isinstance(seg, dict)]
        if texts:
            return texts
    return None


# ═══════════════════════════════════════════════════════════════════════════
# EEG PROJECTOR
# ═══════════════════════════════════════════════════════════════════════════

class EEGProjector(nn.Module):
    """
    MLP that projects EEG embeddings into the LLM's hidden space.
    Lightweight — only this is trained in SI mode.
    """

    def __init__(self, eeg_dim: int, llm_dim: int,
                 hidden_dim: int = 512, n_layers: int = 3,
                 dropout: float = 0.2):
        super().__init__()
        dims  = [eeg_dim] + [hidden_dim] * (n_layers - 1) + [llm_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, eeg):
        """eeg: (B, D_eeg)  →  proj: (B, D_llm)"""
        return self.net(eeg)


class EEGPrefixDecoder(nn.Module):
    """Map EEG features to a learned prefix embedding for a causal LM."""

    def __init__(self, eeg_dim: int, lm_hidden_dim: int,
                 prefix_len: int = 8, hidden_dim: int = 512,
                 n_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        self.prefix_len = prefix_len
        self.lm_hidden_dim = lm_hidden_dim
        dims = [eeg_dim] + [hidden_dim] * (n_layers - 1) + [prefix_len * lm_hidden_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.LayerNorm(dims[i + 1]))
                layers.append(nn.GELU())
                layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        prefix = self.net(eeg)
        return prefix.view(eeg.shape[0], self.prefix_len, self.lm_hidden_dim)


def get_lm_hidden_size(model) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in ("hidden_size", "n_embd", "dim", "d_model"):
            value = getattr(cfg, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    embeddings = model.get_input_embeddings()
    if embeddings is not None and getattr(embeddings, "embedding_dim", None):
        return int(embeddings.embedding_dim)
    raise RuntimeError("Could not infer language-model hidden size.")


def decoder_lm_loss(model, tokenizer, eeg_prefix: torch.Tensor,
                    texts: list[str], pad_token_id: int | None = None,
                    max_length: int | None = None) -> torch.Tensor:
    """Causal LM loss on [EEG prefix | text]. Peak VRAM scales with batch * seq_len * vocab_size."""
    tok_kw: dict = {
        "padding": True,
        "truncation": True,
        "return_tensors": "pt",
    }
    if max_length is not None:
        tok_kw["max_length"] = max_length
    enc = tokenizer(texts, **tok_kw)
    input_ids = enc["input_ids"].to(eeg_prefix.device)
    attention_mask = enc["attention_mask"].to(eeg_prefix.device)
    token_embeds = model.get_input_embeddings()(input_ids)

    # Match prefix dtype/device to the LM embeddings (e.g. fp16 LM + fp32 prefix).
    eeg_prefix = eeg_prefix.to(device=token_embeds.device, dtype=token_embeds.dtype)

    prefix_mask = torch.ones(
        (eeg_prefix.shape[0], eeg_prefix.shape[1]),
        device=eeg_prefix.device,
        dtype=attention_mask.dtype,
    )
    inputs_embeds = torch.cat([eeg_prefix, token_embeds], dim=1)
    full_attention = torch.cat([prefix_mask, attention_mask], dim=1)

    labels = input_ids.clone()
    if pad_token_id is not None:
        labels[labels == pad_token_id] = -100
    labels = torch.cat([
        torch.full((eeg_prefix.shape[0], eeg_prefix.shape[1]), -100, device=eeg_prefix.device, dtype=labels.dtype),
        labels,
    ], dim=1)

    # Many HF causal LMs return `loss` when `labels` is provided. Some remote
    # wrappers (e.g. LLaDA / LLaDA-MoE diffusion LMs) either:
    # - don't accept `labels`, OR
    # - accept it but always return loss=None.
    #
    # In those cases we compute cross-entropy manually from logits.
    try:
        outputs = model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention,
            labels=labels,
            return_dict=True,
        )
    except TypeError:
        outputs = model(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention,
            return_dict=True,
        )

    loss = getattr(outputs, "loss", None)
    if loss is not None:
        return loss

    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Model forward did not return `loss` or `logits`; cannot compute LM loss.")

    # Heuristic: LLaDA-style diffusion models predict tokens at the *same*
    # positions (no causal shift), while autoregressive CausalLMs predict next token.
    cfg = getattr(model, "config", None)
    model_type = str(getattr(cfg, "model_type", "")).lower() if cfg is not None else ""
    is_llada_family = ("llada" in model_type) or ("llada" in model.__class__.__name__.lower())

    if is_llada_family and logits.shape[1] == labels.shape[1]:
        # Position-wise token prediction (diffusion / masked style).
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=-100,
        )

    # Default: causal LM shift (predict token t+1 from position t).
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


# ═══════════════════════════════════════════════════════════════════════════
# RETRIEVAL LOSS + METRICS
# ═══════════════════════════════════════════════════════════════════════════

def contrastive_loss(proj: torch.Tensor, llm: torch.Tensor,
                     temperature: float = 0.07) -> torch.Tensor:
    """
    InfoNCE / NT-Xent loss.
    proj : (B, D)   projected EEG
    llm  : (B, D)   corresponding LLM embeddings (positives)
    """
    proj = nn.functional.normalize(proj, dim=-1)
    llm  = nn.functional.normalize(llm,  dim=-1)
    logits = proj @ llm.T / temperature       # (B, B)
    labels = torch.arange(len(proj), device=proj.device)
    loss_i = nn.functional.cross_entropy(logits,   labels)
    loss_t = nn.functional.cross_entropy(logits.T, labels)
    return (loss_i + loss_t) / 2


@torch.no_grad()
def retrieval_metrics(proj: torch.Tensor, llm_pool: torch.Tensor,
                      labels: torch.Tensor, ks=(1, 5, 10),
                      query_chunk_size: int = 128,
                      gallery_chunk_size: int = 1024) -> dict:
    """
    Evaluate retrieval against a pool of LLM embeddings.
    proj     : (B, D)   projected EEG test queries
    llm_pool : (M, D)   all segment embeddings (gallery)
    labels   : (B,)     ground-truth segment indices
    Returns dict with top-k accuracy and MRR.
    """
    proj     = nn.functional.normalize(proj.detach().to("cpu", dtype=torch.float32), dim=-1)
    llm_pool = nn.functional.normalize(llm_pool.detach().to("cpu", dtype=torch.float32), dim=-1)
    labels   = labels.detach().to("cpu", dtype=torch.long)

    max_k = max(ks)
    hits = {k: 0 for k in ks}
    mrr_sum = 0.0
    n = proj.shape[0]
    m = llm_pool.shape[0]

    for start in range(0, n, query_chunk_size):
        end = min(start + query_chunk_size, n)
        q = proj[start:end]
        q_labels = labels[start:end]
        valid_gt = (q_labels >= 0) & (q_labels < m)

        top_scores = torch.full((q.shape[0], max_k), -float("inf"), dtype=torch.float32)
        top_indices = torch.full((q.shape[0], max_k), -1, dtype=torch.long)
        gt_scores = torch.full((q.shape[0],), -float("inf"), dtype=torch.float32)
        if valid_gt.any():
            gt_scores[valid_gt] = (q[valid_gt] * llm_pool[q_labels[valid_gt]]).sum(dim=1)

        gt_better_counts = torch.zeros((q.shape[0],), dtype=torch.int32)

        for g_start in range(0, m, gallery_chunk_size):
            g_end = min(g_start + gallery_chunk_size, m)
            g = llm_pool[g_start:g_end]
            sims = q @ g.T

            chunk_top_scores, chunk_top_pos = torch.topk(sims, k=min(max_k, sims.shape[1]), dim=1)
            chunk_top_indices = chunk_top_pos + g_start
            merged_scores = torch.cat([top_scores, chunk_top_scores], dim=1)
            merged_indices = torch.cat([top_indices, chunk_top_indices], dim=1)
            new_scores, new_pos = torch.topk(merged_scores, k=max_k, dim=1)
            top_scores = new_scores
            top_indices = torch.gather(merged_indices, 1, new_pos)

            if valid_gt.any():
                gt_in_chunk = valid_gt & (q_labels >= g_start) & (q_labels < g_end)
                if gt_in_chunk.any():
                    local_idx = (q_labels[gt_in_chunk] - g_start).unsqueeze(1)
                    gt_vals = sims[gt_in_chunk].gather(1, local_idx).squeeze(1)
                    gt_scores[gt_in_chunk] = gt_vals

                gt_better_counts += (sims > gt_scores.unsqueeze(1)).sum(dim=1).to(torch.int32)

        for k in ks:
            hits[k] += (top_indices[:, :k] == q_labels.unsqueeze(1)).any(dim=1).sum().item()

        rank_of_gt = gt_better_counts.to(torch.float32) + 1.0
        rank_of_gt = torch.where(valid_gt, rank_of_gt, torch.full_like(rank_of_gt, float("inf")))
        mrr_sum += torch.where(torch.isfinite(rank_of_gt), 1.0 / rank_of_gt, torch.zeros_like(rank_of_gt)).sum().item()

    metrics = {f"top{k}": hits[k] / n for k in ks}
    metrics["mrr"] = mrr_sum / n
    return metrics