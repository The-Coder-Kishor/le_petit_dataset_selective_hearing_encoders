"""
B2 Step 2 — Transcript Aligner + LLM Embedding Extractor
==========================================================
For each EEG window onset, finds the matching story segment from
the Le Petit Prince transcript and extracts hidden-state embeddings
from a frozen LLM (Qwen3 / Llama / LLaDA).

This is the "bridge" between neural signals and model representations.

Outputs per (subject, model):
  aligned/sub-XX/<model_tag>/
    llm_embeddings.npy   (N, layer, hidden)  — per-window LLM features
    labels.npy           (N,)                — segment index (retrieval target)
    segments.json                             — text of each unique segment

Usage:
    python b2_transcript_aligner.py \\
           --features_dir features \\
           --transcript_dir ../le_petit_dataset/ds005345-download/stimuli \\
        --model_name Qwen/Qwen3-1.7B \\
        --model_tag qwen3_1.7b \\
        --output_dir aligned \\
        --layers 8 16 24       # which layers to extract (0-indexed)
"""

import os
import json
import argparse
import traceback
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from transformers.modeling_utils import PreTrainedModel
from tqdm.auto import tqdm


def enable_llada_compat(model_name: str):
    """Patch a compatibility attribute expected by accelerate for some remote models."""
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

# ── Helpers ────────────────────────────────────────────────────────────────

def _is_word_timing_file(path: Path) -> bool:
    """Return True when a file exposes word-level onset/offset columns."""
    try:
        if path.suffix.lower() == ".tsv":
            df = pd.read_csv(path, sep="\t", nrows=1)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path, nrows=1)
        else:
            return False
    except Exception:
        return False

    cols = {str(c).strip().lower() for c in df.columns}
    return ("word" in cols or "token" in cols) and (
        ("onset" in cols and "offset" in cols) or
        ("start" in cols and "end" in cols)
    )


def load_transcript(transcript_dir: Path, annotation_dir: Path | None = None) -> list[dict]:
    """
    Load word-level timing from TextGrid / TSV / CSV files.

    The dataset workspace may only expose audio in `stimuli/`. In that case
    we fall back to `annotation/` and keep only files that actually contain
    word-level timing columns.

    Returns list of dicts: {word, onset, offset, run}.
    Falls back to sentence-level if no word timing is available.
    """
    candidate_dirs = [transcript_dir]
    if annotation_dir is not None:
        candidate_dirs.append(annotation_dir)
    sibling_annotation = transcript_dir.parent / "annotation"
    if sibling_annotation not in candidate_dirs and sibling_annotation.exists():
        candidate_dirs.append(sibling_annotation)

    candidate_files = []
    for base_dir in tqdm(candidate_dirs, total=len(candidate_dirs), desc="Scanning transcript dirs", leave=False, unit="dir"):
        candidate_files.extend(sorted(base_dir.glob("*_words.tsv")))
        candidate_files.extend(sorted(base_dir.glob("*.tsv")))
        candidate_files.extend(sorted(base_dir.glob("*_word_information.csv")))
        candidate_files.extend(sorted(base_dir.glob("*.csv")))

    seen = set()
    timing_files = []
    for file_path in tqdm(candidate_files, total=len(candidate_files), desc="Filtering timing files", leave=False, unit="file"):
        if file_path in seen:
            continue
        seen.add(file_path)
        if _is_word_timing_file(file_path):
            timing_files.append(file_path)

    rows = []
    next_run_id = 1
    file_pbar = tqdm(timing_files, total=len(timing_files), desc="Loading timing tables", unit="file")
    for timing_file in file_pbar:
        if timing_file.suffix.lower() == ".tsv":
            df = pd.read_csv(timing_file, sep="\t")
        else:
            df = pd.read_csv(timing_file)

        if "run-" in timing_file.stem:
            run = int(timing_file.stem.split("run-")[1].split("_")[0])
        else:
            run = next_run_id
            next_run_id += 1

        row_iter = tqdm(df.iterrows(), total=len(df), desc=f"Rows: {timing_file.name}", leave=False, unit="row")
        for _, row in row_iter:
            word = str(row.get("word", row.get("token", ""))).strip()
            if not word:
                continue
            onset = row.get("onset", row.get("start", np.nan))
            offset = row.get("offset", row.get("end", np.nan))
            if pd.isna(onset) or pd.isna(offset):
                continue
            rows.append({
                "word": word,
                "onset": float(onset),
                "offset": float(offset),
                "run": run,
            })
    return rows

def load_transcripts_by_task(transcript_dir: Path) -> dict:
    """
    Scans directory and loads words, keyed by task name (e.g., 'single_m').
    """
    candidate_files = list(transcript_dir.glob("*.tsv")) + list(transcript_dir.glob("*.csv"))
    transcripts = {}

    for f in candidate_files:
        # Clean name to match task_map: task-single_m_words -> single_m
        task_name = f.stem.replace("task-", "")
        
        df = pd.read_csv(f, sep="\t" if f.suffix == ".tsv" else ",")
        
        # Standardize columns
        df.columns = [c.strip().lower() for c in df.columns]
        word_col = "word" if "word" in df.columns else "token"
        onset_col = "onset" if "onset" in df.columns else "start"
        
        rows = []
        for _, row in df.iterrows():
            word = str(row.get(word_col, "")).strip()
            if not word or pd.isna(row.get(onset_col)): continue
            rows.append({
                "word": word,
                "onset": float(row[onset_col]),
                "offset": float(row.get("offset", row.get("end", row[onset_col] + 0.1)))
            })
        if not rows:
            continue

        # Heuristic: some tables store onset/offset in centiseconds (10 ms units).
        # If max offset is ~60k for a ~600s clip, scale by 0.01 to convert to seconds.
        max_off = float(max(r["offset"] for r in rows))
        if max_off > 5_000:
            for r in rows:
                r["onset"] = float(r["onset"]) * 0.01
                r["offset"] = float(r["offset"]) * 0.01

        transcripts[task_name] = rows
        print(f"Loaded {len(rows)} words for task: {task_name}")

    # Backwards/alias support for multitalker conditions:
    # Some derivatives label mixed conditions but only ship single-talker word timing tables.
    if "single_male_word_information" in transcripts:
        transcripts.setdefault("mixed_male_word_information", transcripts["single_male_word_information"])
        transcripts.setdefault("mix_male_word_information", transcripts["single_male_word_information"])
    if "single_female_word_information" in transcripts:
        transcripts.setdefault("mixed_female_word_information", transcripts["single_female_word_information"])
        transcripts.setdefault("mix_female_word_information", transcripts["single_female_word_information"])
    return transcripts

def build_segments(words: list[dict], window_sec: float, step_sec: float) -> list[dict]:
    """
    Group words into overlapping text windows matching the EEG windows.
    Returns list of {text, onset, offset, run, seg_idx}.
    """
    segments = []
    if not words:
        return segments

    runs = sorted(set(w["run"] for w in words))
    seg_idx = 0
    for run in tqdm(runs, total=len(runs), desc="Building segments per run", unit="run"):
        run_words = [w for w in words if w["run"] == run]
        if not run_words:
            continue
        max_t = run_words[-1]["offset"]
        t = 0.0
        n_steps = int(np.ceil(max_t / step_sec))
        step_pbar = tqdm(total=n_steps, desc=f"Run {run} segment windows", leave=False, unit="win")
        while t < max_t:
            seg_words = [w for w in run_words if w["onset"] >= t and w["onset"] < t + window_sec]
            text = " ".join(w["word"] for w in seg_words).strip()
            if text:
                segments.append({
                    "text":    text,
                    "onset":   t,
                    "offset":  t + window_sec,
                    "run":     run,
                    "seg_idx": seg_idx,
                })
                seg_idx += 1
            t += step_sec
            step_pbar.update(1)
        step_pbar.close()
    return segments

def build_segments_for_subject(sub_str, task_map, transcripts, runs: list[int] | None = None,
                               window_sec=2.0, step_sec=0.5):
    """
    Creates segments specifically for one subject based on their run order.
    """
    if sub_str not in task_map:
        return None
    
    sub_segments = []
    global_seg_idx = 0
    
    # If runs were provided, we can ensure we cover all EEG runs even if task_map is incomplete.
    # Default assumption for 4-run experiments (per dataset README):
    #   run-1 single male, run-2 single female, run-3 mixed male, run-4 mixed female
    default_by_pos = ["single_male_word_information",
                      "single_female_word_information",
                      "mixed_male_word_information",
                      "mixed_female_word_information"]

    run_to_task: dict[int, str] = {}
    for run_key, task_name in task_map.get(sub_str, {}).items():
        try:
            run_id = int(str(run_key).split("-")[1])
        except Exception:
            continue
        run_to_task[run_id] = str(task_name)

    if runs:
        for pos, run_id in enumerate(sorted(set(int(r) for r in runs))):
            if run_id not in run_to_task and pos < len(default_by_pos):
                run_to_task[run_id] = default_by_pos[pos]

    for run_id in sorted(run_to_task.keys()):
        task_name = run_to_task[run_id]
        if task_name not in transcripts:
            print(f"  [WARN] Task {task_name} not found for {sub_str} {run_key}")
            continue
            
        words = transcripts[task_name]
        max_t = words[-1]["offset"]
        t = 0.0
        
        while t < max_t:
            seg_words = [w["word"] for w in words if w["onset"] >= t and w["onset"] < t + window_sec]
            text = " ".join(seg_words).strip()
            if text:
                sub_segments.append({
                    "text": text,
                    "onset": t,
                    "run": run_id,
                    "seg_idx": global_seg_idx
                })
                global_seg_idx += 1
            t += step_sec
            
    return sub_segments

def match_windows_to_segments(meta: pd.DataFrame, segments: list[dict]) -> np.ndarray:
    """For each EEG window (onset, run), find the closest segment index."""
    labels = np.full(len(meta), -1, dtype=int)
    match_pbar = tqdm(meta.iterrows(), total=len(meta), desc="Matching EEG windows", unit="win")
    for i, row in match_pbar:
        best, best_d = -1, 1e9
        for seg in segments:
            if seg["run"] != int(row["run"]):
                continue
            d = abs(seg["onset"] - row["onset_sec"])
            if d < best_d:
                best_d, best = d, seg["seg_idx"]
        labels[i] = best
    return labels


# ── LLM embedding extraction ───────────────────────────────────────────────

def load_model(model_name: str, device: str, prefer_8bit: bool = False):
    print(f"  Loading model: {model_name}")
    enable_llada_compat(model_name)
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    is_llada = "llada" in model_name.lower()
    use_8bit = prefer_8bit or is_llada

    load_kwargs = dict(
        trust_remote_code=True,
        dtype=torch.float16,
    )

    # LLaDA currently has incompatibilities with accelerate's auto device-map path.
    # Avoid that path entirely and use deterministic placement.
    if is_llada:
        model = None
    else:
        try:
            model = AutoModel.from_pretrained(
                model_name,
                device_map="auto",      # auto-distributes across available GPUs when supported
                **load_kwargs,
            )
        except AttributeError as exc:
            print(f"[WARN] Auto device-map failed ({exc}); retrying without accelerate sharding.")
            model = None

    if model is None:

        if use_8bit:
            try:
                bnb = BitsAndBytesConfig(load_in_8bit=True)
                model = AutoModel.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    quantization_config=bnb,
                    device_map={"": 0} if device == "cuda" else None,
                    low_cpu_mem_usage=True,
                )
                print("[INFO] Loaded model in 8-bit mode to reduce memory usage.")
            except Exception as q_exc:
                print(f"[WARN] 8-bit load failed ({q_exc}); falling back to fp16.")
                model = None

        if model is not None:
            if hasattr(model, "config"):
                model.config.output_hidden_states = True
            model.eval()
            return tok, model

        try:
            model = AutoModel.from_pretrained(
                model_name,
                device_map=None,
                low_cpu_mem_usage=True,
                **load_kwargs,
            )
        except Exception as plain_exc:
            raise RuntimeError(
                f"Failed to load model without accelerate sharding: {plain_exc}. "
                "For large models, rerun with --prefer_8bit."
            )

    if device == "cuda" and next(model.parameters()).device.type != "cuda":
        try:
            model = model.to(device)
        except Exception as exc:
            print(f"[WARN] Could not move model to CUDA cleanly: {exc}. Keeping current placement.")

    if hasattr(model, "config"):
        model.config.output_hidden_states = True

    model.eval()
    return tok, model


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def normalize_model_config(model):
    """Backfill config attributes expected by some HF model wrappers."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    if not hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    if not hasattr(cfg, "output_hidden_states"):
        cfg.output_hidden_states = True


def resolve_layers(requested_layers: list[int], model) -> list[int]:
    """Clamp requested layer indices to model-supported hidden-state indices."""
    max_idx = getattr(model.config, "num_hidden_layers", None)
    if max_idx is None:
        max_idx = getattr(model.config, "n_layer", None)
    if max_idx is None:
        max_idx = max(requested_layers) if requested_layers else 0

    resolved = []
    for l in requested_layers:
        li = int(l)
        if li < 0:
            li = 0
        if li > int(max_idx):
            li = int(max_idx)
        resolved.append(li)

    # Remove duplicates while preserving order
    dedup = []
    seen = set()
    for l in resolved:
        if l not in seen:
            dedup.append(l)
            seen.add(l)

    if dedup != requested_layers:
        print(f"[WARN] Adjusted layers from {requested_layers} to {dedup} for model depth {max_idx}.")
    return dedup


@torch.no_grad()
def embed_texts(texts: list[str], tok, model, layers: list[int],
                batch_size: int = 8) -> np.ndarray:
    """
    Returns array of shape (N_texts, n_layers, hidden_dim).
    Mean-pools the token dimension for each layer.
    """
    if not texts:
        hidden = int(getattr(model.config, "hidden_size", 0) or 0)
        return np.zeros((0, len(layers), hidden), dtype=np.float32)

    all_embs = []
    n_batches = (len(texts) + batch_size - 1) // batch_size
    for i in tqdm(range(0, len(texts), batch_size), total=n_batches, desc="Embedding text batches", unit="batch"):
        batch = texts[i:i + batch_size]
        enc   = tok(batch, return_tensors="pt", padding=True,
                truncation=True, max_length=128).to(model_device(model))
        out   = model(**enc, output_hidden_states=True)
        # out.hidden_states: tuple of (n_layers+1) × (B, T, H)
        hs = out.hidden_states          # includes embedding layer at index 0
        sel = [hs[l] for l in layers]  # pick requested layers
        # mean-pool over tokens (mask padding)
        mask = enc["attention_mask"].unsqueeze(-1).float()  # (B, T, 1)
        emb  = []
        for h in sel:
            pooled = (h * mask).sum(1) / mask.sum(1)   # (B, H)
            emb.append(pooled.cpu().float().numpy())
        emb = np.stack(emb, axis=1)    # (B, n_layers, H)
        all_embs.append(emb)
    return np.concatenate(all_embs, axis=0)   # (N, n_layers, H)


# ── Main ───────────────────────────────────────────────────────────────────

def process_subject(sub_str, features_dir, segments, tok, model, layers, out_dir,
                    skip_existing=False, embed_batch_size=8):
    if skip_existing and (out_dir / "llm_embeddings.npy").exists() and (out_dir / "labels.npy").exists():
        print(f"  [SKIP] {sub_str} already aligned at {out_dir}")
        return

    feat_dir = Path(features_dir) / sub_str
    meta     = pd.read_csv(feat_dir / "window_meta.csv")

    labels = match_windows_to_segments(meta, segments)
    meta["label_idx"] = labels
    meta.to_csv(feat_dir / "window_meta.csv", index=False)

    # Only embed unique segments (avoids repeated API calls)
    unique_idxs = sorted(set(labels[labels >= 0]))
    seg_texts   = [segments[i]["text"] for i in unique_idxs]
    if not seg_texts:
        raise RuntimeError("No valid transcript segments matched EEG windows for this subject.")

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    seg_cache = cache_dir / "seg_embs.npy"
    idx_cache = cache_dir / "unique_idxs.npy"

    if seg_cache.exists() and idx_cache.exists():
        cached_idxs = np.load(idx_cache)
        if len(cached_idxs) == len(unique_idxs) and np.array_equal(cached_idxs, np.array(unique_idxs)):
            seg_embs = np.load(seg_cache)
            print(f"  Reusing cached segment embeddings for {len(seg_texts)} segments")
        else:
            print(f"  Embedding {len(seg_texts)} unique segments …")
            seg_embs = embed_texts(seg_texts, tok, model, layers, batch_size=embed_batch_size)  # (U, L, H)
            np.save(seg_cache, seg_embs)
            np.save(idx_cache, np.array(unique_idxs, dtype=np.int64))
    else:
        print(f"  Embedding {len(seg_texts)} unique segments …")
        seg_embs = embed_texts(seg_texts, tok, model, layers, batch_size=embed_batch_size)  # (U, L, H)
        np.save(seg_cache, seg_embs)
        np.save(idx_cache, np.array(unique_idxs, dtype=np.int64))

    # Map back to per-window embeddings
    idx_to_pos = {idx: pos for pos, idx in enumerate(unique_idxs)}
    win_embs = np.zeros((len(meta), len(layers), seg_embs.shape[-1]), dtype=np.float32)
    for i, lab in tqdm(enumerate(labels), total=len(labels), desc="Mapping embeddings to windows", leave=False, unit="win"):
        if lab in idx_to_pos:
            win_embs[i] = seg_embs[idx_to_pos[lab]]

    np.save(out_dir / "llm_embeddings.npy", win_embs)
    np.save(out_dir / "labels.npy",         labels)
    print(f"  Saved → {out_dir}  shape={win_embs.shape}")


def main(args):
    features_dir = Path(args.features_dir)
    out_root = Path(args.output_dir)
    layers = [int(l) for l in args.layers]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load the task map (Table S2)
    with open("task_map.json", "r") as f:
        task_map = json.load(f)

    # 2. Load all possible transcripts
    transcript_dir = Path(args.transcript_dir)
    transcripts = load_transcripts_by_task(transcript_dir)

    # 3. Load LLM
    tok, model = load_model(args.model_name, device, prefer_8bit=args.prefer_8bit)
    normalize_model_config(model)
    layers = resolve_layers(layers, model)

    subjects = sorted([d.name for d in features_dir.iterdir() if d.is_dir() and d.name.startswith("sub-")])
    if args.subjects:
        subjects = [s for s in subjects if s in args.subjects]

    for sub in tqdm(subjects, desc="Aligning Subjects"):
        # Read EEG run ids for this subject, to support mixed/multitalker defaults.
        try:
            meta = pd.read_csv(features_dir / sub / "window_meta.csv")
            runs = sorted(set(int(r) for r in meta["run"].tolist()))
        except Exception:
            runs = None
        # 4. Generate subject-specific segments based on their unique run order
        sub_segments = build_segments_for_subject(sub, task_map, transcripts, runs=runs)
        
        if not sub_segments:
            print(f"  [SKIP] No mapping or segments for {sub}")
            continue

        # Save segments.json per subject folder for traceability
        sub_out_dir = out_root / sub / args.model_tag
        sub_out_dir.mkdir(parents=True, exist_ok=True)
        with open(sub_out_dir / "segments.json", "w") as f:
            json.dump(sub_segments, f, indent=2)

        try:
            process_subject(sub, args.features_dir, sub_segments, tok, model, layers, sub_out_dir,
                            skip_existing=args.skip_existing,
                            embed_batch_size=args.embed_batch_size)
        except Exception as e:
            print(f"  [FAIL] {sub}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_dir",    default="features")
    parser.add_argument("--transcript_dir",  default="../le_petit_dataset/ds005345-download/stimuli")
    parser.add_argument("--annotation_dir",  default=None,
                        help="Optional annotation directory with word-level CSV/TSV files")
    parser.add_argument("--model_name",      default="Qwen/Qwen3-1.7B")
    parser.add_argument("--model_tag",       default="qwen3_1.7b")
    parser.add_argument("--output_dir",      default="aligned")
    parser.add_argument("--layers",          nargs="+", default=["8", "16", "24"])
    parser.add_argument("--subjects",        nargs="+", default=None)
    parser.add_argument("--skip_existing",   action="store_true",
                        help="Skip subjects that already have llm_embeddings.npy and labels.npy")
    parser.add_argument("--embed_batch_size", type=int, default=8,
                        help="Batch size used while embedding transcript segments")
    parser.add_argument("--prefer_8bit", action="store_true",
                        help="Prefer 8-bit loading (recommended for very large models like LLaDA-8B)")
    main(parser.parse_args())
