"""
B2 Step 1 — EEG Feature Extractor
==================================
Loads preprocessed .fif files (from preprocess.py output),
windows them into short epochs aligned to story transcript,
and saves numpy arrays ready for decoder training.

Output per subject:
  features/sub-XX/
    eeg_windows.npy    (N, C, T)  — raw windowed EEG
    eeg_embeddings.npy (N, D)     — PCA-reduced or bandpower features
    window_meta.csv               — onset_sec, run, label_idx

Usage:
    python b2_eeg_feature_extractor.py --input_dir preprocessed_data --output_dir features
"""

import os
import argparse
import numpy as np
import pandas as pd
import mne
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

# ── Config ────────────────────────────────────────────────────────────────
WINDOW_SEC    = 2.0      # EEG window length in seconds
STEP_SEC      = 0.5      # step between consecutive windows
N_PCA_DIMS    = 128      # PCA output dims (D); set None to skip PCA
FREQ_BANDS    = {        # band-power features (alternative to raw)
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta":  (13, 30),
}
USE_BANDPOWER = False    # True → 64ch × 4bands = 256-d; False → raw+PCA


def bandpower(data, sfreq, fmin, fmax):
    """Mean power in a frequency band via Welch, averaged over channels."""
    from scipy.signal import welch
    freqs, psd = welch(data, fs=sfreq, nperseg=min(256, data.shape[-1]))
    idx = np.logical_and(freqs >= fmin, freqs <= fmax)
    return psd[:, idx].mean(axis=1)   # (n_channels,)


def extract_features(raw: mne.io.Raw, n_pca: int):
    sfreq   = raw.info["sfreq"]
    win_s   = int(WINDOW_SEC * sfreq)
    step_s  = int(STEP_SEC   * sfreq)
    data    = raw.get_data(picks="eeg").squeeze()          # (C, T)
    n_ch, n_t = data.shape
    windows, onsets = [], []

    starts = range(0, n_t - win_s, step_s)
    for start in tqdm(starts, total=len(starts), desc="Windowing EEG", leave=False, unit="win"):
        seg = data[:, start:start + win_s]
        windows.append(seg)
        onsets.append(start / sfreq)

    windows = np.stack(windows)   # (N, C, T)

    if USE_BANDPOWER:
        feats = []
        for seg in tqdm(windows, total=len(windows), desc="Bandpower features", leave=False, unit="win"):
            bp = [bandpower(seg, sfreq, lo, hi) for _, (lo, hi) in FREQ_BANDS.items()]
            feats.append(np.concatenate(bp))    # (C * n_bands,)
        embeddings = np.stack(feats)            # (N, C*bands)
    else:
        flat = windows.reshape(len(windows), -1)   # (N, C*T)
        scaler = StandardScaler()
        flat   = scaler.fit_transform(flat)
        if n_pca:
            pca  = PCA(n_components=min(n_pca, flat.shape[0], flat.shape[1]),
                       random_state=42)
            embeddings = pca.fit_transform(flat)   # (N, D)
            print(f"    PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")
        else:
            embeddings = flat

    return windows, embeddings, np.array(onsets)


def process_subject(sub_str: str, input_dir: Path, output_dir: Path, n_pca: int):
    print(f"\n{'='*50}\n  {sub_str}\n{'='*50}")
    sub_out = output_dir / sub_str
    sub_out.mkdir(parents=True, exist_ok=True)

    fif_files = sorted((input_dir / sub_str).glob("*.fif"))
    if not fif_files:
        print(f"  [WARN] No .fif found for {sub_str}, skipping.")
        return

    all_windows, all_emb, all_meta = [], [], []
    run_pbar = tqdm(list(enumerate(fif_files, start=1)), total=len(fif_files), desc=f"{sub_str} runs", unit="run")
    for run_idx, fif in run_pbar:
        print(f"  Loading run {run_idx}: {fif.name}")
        raw = mne.read_epochs(fif, preload=True, verbose=False)
        windows, embeddings, onsets = extract_features(raw, n_pca)
        all_windows.append(windows)
        all_emb.append(embeddings)
        meta = pd.DataFrame({
            "onset_sec": onsets,
            "run":       [run_idx] * len(windows),
            "label_idx": -1    # filled by transcript aligner
        })
        all_meta.append(meta)
        run_pbar.set_postfix(windows=len(windows), emb_dim=embeddings.shape[-1])
        print(f"    Windows: {len(windows)}  |  Emb shape: {embeddings.shape}")

    all_windows = np.concatenate(all_windows, axis=0)
    all_emb     = np.concatenate(all_emb,     axis=0)
    all_meta    = pd.concat(all_meta, ignore_index=True)

    np.save(sub_out / "eeg_windows.npy",    all_windows)
    np.save(sub_out / "eeg_embeddings.npy", all_emb)
    all_meta.to_csv(sub_out / "window_meta.csv", index=False)
    print(f"  Saved → {sub_out}")


def main(args):
    input_dir  = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subjects = sorted([d.name for d in input_dir.iterdir()
                       if d.is_dir() and d.name.startswith("sub-")])
    if args.subjects:
        subjects = [s for s in subjects if s in args.subjects]

    for sub in tqdm(subjects, total=len(subjects), desc="Subjects", unit="sub"):
        try:
            process_subject(sub, input_dir, output_dir, N_PCA_DIMS)
        except Exception as e:
            print(f"  [FAIL] {sub}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir",  default="preprocessed_data")
    parser.add_argument("--output_dir", default="features")
    parser.add_argument("--subjects",   nargs="+", default=None)
    main(parser.parse_args())
