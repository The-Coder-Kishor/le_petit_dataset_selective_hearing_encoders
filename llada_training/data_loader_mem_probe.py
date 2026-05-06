#!/usr/bin/env python3
"""
Quick probe to measure DataLoader / system RAM usage for EEGDecoderDataset.
Run on the same machine where training is executed to check for system-RAM buffering.
"""
import argparse
import time
import sys

try:
    import psutil
except Exception:
    psutil = None

import torch
from torch.utils.data import DataLoader
from b2_model import EEGDecoderDataset


def get_rss_mb():
    if psutil:
        return psutil.Process().memory_info().rss / (1024 ** 2)
    try:
        import resource
        # ru_maxrss is in kilobytes on Linux
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return -1.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aligned_dir", required=True)
    p.add_argument("--layer_idx", type=int, default=-1)
    p.add_argument("--subjects", default="")
    p.add_argument("--split", default="train")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--iters", type=int, default=20, help="how many batches to iterate")
    args = p.parse_args()

    subject_list = [s for s in str(args.subjects).split() if s.strip()] if args.subjects else None

    print(f"Creating dataset (split={args.split}) — aligned_dir={args.aligned_dir} layer_idx={args.layer_idx} subjects={subject_list}")
    ds = EEGDecoderDataset(args.aligned_dir, layer_idx=args.layer_idx, subject_list=subject_list, split=args.split, include_text=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=(args.split=="train"), num_workers=args.num_workers, pin_memory=False)

    print(f"Dataset len={len(ds):,}, batch_size={args.batch_size}, num_workers={args.num_workers}")
    print(f"Initial RSS MB: {get_rss_mb():.1f}")

    for i, batch in enumerate(dl):
        if i >= args.iters:
            break
        rss = get_rss_mb()
        cuda_reserved = torch.cuda.memory_reserved() if torch.cuda.is_available() else 0
        cuda_alloc = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        print(f"iter={i:03d}  RSS_MB={rss:.1f}  cuda_reserved_MB={cuda_reserved/1024**2:.1f}  cuda_alloc_MB={cuda_alloc/1024**2:.1f}")
        # small pause to allow prefetchers to act
        time.sleep(0.2)

    print(f"Final RSS MB: {get_rss_mb():.1f}")


if __name__ == '__main__':
    main()

