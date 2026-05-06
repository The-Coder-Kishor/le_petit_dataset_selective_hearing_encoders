#!/usr/bin/env python3
"""
Probe model loading memory behavior for AutoModelForCausalLM.
Run on the training host to observe system RSS and GPU memory during model.load
"""
import argparse
import time
import subprocess
import sys

try:
    import psutil
except Exception:
    psutil = None

import torch
from transformers import AutoModelForCausalLM


def get_rss_mb():
    if psutil:
        return psutil.Process().memory_info().rss / (1024 ** 2)
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return -1.0


def gpu_mem():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,name,index", "--format=csv,noheader,nounits"]) \
            .decode().strip()
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        return lines
    except Exception:
        return []


def try_load(model_name, device_map, low_cpu_mem_usage, attn_implementation=None):
    print(f"\n=== Loading model: device_map={device_map} low_cpu_mem_usage={low_cpu_mem_usage} attn={attn_implementation} ===")
    print(f"RSS before load: {get_rss_mb():.1f} MB")
    print("GPU before load:")
    for g in gpu_mem():
        print("  ", g)
    kwargs = {"trust_remote_code": True, "dtype": torch.float16}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if device_map is not None:
        kwargs["device_map"] = device_map
    if low_cpu_mem_usage is not None:
        kwargs["low_cpu_mem_usage"] = low_cpu_mem_usage

    t0 = time.time()
    try:
        m = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        t = time.time() - t0
        print(f"Loaded model in {t:.1f}s")
        print(f"RSS after load: {get_rss_mb():.1f} MB")
        print("GPU after load:")
        for g in gpu_mem():
            print("  ", g)
        # keep model alive a bit
        print("Holding model in memory for 10s...")
        time.sleep(10)
        del m
        torch.cuda.empty_cache()
        print(f"RSS after delete: {get_rss_mb():.1f} MB")
    except Exception as e:
        print(f"[ERROR] load failed: {e}")
        print(f"RSS at error: {get_rss_mb():.1f} MB")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--tries", type=int, default=2)
    p.add_argument("--attn", default=None)
    args = p.parse_args()

    # Try auto sharded + low_cpu_mem_usage
    try_load(args.model_name, device_map="auto", low_cpu_mem_usage=True, attn_implementation=args.attn)
    # Try auto without sdpa
    try_load(args.model_name, device_map="auto", low_cpu_mem_usage=True)
    # Try device_map=None (single-GPU) - warning: likely OOM if single GPU insufficient
    try_load(args.model_name, device_map=None, low_cpu_mem_usage=True)

