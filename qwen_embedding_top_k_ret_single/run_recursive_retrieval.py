#!/usr/bin/env python3
"""
Recursively search for `best_model.pt` files under a root weights directory and
run the batch evaluator `run_local_retrieval_for_batch.py` for each one.

Saves logs and outputs into the same directory as each checkpoint. Skips
directories that already contain `local_retrieval_results.json` unless `--force`
is provided.
"""

import argparse
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
EVAL_SCRIPT = ROOT / "run_local_retrieval_for_batch.py"


def find_checkpoints(root: Path):
    for p in root.rglob("best_model.pt"):
        yield p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights_root", required=True)
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    p.add_argument("--force", action="store_true")
    p.add_argument("--serial", action="store_true", help="Run serially (default).")
    p.add_argument("--parallel_workers", type=int, default=1)
    args = p.parse_args()

    root = Path(args.weights_root)
    if not root.exists():
        print(f"Weights root not found: {root}")
        return 2

    checkpoints = list(find_checkpoints(root))
    if not checkpoints:
        print("No best_model.pt files found.")
        return 0

    print(f"Found {len(checkpoints)} checkpoints.")

    for ckpt in checkpoints:
        out_dir = ckpt.parent
        result_file = out_dir / "local_retrieval_results.json"
        log_file = out_dir / "local_retrieval_run.log"
        if result_file.exists() and not args.force:
            print(f"Skipping {ckpt} (results exist). Use --force to overwrite.")
            continue

        cmd = [sys.executable, str(EVAL_SCRIPT), "--checkpoint_file", str(ckpt), "--model_name", args.model_name]
        print(f"Running evaluator for {ckpt} -> logging to {log_file}")
        with open(log_file, "wb") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
            if rc != 0:
                print(f"Evaluator failed for {ckpt} (rc={rc}), see {log_file}")
            else:
                print(f"Completed {ckpt}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
