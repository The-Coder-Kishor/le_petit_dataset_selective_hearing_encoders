#!/usr/bin/env python3
"""
Recursive checkpoint driver for the multi-GPU LoRA-aware evaluator copy.

When a checkpoint path contains `LoRA`, the driver uses the multi-GPU LoRA
evaluator so the model can shard across all visible GPUs.
"""

import argparse
import subprocess
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE_EVAL_SCRIPT = ROOT / "run_local_retrieval_for_batch.py"
LORA_EVAL_SCRIPT = ROOT / "run_local_retrieval_for_batch_lora_multigpu.py"


def find_checkpoints(root: Path):
    yield from root.rglob("best_model.pt")


def choose_eval_script(checkpoint: Path, strategy: str) -> Path:
    if strategy == "LoRA":
        return LORA_EVAL_SCRIPT
    if strategy == "SI":
        return BASE_EVAL_SCRIPT
    checkpoint_text = str(checkpoint)
    return LORA_EVAL_SCRIPT if "LoRA" in checkpoint.parts or "LoRA" in checkpoint_text else BASE_EVAL_SCRIPT


def build_command(eval_script: Path, checkpoint: Path, model_name: str, strategy: str) -> list[str]:
    cmd = [
        sys.executable,
        str(eval_script),
        "--checkpoint_file",
        str(checkpoint),
        "--model_name",
        model_name,
    ]
    if eval_script == LORA_EVAL_SCRIPT:
        cmd.extend(["--strategy", "LoRA"])
    return cmd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights_root", required=True)
    p.add_argument("--model_name", default="Qwen/Qwen3-1.7B")
    p.add_argument("--strategy", choices=["auto", "SI", "LoRA"], default="auto")
    p.add_argument("--force", action="store_true")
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

        eval_script = choose_eval_script(ckpt, args.strategy)
        cmd = build_command(eval_script, ckpt, args.model_name, args.strategy)

        print(f"Running {eval_script.name} for {ckpt} -> logging to {log_file}")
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
