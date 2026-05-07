#!/usr/bin/env python3
"""
Pre-cache the Qwen model to avoid download delays during retrieval evaluation.
Run this once, then the actual evaluation will be fast.

Usage:
  python cache_model.py
"""

import sys
from pathlib import Path

print("[INFO] Pre-caching Qwen model...")
print("[INFO] This will download ~3.4GB. You can cancel with Ctrl+C and retry later.")

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    model_name = "Qwen/Qwen3-1.7B"
    
    print(f"\n[1/2] Caching tokenizer from {model_name}...")
    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    print(f"[✓] Tokenizer cached.")
    
    print(f"\n[2/2] Caching model from {model_name}...")
    print("[INFO] This may take 5-15 minutes depending on your internet speed.")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        torch_dtype="auto",
    )
    print(f"[✓] Model cached.")
    
    print(f"\n[SUCCESS] Qwen model cached successfully!")
    print(f"[INFO] You can now run: python run_local_retrieval.py")
    
except KeyboardInterrupt:
    print("\n[INTERRUPTED] Download cancelled. You can retry later.")
    sys.exit(130)
except Exception as e:
    print(f"\n[ERROR] Failed to cache model: {e}")
    sys.exit(1)
