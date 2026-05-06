"""
Centralized compatibility shim for remote LLaDA HF models.

Some remote model wrappers (notably LLaDA) can trip Transformer's / Accelerate's
weight-tying helpers, expecting attributes like `all_tied_weights_keys`.

This module provides `enable_llada_compat(model_name)` which patches the minimal
attributes used during loading so the codebase can reliably run SI/IT/LoRA/eval.
"""

from __future__ import annotations

import torch
from transformers.modeling_utils import PreTrainedModel


def enable_llada_compat(model_name: str) -> None:
    if "llada" not in str(model_name).lower():
        return

    # 1) Patch torch.nn.Module.all_tied_weights_keys if missing.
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

        torch.nn.Module.all_tied_weights_keys = _all_tied_weights_keys  # type: ignore[attr-defined]
    torch.nn.Module._llada_tied_patch = True  # type: ignore[attr-defined]

    # 2) Patch PreTrainedModel._finalize_model_loading to tolerate older signatures.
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

                # Best-effort tie weights if possible; otherwise continue.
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
            PreTrainedModel._finalize_model_loading = classmethod(_patched_finalize)  # type: ignore[method-assign]
        elif is_staticmethod:
            PreTrainedModel._finalize_model_loading = staticmethod(_patched_finalize)  # type: ignore[method-assign]
        else:
            PreTrainedModel._finalize_model_loading = _patched_finalize  # type: ignore[method-assign]
        PreTrainedModel._llada_finalize_patch = True  # type: ignore[attr-defined]


