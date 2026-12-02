"""Model/tokenizer adapter: analysis code does not depend on model family."""

from dataclasses import dataclass
from typing import Any

import re
from pathlib import Path

import torch


@dataclass
class ModelBundle:
    model: torch.nn.Module
    tokenizer: Any
    device: torch.device
    dtype: torch.dtype
    model_id: str
    model_kind: str


def checkpoint_revision(bundle: ModelBundle, requested: str | None = None) -> str | None:
    revision = getattr(bundle.model.config, "_commit_hash", None)
    if revision:
        return revision
    if (requested and re.fullmatch(r"[0-9a-fA-F]{40}", requested)
            and not Path(bundle.model_id).exists()):
        return requested.lower()
    return None


def choose_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def choose_dtype(requested: str, device: torch.device) -> torch.dtype:
    if requested == "auto":
        return torch.float16 if device.type == "cuda" else torch.float32
    options = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if requested not in options:
        raise ValueError(f"dtype must be 'auto' or one of {list(options)}")
    if device.type == "cpu" and requested == "float16":
        raise ValueError("float16 on CPU is not recommended; use float32")
    return options[requested]


def load_model(
    model_id: str = "EleutherAI/pythia-410m",
    *,
    model_kind: str = "causal_lm",
    device: str = "auto",
    dtype: str = "auto",
    revision: str | None = None,
    attn_implementation: str | None = None,
) -> ModelBundle:
    """Load a Hugging Face model and tokenizer for frozen inference.

    ``causal_lm`` is appropriate for Pythia and similar GPT-style models.
    ``encoder`` is an extension point for BERT-like models in future stages.
    Architecture-specific head extraction can be another adapter later.
    """
    if model_kind not in ("causal_lm", "encoder"):
        raise ValueError("model_kind must be 'causal_lm' or 'encoder'")

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    torch_device = choose_device(device)
    torch_dtype = choose_dtype(dtype, torch_device)
    common: dict[str, Any] = {"trust_remote_code": False}
    if revision is not None:
        common["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_id, **common)

    # Do not add a new vocabulary token: that would require resizing embeddings.
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError(
                "Tokenizer has no pad_token or eos_token. Configure an appropriate "
                "pad token in a model-specific adapter."
            )
    tokenizer.padding_side = "right"  # mask padded tokens during analysis

    model_class = AutoModelForCausalLM if model_kind == "causal_lm" else AutoModel
    model_kwargs = dict(common)
    if attn_implementation is not None:
        model_kwargs["attn_implementation"] = attn_implementation
    # Qwen3.5 official checkpoints use a multimodal outer config. Recent
    # Transformers provides a text-only conversion via the explicit class.
    if model_kind == "causal_lm" and model_id.lower().startswith("qwen/qwen3.5-"):
        try:
            from transformers import Qwen3_5ForCausalLM
        except ImportError as exc:
            raise RuntimeError("Qwen3.5 requires a Transformers build with Qwen3_5ForCausalLM") from exc
        model, loading = Qwen3_5ForCausalLM.from_pretrained(
            model_id, dtype=torch_dtype, output_loading_info=True, **model_kwargs)
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError(f"Qwen3.5 text checkpoint conversion did not load cleanly: {loading}")
    else:
        model = model_class.from_pretrained(model_id, dtype=torch_dtype, **model_kwargs)
    model.to(torch_device)
    model.requires_grad_(False)
    model.eval()
    return ModelBundle(model, tokenizer, torch_device, torch_dtype, model_id, model_kind)
