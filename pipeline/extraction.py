"""Stream batches of transformer hidden states without accumulating GPU tensors."""

from dataclasses import dataclass
from collections.abc import Iterator, Sequence

import torch

from .models import ModelBundle


@dataclass
class HiddenStateBatch:
    """One batch of hidden states, transferred to CPU for downstream analysis.

    hidden_states: tuple of [batch, padded_tokens, hidden_size] CPU float32
    attention_mask: [batch, padded_tokens] CPU bool, false on padding
    sample_indices: 0-based indices into input texts

    Index 0 is the embedding output for model families that expose it.
    Model families may apply a final normalization to their last returned state.
    """

    hidden_states: tuple[torch.Tensor, ...]
    attention_mask: torch.Tensor
    sample_indices: tuple[int, ...]


@torch.inference_mode()
def iter_hidden_state_batches(
    bundle: ModelBundle,
    texts: Sequence[str],
    *,
    batch_size: int = 2,
    max_length: int = 128,
) -> Iterator[HiddenStateBatch]:
    """Yield one batch at a time; does not compute similarity or train a model."""
    if batch_size < 1 or max_length < 1:
        raise ValueError("batch_size and max_length must be positive")
    if not texts:
        raise ValueError("texts must not be empty")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("All texts must be non-empty strings")

    bundle.model.eval()
    for start in range(0, len(texts), batch_size):
        batch_texts = list(texts[start : start + batch_size])
        tokens = bundle.tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_attention_mask=True,
        )
        inputs = {k: v.to(bundle.device) for k, v in tokens.items()}
        # Encoder models may not accept use_cache.
        kwargs = {"output_hidden_states": True, "return_dict": True}
        if bundle.model_kind == "causal_lm":
            kwargs["use_cache"] = False
        output = bundle.model(**inputs, **kwargs)
        states = getattr(output, "hidden_states", None)
        if not states:
            raise RuntimeError(
                f"{bundle.model_id} did not return hidden_states. "
                "It may need a model-family-specific extractor."
            )
        mask = tokens["attention_mask"].to(device="cpu", dtype=torch.bool)
        expected_prefix = tuple(mask.shape)
        for i, state in enumerate(states):
            if state.ndim != 3 or tuple(state.shape[:2]) != expected_prefix:
                raise ValueError(
                    f"Hidden state {i} has shape {tuple(state.shape)}; "
                    f"expected [batch, tokens, features] with prefix {expected_prefix}."
                )
        cpu_states = tuple(s.detach().to(device="cpu", dtype=torch.float32) for s in states)
        yield HiddenStateBatch(
            hidden_states=cpu_states,
            attention_mask=mask,
            sample_indices=tuple(range(start, start + len(batch_texts))),
        )
        del output, states, cpu_states, inputs, tokens


def masked_mean_pool(states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Optional representation primitive for later metrics: [B,T,H] -> [B,H].

    Ignores padding (unlike ordinary ``states.mean(dim=1)``).
    Not used to calculate the paper's flattened-token cosine baseline.
    """
    if states.ndim != 3 or attention_mask.shape != states.shape[:2]:
        raise ValueError("Expected states [B,T,H] and attention_mask [B,T]")
    weights = attention_mask.to(device=states.device, dtype=states.dtype).unsqueeze(-1)
    lengths = weights.sum(dim=1)
    if torch.any(lengths == 0):
        raise ValueError("Cannot pool an all-padding sequence")
    return states.masked_fill(~attention_mask.to(device=states.device, dtype=torch.bool).unsqueeze(-1), 0).sum(dim=1) / lengths
