"""Streaming, per-example cosine similarity across hidden states.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .extraction import HiddenStateBatch


SUPPORTED_METHODS = ("flatten_cosine", "mean_pool_cosine")


@dataclass(frozen=True)
class SimilarityResult:
    """Mean of per-example [layers, layers] cosine matrices."""

    matrix: torch.Tensor   # float64, on CPU
    n_examples: int
    n_layers: int
    method: str
    token_length_min: int
    token_length_max: int
    token_length_mean: float


def _representations_for_example(
    batch: HiddenStateBatch,
    example_index: int,
    method: str,
) -> torch.Tensor:
    """Return [layers, features] for one example, excluding padding tokens.

    flatten_cosine: concatenates valid token representations to one vector
        per layer (length varies across examples, but not across layers).
    mean_pool_cosine: averages only valid token representations per layer.

    This is an analysis choice; it is not part of the model forward pass.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {SUPPORTED_METHODS}")

    if not batch.hidden_states:
        raise ValueError("HiddenStateBatch has no hidden states")
    mask = batch.attention_mask
    if mask.ndim != 2 or not (0 <= example_index < mask.shape[0]):
        raise ValueError("Invalid attention mask or example index")
    valid = mask[example_index].bool()
    if not torch.any(valid):
        raise ValueError("Encountered an all-padding example")

    expected_shape = tuple(mask.shape)
    width = batch.hidden_states[0].shape[-1]
    vectors = []
    for layer_number, state in enumerate(batch.hidden_states):
        if state.ndim != 3 or tuple(state.shape[:2]) != expected_shape or state.shape[-1] != width:
            raise ValueError(f"Hidden state {layer_number} has incompatible shape")
        # Valid token positions are identical for every layer of an example.
        valid_tokens = state[example_index, valid].to(dtype=torch.float32)
        if method == "flatten_cosine":
            vector = valid_tokens.reshape(-1)
        else:
            vector = valid_tokens.mean(dim=0)
        vectors.append(vector)

    representations = torch.stack(vectors, dim=0)
    norms = torch.linalg.vector_norm(representations, dim=1)
    if not torch.isfinite(representations).all() or (norms <= 1e-12).any():
        raise ValueError("Non-finite or zero-length representation detected")
    return representations


def compute_similarity(
    batches: Iterable[HiddenStateBatch],
    *,
    method: str = "flatten_cosine",
) -> SimilarityResult:
    """Average per-example layer-pair cosine similarities without retaining activations.

    Every example contributes one equally weighted similarity matrix, independent
    of the number of tokens it contains or the batch it is processed in.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {SUPPORTED_METHODS}")

    total: torch.Tensor | None = None
    n_examples = 0
    n_layers: int | None = None
    length_sum = 0
    min_length: int | None = None
    max_length = 0

    for batch in batches:
        layer_count = len(batch.hidden_states)
        if n_layers is None:
            n_layers = layer_count
            total = torch.zeros((n_layers, n_layers), dtype=torch.float64)
        if layer_count != n_layers:
            raise ValueError("Layer count changed between batches")
        if batch.attention_mask.shape[0] != len(batch.sample_indices):
            raise ValueError("Batch size and sample_indices count differ")

        for i in range(len(batch.sample_indices)):
            representations = _representations_for_example(batch, i, method)
            unit_vectors = F.normalize(representations, dim=1)
            # [layers, layers]; float32 matmul, accumulate in float64.
            example_matrix = unit_vectors @ unit_vectors.T
            total += example_matrix.to(dtype=torch.float64)
            tokens = int(batch.attention_mask[i].sum().item())
            min_length = tokens if min_length is None else min(min_length, tokens)
            max_length = max(max_length, tokens)
            length_sum += tokens
            n_examples += 1

    if total is None or n_examples == 0 or n_layers is None or min_length is None:
        raise ValueError("No examples were processed")
    mean = total / n_examples
    # Remove tiny asymmetric floating-point errors; not a post-hoc visual trick.
    mean = (mean + mean.T) / 2
    return SimilarityResult(
        matrix=mean,
        n_examples=n_examples,
        n_layers=n_layers,
        method=method,
        token_length_min=min_length,
        token_length_max=max_length,
        token_length_mean=length_sum / n_examples,
    )
