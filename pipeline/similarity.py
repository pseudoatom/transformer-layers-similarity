"""Layer similarity across hidden states: per-example cosine and dataset-level linear CKA.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .extraction import HiddenStateBatch


COSINE_METHODS = ("flatten_cosine", "mean_pool_cosine")
SUPPORTED_METHODS = (*COSINE_METHODS, "centered_cosine", "linear_cka")


@dataclass(frozen=True)
class SimilarityResult:
    """Layer-pair similarity matrix with experiment statistics."""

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
    if method not in COSINE_METHODS:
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
        valid_tokens = state[example_index, valid].to(dtype=torch.float64)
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
    """Dispatch to cosine or dataset-level CKA without retaining full token activations.

    Every example contributes one equally weighted similarity matrix, independent
    of the number of tokens it contains or the batch it is processed in.
    """
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {SUPPORTED_METHODS}")

    if method in ("linear_cka", "centered_cosine"):
        return _compute_pooled_similarity(batches, method)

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
            # [layers, layers]; float64 normalization, matmul and accumulation.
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


def linear_cka_matrix(representations: torch.Tensor) -> torch.Tensor:
    """Biased linear CKA, using centered sample Gram matrices.

    Input: [layers, examples, features], with rows aligned across layers.
    Center features across examples, then compare normalized Gram matrices.
    This is exact dataset-level CKA, not an average of batch-level CKA.
    """
    if representations.ndim != 3 or representations.shape[0] == 0:
        raise ValueError("Expected [layers, examples, features]")
    if representations.shape[1] < 3:
        raise ValueError("Linear CKA requires at least three examples (two are degenerate)")
    x = representations.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite CKA representations")
    x = x - x.mean(dim=1, keepdim=True)
    # Normalize before computing Gram matrices for numerical stability.
    norms = torch.linalg.vector_norm(x.flatten(1), dim=1)
    if torch.any(norms == 0):
        raise ValueError("CKA undefined for constant representations across examples")
    x = x / norms[:, None, None]
    gram = (x @ x.transpose(1, 2)).flatten(1)
    gram = gram / torch.linalg.vector_norm(gram, dim=1, keepdim=True)
    matrix = gram @ gram.T
    return ((matrix + matrix.T) / 2).clamp(0, 1)


def centered_cosine_matrix(representations: torch.Tensor) -> torch.Tensor:
    """Mean per-example cosine after subtracting each layer's dataset mean.

    Input [layers, examples, features]. Center over examples, not features.
    Undefined zero-centered vectors are rejected instead of forcing a diagonal.
    """
    if representations.ndim != 3 or representations.shape[0] == 0 or representations.shape[2] == 0:
        raise ValueError("Expected [layers, examples, features]")
    if representations.shape[1] < 3:
        raise ValueError("Centered cosine requires at least three examples")
    x = representations.detach().to(device="cpu", dtype=torch.float64)
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite centered cosine representations")
    x = x - x.mean(dim=1, keepdim=True)
    norms = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    if (norms <= 1e-12).any():
        raise ValueError("Centered cosine undefined for a zero centered vector")
    unit = x / norms
    # Flatten the normalized example vectors, then average their dot products.
    flat = unit.flatten(1)
    matrix = (flat @ flat.T) / x.shape[1]
    return ((matrix + matrix.T) / 2).clamp(-1, 1)


def _compute_pooled_similarity(batches: Iterable[HiddenStateBatch], method: str) -> SimilarityResult:
    # Keep one vector per example per layer, not all token-level activations.
    chunks = []
    lengths = []
    expected_layers = None
    seen = set()
    for batch in batches:
        mask = batch.attention_mask.bool()
        if mask.ndim != 2 or mask.shape[0] != len(batch.sample_indices):
            raise ValueError("Invalid batch mask or sample indices")
        if not batch.hidden_states:
            raise ValueError("Batch has no hidden states")
        if expected_layers is None:
            expected_layers = len(batch.hidden_states)
        if len(batch.hidden_states) != expected_layers:
            raise ValueError("Layer count changed between batches")
        for idx in batch.sample_indices:
            if idx in seen:
                raise ValueError("Duplicate sample index in pooled similarity stream")
            seen.add(idx)
        count = mask.sum(dim=1)
        if torch.any(count == 0):
            raise ValueError("Encountered an all-padding example")
        lengths.extend(count.tolist())
        pooled = []
        for state in batch.hidden_states:
            if state.ndim != 3 or state.shape[:2] != mask.shape:
                raise ValueError("Invalid hidden-state shape")
            valid = state.detach().to(device="cpu", dtype=torch.float64).masked_fill(~mask.cpu().unsqueeze(-1), 0)
            pooled.append(valid.sum(dim=1) / count.cpu()[:, None])
        chunks.append(torch.stack(pooled))
    if not chunks:
        raise ValueError("No examples were processed")
    representations = torch.cat(chunks, dim=1)
    matrix = (linear_cka_matrix(representations) if method == "linear_cka"
              else centered_cosine_matrix(representations))
    return SimilarityResult(matrix, len(lengths), matrix.shape[0], method,
                            min(lengths), max(lengths), sum(lengths) / len(lengths))
