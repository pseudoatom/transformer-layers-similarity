"""Stream attention patterns and compare heads with base-2 Jensen–Shannon divergence."""
from dataclasses import dataclass
from collections.abc import Iterator, Sequence, Iterable

import torch

from .models import ModelBundle


@dataclass(frozen=True)
class AttentionExample:
    # [layers * heads, selected queries, valid keys], on analysis device
    patterns: torch.Tensor
    n_layers: int
    heads_per_layer: int
    sample_index: int


@dataclass(frozen=True)
class HeadResult:
    matrix: torch.Tensor  # CPU float64, divergence (zero diagonal)
    n_examples: int
    n_layers: int
    heads_per_layer: int
    token_length_min: int
    token_length_max: int
    token_length_mean: float
    n_queries: int
    method: str = 'js_divergence'

    @property
    def n_heads(self):
        return self.n_layers * self.heads_per_layer


def query_positions(length: int, max_queries: int) -> torch.Tensor:
    """Deterministic midpoints of equal-width bins; zero means every valid query."""
    if length < 1 or max_queries < 0:
        raise ValueError('length must be positive and max_queries nonnegative')
    n = min(length, max_queries) if max_queries else length
    return ((2 * torch.arange(n) + 1) * length) // (2 * n)


def select_attention_example(attentions, mask, example_index, *, max_queries=8,
                             sample_index=0, analysis_device='cpu') -> AttentionExample:
    """Remove padding on both axes; retain corresponding query rows in every head."""
    if not attentions or mask.ndim != 2 or not 0 <= example_index < mask.shape[0]:
        raise ValueError('Missing attention weights or invalid mask/index')
    valid = mask[example_index].bool().nonzero(as_tuple=True)[0]
    positions = query_positions(valid.numel(), max_queries)
    queries = valid[positions.to(valid.device)]
    heads = None
    chunks = []
    for layer in attentions:
        if not isinstance(layer, torch.Tensor) or layer.ndim != 4 or layer.shape[0] != mask.shape[0] or layer.shape[-2:] != (mask.shape[1], mask.shape[1]):
            raise ValueError('Expected full self-attention weights [batch, heads, tokens, tokens]')
        if heads is None:
            heads = layer.shape[1]
        if layer.shape[1] != heads or heads < 1:
            raise ValueError('Head count varies by layer; an architecture adapter is required')
        rows = layer[example_index].index_select(1, queries.to(layer.device)).index_select(2, valid.to(layer.device))
        chunks.append(rows.detach().to(device=analysis_device, dtype=torch.float32))
    p = torch.cat(chunks, dim=0)
    if not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError('Attention weights must be finite and nonnegative')
    sums = p.sum(dim=-1, keepdim=True)
    # Eager softmax probabilities may be rounded in FP16/BF16. Reject malformed rows.
    if ((sums - 1).abs() > 0.02).any():
        raise ValueError('Valid attention rows do not sum to 1 within 0.02; verify backend/masking')
    return AttentionExample(p / sums, len(attentions), heads, sample_index)


@torch.inference_mode()
def iter_attention_examples(bundle: ModelBundle, texts: Sequence[str], *, batch_size=1,
                            max_length=512, max_queries=8, analysis_device=None) -> Iterator[AttentionExample]:
    """Use native returned attention probabilities, without storing full datasets."""
    if batch_size < 1 or max_length < 1 or max_queries < 0 or not texts:
        raise ValueError('Invalid batch size, max length, query count or empty texts')
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError('All texts must be nonempty strings')
    device = analysis_device if analysis_device is not None else (bundle.device if bundle.device.type == 'cuda' else 'cpu')
    bundle.model.eval()
    for start in range(0, len(texts), batch_size):
        tokens = bundle.tokenizer(list(texts[start:start + batch_size]), padding=True,
                                  truncation=True, max_length=max_length,
                                  return_tensors='pt', return_attention_mask=True)
        inputs = {k: v.to(bundle.device) for k, v in tokens.items()}
        kwargs = dict(output_attentions=True, return_dict=True)
        if bundle.model_kind == 'causal_lm':
            kwargs['use_cache'] = False
        output = bundle.model(**inputs, **kwargs)
        attentions = getattr(output, 'attentions', None)
        if not attentions or any(a is None for a in attentions):
            raise RuntimeError('Model did not return attention probabilities; use eager attention or a model-specific adapter')
        expected = getattr(bundle.model.config, 'num_hidden_layers', None)
        if expected is not None and len(attentions) != expected:
            raise ValueError('Returned attention layer count differs from model configuration')
        expected_heads = getattr(bundle.model.config, 'num_attention_heads', None)
        for i in range(len(tokens['attention_mask'])):
            ex = select_attention_example(attentions, tokens['attention_mask'], i,
                                          max_queries=max_queries, sample_index=start+i,
                                          analysis_device=device)
            if expected_heads is not None and ex.heads_per_layer != expected_heads:
                raise ValueError('Returned head count differs from configured query heads')
            yield ex
            del ex
        del output, attentions, inputs, tokens


def _entropy(p):
    return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log2()).sum(dim=-1)


@torch.inference_mode()
def pairwise_js_divergence(patterns: torch.Tensor, *, head_chunk=16, query_chunk=8) -> torch.Tensor:
    """Mean row-wise JSD for one example. Chunk head pairs and queries to bound memory.

    Input is [heads, queries, keys], normalized along keys. Result is CPU float64.
    """
    if patterns.ndim != 3 or min(patterns.shape) < 1 or head_chunk < 1 or query_chunk < 1:
        raise ValueError('Expected nonempty [heads,queries,keys] and positive chunk sizes')
    p = patterns.detach().to(dtype=torch.float32)
    if not torch.isfinite(p).all() or (p < 0).any() or ((p.sum(-1)-1).abs() > 1e-5).any():
        raise ValueError('Expected finite, nonnegative, normalized probabilities')
    h, q, _ = p.shape
    entropy = _entropy(p)
    matrix = torch.zeros((h, h), dtype=torch.float32, device=p.device)
    for a in range(0, h, head_chunk):
        for b in range(a, h, head_chunk):
            aa, bb = min(a+head_chunk,h), min(b+head_chunk,h)
            # Keep accumulator on analysis device (FP32 also works on MPS).
            total = torch.zeros((aa-a, bb-b), device=p.device, dtype=torch.float32)
            for k in range(0, q, query_chunk):
                end = min(k+query_chunk,q)
                mixture = (p[a:aa,None,k:end,:] + p[None,b:bb,k:end,:]) * 0.5
                values = _entropy(mixture) - (entropy[a:aa,None,k:end] + entropy[None,b:bb,k:end]) * 0.5
                total += values.sum(dim=-1)
            block = total / q
            matrix[a:aa,b:bb] = block
            if a != b:
                matrix[b:bb,a:aa] = block.T
    matrix = matrix.to(device='cpu', dtype=torch.float64)
    if matrix.min() < -1e-5 or matrix.max() > 1+1e-5 or matrix.diag().abs().max() > 1e-5:
        raise ValueError('JSD outside numerical tolerance')
    matrix = ((matrix + matrix.T) * 0.5).clamp(0, 1)
    matrix.fill_diagonal_(0)
    return matrix


def compute_head_divergence(examples: Iterable[AttentionExample], *, head_chunk=16,
                            query_chunk=8) -> HeadResult:
    total = None
    lengths = []
    queries = 0
    seen = set()
    shape = None
    for ex in examples:
        current = (ex.n_layers, ex.heads_per_layer)
        if shape is None:
            shape = current
        if current != shape or ex.patterns.shape[0] != current[0]*current[1]:
            raise ValueError('Inconsistent attention head layout')
        if ex.sample_index in seen:
            raise ValueError('Duplicate sample index')
        seen.add(ex.sample_index)
        matrix = pairwise_js_divergence(ex.patterns, head_chunk=head_chunk, query_chunk=query_chunk)
        total = matrix if total is None else total + matrix
        lengths.append(ex.patterns.shape[-1])
        queries += ex.patterns.shape[1]
    if total is None:
        raise ValueError('No attention examples processed')
    return HeadResult(total / len(lengths), len(lengths), *shape, min(lengths),
                      max(lengths), sum(lengths)/len(lengths), queries)
