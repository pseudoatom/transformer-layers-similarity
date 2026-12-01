"""Temporary, cache-free GPT-NeoX execution routes (no parameter changes)."""
from contextlib import contextmanager
from dataclasses import dataclass
import random
import torch


@dataclass(frozen=True)
class Route:
    name: str
    order: tuple[int, ...]


def neox_layers(model):
    if getattr(getattr(model, 'config', None), 'model_type', None) != 'gpt_neox':
        raise ValueError('Interventions currently support GPT-NeoX/Pythia only')
    backbone = getattr(model, 'gpt_neox', None)
    layers = getattr(backbone, 'layers', None)
    if not isinstance(layers, torch.nn.ModuleList) or len(layers) != model.config.num_hidden_layers:
        raise ValueError('Expected the original GPT-NeoX ModuleList and configured depth')
    if model.training:
        raise ValueError('Interventions require eval mode')
    return backbone, layers


def make_routes(n: int, middle_start: int, middle_stop: int, skip_count: int, seed: int):
    """All indices zero-based; stop is exclusive. Matched contiguous deletions."""
    if not 0 < middle_start < middle_stop < n:
        raise ValueError('Require 0 < middle_start < middle_stop < number of blocks')
    if not 1 <= skip_count <= min(middle_start, middle_stop-middle_start, n-middle_stop):
        raise ValueError('skip_count must fit all three regions')
    order = tuple(range(n))
    center = middle_start + (middle_stop-middle_start-skip_count)//2
    def skip(name, start):
        return Route(name, tuple(i for i in order if not start <= i < start+skip_count))
    middle = list(order[middle_start:middle_stop])
    shuffled = middle.copy()
    random.Random(seed).shuffle(shuffled)
    if shuffled == middle and len(middle) > 1:
        shuffled = shuffled[1:] + shuffled[:1]
    if len(middle) < 2:
        raise ValueError('Middle region must contain at least two blocks')
    return [Route('baseline', order), skip('skip_early', 0), skip('skip_middle', center),
            skip('skip_late', n-skip_count),
            Route('reverse_middle', order[:middle_start]+tuple(reversed(middle))+order[middle_stop:]),
            Route('shuffle_middle', order[:middle_start]+tuple(shuffled)+order[middle_stop:])]


@contextmanager
def temporary_route(model, order):
    """Keep original depth metadata and restore the exact original ModuleList.

    Callers must use cache-free forward passes, never generation or saving.
    Only GPT-NeoX with uniform causal attention is supported. No concurrent use.
    """
    backbone, original = neox_layers(model)
    order = tuple(order)
    if not order or len(order) > len(original) or len(set(order)) != len(order) or any(type(i) is not int or not 0 <= i < len(original) for i in order):
        raise ValueError('Route must contain unique valid block indices (no repeats)')
    backbone.layers = torch.nn.ModuleList([original[i] for i in order])
    try:
        yield
    finally:
        backbone.layers = original


@torch.inference_mode()
def probe_route(bundle, original_layers, order, ids):
    """Verify actual executed block order and finite logits on one short probe."""
    seen = []
    handles = []
    try:
        for i, layer in enumerate(original_layers):
            handles.append(layer.register_forward_pre_hook(lambda module, args, i=i: seen.append(i)))
        x = torch.tensor([ids], device=bundle.device, dtype=torch.long)
        logits = bundle.model(input_ids=x, attention_mask=torch.ones_like(x),
                              use_cache=False, return_dict=True).logits.detach().float().cpu()
        if seen != list(order):
            raise RuntimeError(f'Observed layer route {seen} != requested {list(order)}')
        if not torch.isfinite(logits).all():
            raise ValueError('Non-finite probe logits')
        return logits
    finally:
        for handle in handles:
            handle.remove()
