"""Architecture adapters for pre-output-projection attention head representations."""
from dataclasses import dataclass
from collections.abc import Iterator, Sequence

import torch

from .extraction import HiddenStateBatch
from .models import ModelBundle
from .similarity import SUPPORTED_METHODS

HEAD_OUTPUT_METHODS = tuple(f"head_{method}" for method in SUPPORTED_METHODS)


@dataclass(frozen=True)
class HeadLayout:
    projections: tuple[torch.nn.Module, ...]
    heads_per_layer: int
    head_dim: int
    adapter: str

    @property
    def n_layers(self):
        return len(self.projections)

    @property
    def n_heads(self):
        return self.n_layers * self.heads_per_layer


def _gpt_neox_layout(model):
    config = model.config
    # Pythia is GPTNeoXForCausalLM; GPTNeoXModel is also supported.
    base = getattr(model, "gpt_neox", model)
    layers = base.layers
    heads = int(config.num_attention_heads)
    width = int(config.hidden_size)
    if heads < 1 or width < 1 or width % heads:
        raise ValueError("Invalid GPT-NeoX attention head layout")
    projections = tuple(layer.attention.dense for layer in layers)
    if len(projections) != config.num_hidden_layers or not projections:
        raise ValueError("Unexpected GPT-NeoX layer count")
    if len({id(p) for p in projections}) != len(projections):
        raise ValueError("Shared attention projections are not supported")
    if any(not isinstance(p, torch.nn.Linear) or p.in_features != width for p in projections):
        raise ValueError("Unexpected GPT-NeoX attention output projection")
    return HeadLayout(projections, heads, width // heads, "gpt_neox.attention.dense.input")


def _qwen2_layout(model):
    config = model.config
    base = getattr(model, "model", model)
    heads = int(config.num_attention_heads)
    dim = int(getattr(config, "head_dim", None) or config.hidden_size // heads)
    projections = tuple(layer.self_attn.o_proj for layer in base.layers)
    if heads < 1 or dim < 1 or len(projections) != config.num_hidden_layers or not projections:
        raise ValueError("Invalid Qwen2 query-head layout")
    if len({id(p) for p in projections}) != len(projections) or any(
            not isinstance(p, torch.nn.Linear) or p.in_features != heads * dim for p in projections):
        raise ValueError("Unexpected Qwen2 output projection layout")
    return HeadLayout(projections, heads, dim, "qwen2.self_attn.o_proj.input")


HEAD_ADAPTERS = {"gpt_neox": _gpt_neox_layout, "qwen2": _qwen2_layout}


def resolve_head_layout(model):
    family = getattr(model.config, "model_type", None)
    if family not in HEAD_ADAPTERS:
        raise ValueError(f"Head-output extraction is unsupported for {family!r}; supported: {list(HEAD_ADAPTERS)}")
    return HEAD_ADAPTERS[family](model)


def iter_head_output_batches(bundle: ModelBundle, texts: Sequence[str], *,
                             batch_size: int = 1, max_length: int = 128,
                             layout: HeadLayout | None = None) -> Iterator[HiddenStateBatch]:
    """Yield one CPU [B,T,D_head] tensor per head, in layer-major order.

    Hook the input of the output projection, where individual head vectors are
    concatenated. Reuse the representation-batch contract, without claiming
    that these tensors are residual-stream hidden states. Hooks exist only
    for a single forward pass and do not alter model outputs.
    """
    if batch_size < 1 or max_length < 1 or not texts:
        raise ValueError("Require positive batch size, max length and nonempty texts")
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("All texts must be nonempty strings")
    layout = layout or resolve_head_layout(bundle.model)
    bundle.model.eval()
    for start in range(0, len(texts), batch_size):
        with torch.inference_mode():
            tokens = bundle.tokenizer(list(texts[start:start+batch_size]), padding=True,
                truncation=True, max_length=max_length, return_tensors="pt", return_attention_mask=True)
            mask = tokens["attention_mask"].to(device="cpu", dtype=torch.bool)
            if mask.ndim != 2 or not mask.any(dim=1).all():
                raise ValueError("Invalid or all-padding attention mask")
            inputs = {k: v.to(bundle.device) for k, v in tokens.items()}
            captures = {}
            handles = []

            def make_hook(index):
                def hook(module, args):
                    if index in captures:
                        raise RuntimeError(f"Projection {index} invoked twice in one forward")
                    x = args[0]
                    expected = (*mask.shape, layout.heads_per_layer * layout.head_dim)
                    if tuple(x.shape) != expected:
                        raise ValueError(f"Projection {index}: expected {expected}, got {tuple(x.shape)}")
                    cpu = x.detach().to(device="cpu", dtype=torch.float32, copy=True)
                    if not torch.isfinite(cpu[mask]).all():
                        raise ValueError(f"Non-finite valid head outputs at layer {index}; try float32")
                    captures[index] = cpu.reshape(*mask.shape, layout.heads_per_layer, layout.head_dim)
                return hook

            try:
                for i, projection in enumerate(layout.projections):
                    handles.append(projection.register_forward_pre_hook(make_hook(i)))
                kwargs = dict(return_dict=True, output_attentions=False, output_hidden_states=False)
                if bundle.model_kind == "causal_lm":
                    kwargs["use_cache"] = False
                bundle.model(**inputs, **kwargs)
            finally:
                for handle in handles:
                    handle.remove()
            if len(captures) != layout.n_layers:
                raise RuntimeError("Not every attention projection was called")
            states = tuple(captures[i][:, :, h, :] for i in range(layout.n_layers)
                           for h in range(layout.heads_per_layer))
            batch = HiddenStateBatch(states, mask, tuple(range(start, start + mask.shape[0])))
        yield batch
