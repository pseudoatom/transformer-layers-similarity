"""CLI: load benchmark -> frozen model -> validate hidden states.

Run from the repository root: python -m pipeline.run --task lambada
"""

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import torch

from .data import get_input_text, load_examples
from .extraction import iter_hidden_state_batches
from .models import choose_device, load_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default="EleutherAI/pythia-410m")
    p.add_argument("--model-kind", choices=["causal_lm", "encoder"], default="causal_lm")
    p.add_argument("--revision", default=None, help="Optional HF model revision/commit hash")
    p.add_argument("--task", default="lambada")
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--sample-mode", choices=["first", "fixed"], default="first")
    p.add_argument("--text-field", default="auto", help="Prefer prompt; auto tries known input keys")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, mps")
    p.add_argument("--dtype", choices=["auto", "float16", "float32", "bfloat16"], default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", default="results/milestone1/manifest.json")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Selected device:", choose_device(args.device))
    examples = load_examples(args.task, args.samples, args.sample_mode)
    extracted = [get_input_text(example, args.text_field) for example in examples]
    texts = [text for text, _ in extracted]
    fields_used = dict(Counter(field for _, field in extracted))
    print(f"Dataset: {args.task}; examples: {len(texts)}; input fields: {fields_used}")
    print("First input preview:", repr(texts[0][:160]))
    if "text" in fields_used:
        print("NOTE: A raw 'text' field may include a benchmark answer; verify task formatting.")

    bundle = load_model(
        args.model_id, model_kind=args.model_kind, device=args.device,
        dtype=args.dtype, revision=args.revision,
    )
    expected_layers = getattr(bundle.model.config, "num_hidden_layers", None)
    layer_count = None
    feature_size = None
    actual_samples = 0
    lengths: list[int] = []
    first_shape = None

    for result in iter_hidden_state_batches(
        bundle, texts, batch_size=args.batch_size, max_length=args.max_length
    ):
        n_layers = len(result.hidden_states)
        if layer_count is None:
            layer_count = n_layers
            feature_size = result.hidden_states[0].shape[-1]
            first_shape = list(result.hidden_states[0].shape)
            print(
                f"First batch: {n_layers} hidden-state tensors, each "
                f"{first_shape} [batch, padded_tokens, hidden_dim]"
            )
        if layer_count != n_layers:
            raise AssertionError("The number of hidden states changed between batches")
        if any(state.shape[-1] != feature_size for state in result.hidden_states):
            raise AssertionError("Hidden feature sizes differ across layers/batches")
        actual_samples += len(result.sample_indices)
        lengths.extend(result.attention_mask.sum(dim=1).tolist())

    if actual_samples != len(texts):
        raise AssertionError("Incomplete extraction: example count mismatch")
    if expected_layers is not None and layer_count != expected_layers + 1:
        raise AssertionError(
            f"Expected {expected_layers + 1} states (embeddings + blocks), "
            f"got {layer_count}; inspect model-specific output semantics."
        )

    import transformers
    report = {
        "stage": "milestone1_hidden_state_smoke_test",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "model_kind": args.model_kind,
        "requested_revision": args.revision,
        "resolved_revision": getattr(bundle.model.config, "_commit_hash", None),
        "device": str(bundle.device),
        "dtype": str(bundle.dtype),
        "task": args.task,
        "sample_mode": args.sample_mode,
        "seed": args.seed,
        "samples_processed": actual_samples,
        "input_fields": fields_used,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "token_length_min": min(lengths),
        "token_length_max": max(lengths),
        "token_length_mean": sum(lengths) / len(lengths),
        "n_transformer_blocks_config": expected_layers,
        "n_hidden_states": layer_count,
        "hidden_size": feature_size,
        "first_batch_state_shape": first_shape,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"PASS: processed {actual_samples} examples and validated all hidden-state shapes")
    print(f"Manifest written to: {output}")
    return report


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
