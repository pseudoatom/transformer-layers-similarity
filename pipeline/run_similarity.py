"""CLI: benchmark -> frozen model -> cosine matrix -> heatmap.

Example:
python -m pipeline.run_similarity --task lambada --samples 100 --method flatten_cosine
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .data import get_input_text, load_examples
from .extraction import iter_hidden_state_batches
from .evaluation import evaluate
from .export import sampling_metadata
from .models import load_model
from .similarity import SUPPORTED_METHODS, compute_similarity
from .visualization import save_similarity_heatmap


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default="EleutherAI/pythia-410m")
    parser.add_argument("--model-kind", choices=["causal_lm", "encoder"], default="causal_lm")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--task", default="lambada")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--sample-mode", choices=["first", "fixed"], default="first")
    parser.add_argument("--text-field", default="prompt")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "float16", "float32", "bfloat16"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=SUPPORTED_METHODS, default="flatten_cosine")
    parser.add_argument("--output-dir", default="results/milestone2")
    parser.add_argument("--vmin", type=float, default=None, help="Optional color scale minimum for comparable plots")
    parser.add_argument("--diagnose-lengths", action="store_true", help="Measure untruncated token lengths")
    parser.add_argument("--evaluate", action="store_true", help="Also score benchmark targets using the same model and sample selection")
    parser.add_argument("--eval-context-field", default=None, help="Field containing only the context, without the target or answer choices")
    parser.add_argument("--eval-answer-field", default=None, help="Target text (LAMBADA) or zero-based choice index (HellaSwag)")
    parser.add_argument("--eval-choices-field", default="choices")
    parser.add_argument("--export-atlas", action="store_true", help="Also write validated Layer Atlas JSON")
    return parser.parse_args(argv)


def diagnose_lengths(tokenizer, texts: list[str], max_length: int) -> dict:
    lengths = []
    for start in range(0, len(texts), 32):
        encoded = tokenizer(texts[start:start + 32], padding=False, truncation=False,
                            return_attention_mask=False, verbose=False)
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return {"n_truncated": sum(length > max_length for length in lengths),
            "original_min": min(lengths), "original_max": max(lengths),
            "original_mean": sum(lengths) / len(lengths)}


def run(args: argparse.Namespace) -> dict:
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.evaluate and (not args.eval_context_field or not args.eval_answer_field):
        raise ValueError("--evaluate requires --eval-context-field and --eval-answer-field; inspect benchmark records first")
    if args.evaluate and (args.model_kind != "causal_lm" or args.task not in ("lambada", "hellaswag")):
        raise ValueError("Evaluation currently supports causal LMs on lambada and hellaswag only")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    examples = load_examples(args.task, args.samples, args.sample_mode)
    extracted = [get_input_text(example, args.text_field) for example in examples]
    texts = [text for text, _ in extracted]
    fields = dict(Counter(field for _, field in extracted))
    print(f"Dataset: {args.task}; samples: {len(texts)}; fields: {fields}")

    bundle = load_model(
        args.model_id,
        model_kind=args.model_kind,
        device=args.device,
        dtype=args.dtype,
        revision=args.revision,
    )
    print(f"Model: {bundle.model_id}; device: {bundle.device}; dtype: {bundle.dtype}")
    length_diagnostics = None
    if args.diagnose_lengths:
        length_diagnostics = diagnose_lengths(bundle.tokenizer, texts, args.max_length)
        print(f"Truncated examples: {length_diagnostics['n_truncated']}/{len(texts)}")
    batches = iter_hidden_state_batches(
        bundle, texts, batch_size=args.batch_size, max_length=args.max_length
    )
    result = compute_similarity(batches, method=args.method)
    expected_blocks = getattr(bundle.model.config, "num_hidden_layers", None)
    if expected_blocks is not None and result.n_layers != expected_blocks + 1:
        raise AssertionError(
            f"Expected {expected_blocks+1} hidden states; got {result.n_layers}. "
            "Confirm model-family hidden state semantics."
        )

    evaluation = None
    if args.evaluate:
        evaluation = evaluate(bundle, examples, task=args.task,
                              context_field=args.eval_context_field, answer_field=args.eval_answer_field,
                              choices_field=args.eval_choices_field, max_length=args.max_length)
        print(f"Evaluation: {evaluation['n_evaluated']}/{evaluation['n_requested']}; accuracy={evaluation['accuracy']:.4f}")

    array = result.matrix.numpy()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "similarity.npy", array)
    save_similarity_heatmap(
        array, output / "heatmap.png",
        title=f"{args.model_id}, {args.task}, {args.method}, n={result.n_examples}",
        vmin=args.vmin if args.vmin is not None else (0.0 if args.method == "linear_cka" else -1.0),
        colorbar_label="Linear CKA (mean-pooled examples)" if args.method == "linear_cka" else "Mean per-example cosine similarity",
    )

    report = {
        "stage": "milestone3_layer_similarity",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "model_kind": args.model_kind,
        "requested_revision": args.revision,
        "resolved_revision": getattr(bundle.model.config, "_commit_hash", None),
        "task": args.task,
        "sample_mode": args.sample_mode,
        "seed": args.seed,
        "sampling": sampling_metadata(args.task, args.sample_mode),
        "cosine_compute_dtype": "float64" if args.method != "linear_cka" else None,
        "input_fields": fields,
        "n_examples": result.n_examples,
        "n_hidden_states": result.n_layers,
        "method": result.method,
        "input_sha256": hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "length_diagnostics": length_diagnostics,
        "representation": "valid_tokens_flattened" if args.method == "flatten_cosine" else "masked_mean_pool",
        "aggregation": "dataset_level_centered_gram" if args.method == "linear_cka" else "mean_per_example_cosine",
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "token_length_min": result.token_length_min,
        "token_length_max": result.token_length_max,
        "token_length_mean": result.token_length_mean,
        "device": str(bundle.device),
        "dtype": str(bundle.dtype),
        "labels": ["embeddings"] + [f"block_{i}" for i in range(1, result.n_layers)],
        "outputs": {"matrix_numpy": "similarity.npy", "heatmap": "heatmap.png"},
    }
    if evaluation is not None:
        report["stage"] = "milestone4_similarity_and_evaluation"
        report["evaluation"] = evaluation
        report["outputs"]["evaluation"] = "evaluation.json"
        (output / "evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    # Generic portable matrix file. It is not asserted to match the team's app schema.
    (output / "similarity.json").write_text(
        json.dumps({"metadata": report, "matrix": array.tolist()}, indent=2) + "\n", encoding="utf-8"
    )

    if args.export_atlas:
        from .export import export_run
        print(f"Validated Layer Atlas export: {export_run(output)}")

    max_asymmetry = float(np.max(np.abs(array - array.T)))
    diagonal = np.diag(array)
    print(f"Similarity: {result.n_layers}x{result.n_layers}, {result.n_examples} examples")
    print(f"Diagonal range: {diagonal.min():.6f} .. {diagonal.max():.6f}")
    print(f"Max asymmetry: {max_asymmetry:.2e}")
    print(f"Saved: {output / 'heatmap.png'}; {output / 'similarity.npy'}")
    return report


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
