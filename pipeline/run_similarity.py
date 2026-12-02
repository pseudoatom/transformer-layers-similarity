"""CLI: benchmark -> frozen model -> cosine matrix -> heatmap.

Example:
python -m pipeline.run_similarity --task lambada --samples 100 --method flatten_cosine
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .attention import compute_head_divergence, iter_attention_examples
from .data import get_input_text, load_examples
from .head_outputs import HEAD_OUTPUT_METHODS, iter_head_output_batches, resolve_head_layout
from .extraction import iter_hidden_state_batches
from .evaluation import evaluate, SUPPORTED_EVAL_TASKS
from .export import sampling_metadata
from .models import load_model, checkpoint_revision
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
    parser.add_argument("--dtype", choices=["auto", "float16", "float32", "bfloat16"], default="auto", help="Auto uses float32 for head analyses, otherwise model-loader defaults")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=(*SUPPORTED_METHODS, "js_divergence", *HEAD_OUTPUT_METHODS), default="flatten_cosine")
    parser.add_argument("--max-queries", type=int, default=8, help="Head JSD: evenly spaced query rows per example; 0 uses all")
    parser.add_argument("--head-chunk", type=int, default=16, help="Head JSD: block size for pairwise computation")
    parser.add_argument("--query-chunk", type=int, default=8, help="Head JSD: query block size for pairwise computation")
    parser.add_argument("--head-analysis-device", choices=["auto", "cpu"], default="auto", help="Head JSD: CUDA if available on model device, else CPU")
    parser.add_argument("--output-dir", default="results/milestone2")
    parser.add_argument("--vmin", type=float, default=None, help="Optional color scale minimum for comparable plots")
    parser.add_argument("--diagnose-lengths", action="store_true", help="Measure untruncated token lengths")
    parser.add_argument("--evaluate", action="store_true", help="Also score benchmark targets using the same model and sample selection")
    parser.add_argument("--eval-context-field", default=None, help="Field containing only the context, without the target or answer choices")
    parser.add_argument("--eval-answer-field", default=None, help="Target text (LAMBADA/GSM8K) or zero-based choice index (multiple choice)")
    parser.add_argument("--eval-choices-field", default="choices")
    parser.add_argument("--eval-max-new-tokens", type=int, default=32, help="GSM8K direct-answer generation budget")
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


def resolve_inference_dtype(method: str, requested: str) -> str:
    """Use FP32 for eager attention by default; respect explicit overrides."""
    return "float32" if method in ("js_divergence", *HEAD_OUTPUT_METHODS) and requested == "auto" else requested


def run(args: argparse.Namespace) -> dict:
    if args.samples < 1:
        raise ValueError("samples must be positive")
    if args.evaluate and (not args.eval_context_field or not args.eval_answer_field):
        raise ValueError("--evaluate requires --eval-context-field and --eval-answer-field; inspect benchmark records first")
    if args.evaluate and (args.model_kind != "causal_lm" or args.task not in SUPPORTED_EVAL_TASKS):
        raise ValueError("Evaluation requires a causal LM and supported decoder task")
    jsd_run = args.method == "js_divergence"
    output_head_run = args.method in HEAD_OUTPUT_METHODS
    head_run = jsd_run or output_head_run
    if jsd_run and (args.max_queries < 0 or args.head_chunk < 1 or args.query_chunk < 1):
        raise ValueError("Invalid query count or chunk size")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    examples = load_examples(args.task, args.samples, args.sample_mode)
    extracted = [get_input_text(example, args.text_field) for example in examples]
    texts = [text for text, _ in extracted]
    fields = dict(Counter(field for _, field in extracted))
    print(f"Dataset: {args.task}; samples: {len(texts)}; fields: {fields}")

    inference_dtype = resolve_inference_dtype(args.method, args.dtype)
    if inference_dtype != args.dtype:
        print("Head analysis: automatic inference dtype=float32 for numerical stability")
    bundle = load_model(
        args.model_id,
        model_kind=args.model_kind,
        device=args.device,
        dtype=inference_dtype,
        revision=args.revision,
        **({"attn_implementation": "eager"} if head_run else {}),
    )
    print(f"Model: {bundle.model_id}; device: {bundle.device}; dtype: {bundle.dtype}")
    length_diagnostics = None
    if args.diagnose_lengths:
        length_diagnostics = diagnose_lengths(bundle.tokenizer, texts, args.max_length)
        print(f"Truncated examples: {length_diagnostics['n_truncated']}/{len(texts)}")
    if head_run and getattr(bundle.model.config, "model_type", "") in ("qwen3_5", "qwen3_5_text"):
        raise ValueError("Hybrid Qwen3.5 layers require a separate attention adapter; use layer similarity methods")
    if jsd_run:
        analysis_device = "cpu" if args.head_analysis_device == "cpu" else None
        result = compute_head_divergence(
            iter_attention_examples(bundle, texts, batch_size=args.batch_size,
                                    max_length=args.max_length, max_queries=args.max_queries,
                                    analysis_device=analysis_device),
            head_chunk=args.head_chunk, query_chunk=args.query_chunk)
        labels = [f"L{layer} H{head}" for layer in range(result.n_layers)
                  for head in range(result.heads_per_layer)]
        layout_layers = result.n_layers
        layout_heads = result.heads_per_layer
    elif output_head_run:
        layout = resolve_head_layout(bundle.model)
        layout_layers = layout.n_layers
        layout_heads = layout.heads_per_layer
        if args.export_atlas and layout.n_heads > 512:
            raise ValueError("Layer Atlas accepts at most 512 heads; omit --export-atlas for larger matrices")
        result = compute_similarity(iter_head_output_batches(
            bundle, texts, batch_size=args.batch_size, max_length=args.max_length, layout=layout),
            method=args.method.removeprefix("head_"))
        if result.n_layers != layout.n_heads:
            raise AssertionError("Unexpected number of head representations")
        labels = [f"L{layer} H{head}" for layer in range(layout_layers) for head in range(layout_heads)]
    else:
        batches = iter_hidden_state_batches(
            bundle, texts, batch_size=args.batch_size, max_length=args.max_length
        )
        result = compute_similarity(batches, method=args.method)
        expected_blocks = getattr(getattr(bundle.model.config, "text_config", bundle.model.config), "num_hidden_layers", None)
        if expected_blocks is not None and result.n_layers != expected_blocks + 1:
            raise AssertionError(
                f"Expected {expected_blocks+1} hidden states; got {result.n_layers}. "
                "Confirm model-family hidden state semantics."
            )
        labels = ["embeddings"] + [f"block_{i}" for i in range(1, result.n_layers)]

    if result.n_examples != len(examples):
        raise ValueError("Representation count differs from selected examples")
    evaluation = None
    evaluation_examples = None
    if args.evaluate:
        evaluation = evaluate(bundle, examples, task=args.task,
                              context_field=args.eval_context_field, answer_field=args.eval_answer_field,
                              choices_field=args.eval_choices_field, max_length=args.max_length,
                              max_new_tokens=args.eval_max_new_tokens, include_examples=True)
        evaluation_examples = evaluation.pop("per_example")
        print(f"Evaluation: {evaluation['n_evaluated']}/{evaluation['n_requested']}; accuracy={evaluation['accuracy']:.4f}")

    array = result.matrix.numpy()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "similarity.npy", array)
    save_similarity_heatmap(
        array, output / "heatmap.png",
        title=f"{args.model_id}, {args.task}, {args.method}, n={result.n_examples}",
        vmin=args.vmin if args.vmin is not None else (0.0 if args.method in ("linear_cka", "js_divergence", "head_linear_cka") else -1.0),
        colorbar_label=("Mean Jensen–Shannon divergence (bits)" if jsd_run else "Linear CKA (mean-pooled examples)" if args.method in ("linear_cka", "head_linear_cka") else "Dataset-mean-centered cosine" if args.method.removeprefix("head_") == "centered_cosine" else "Mean per-example cosine similarity"),
        **({"heads_per_layer": layout_heads} if head_run else {}),
    )

    report = {
        "stage": "milestone3_layer_similarity",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "model_kind": args.model_kind,
        "requested_revision": args.revision,
        "resolved_revision": checkpoint_revision(bundle, args.revision),
        "task": args.task,
        "sample_mode": args.sample_mode,
        "seed": args.seed,
        "sampling": sampling_metadata(args.task, args.sample_mode),
        "cosine_compute_dtype": "float64" if args.method.removeprefix("head_") in ("flatten_cosine", "mean_pool_cosine", "centered_cosine") else None,
        "input_fields": fields,
        "n_examples": result.n_examples,
        "sample_indices": [example.get("idx") if isinstance(example, Mapping) else None for example in examples],
        "pooling": "flattened_tokens" if args.method == "flatten_cosine" else "masked_mean",
        "n_hidden_states": result.n_layers,
        "method": args.method,
        "input_sha256": hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest(),
        "length_diagnostics": length_diagnostics,
        "representation": "valid_tokens_flattened" if args.method == "flatten_cosine" else "masked_mean_pool",
        "aggregation": "dataset_level_centered_gram" if args.method == "linear_cka" else "mean_per_example_cosine_after_dataset_centering" if args.method == "centered_cosine" else "mean_per_example_cosine",
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "token_length_min": result.token_length_min,
        "token_length_max": result.token_length_max,
        "token_length_mean": result.token_length_mean,
        "device": str(bundle.device),
        "requested_dtype": args.dtype,
        "dtype": str(bundle.dtype),
        "labels": labels,
        "outputs": {"matrix_numpy": "similarity.npy", "heatmap": "heatmap.png"},
    }
    if jsd_run:
        report.pop("n_hidden_states")
        report.update(stage="milestone5a_head_attention_divergence", kind="head",
                      n_attention_layers=result.n_layers, heads_per_layer=result.heads_per_layer,
                      n_heads=result.n_heads, representation="attention_probability_rows",
                      aggregation="mean_query_jsd_then_mean_examples",
                      pooling="attention_query_rows", max_queries=args.max_queries, n_queries=result.n_queries,
                      query_selection="all_valid_queries" if args.max_queries == 0 else "equal_width_bin_midpoints",
                      attention_backend="eager", js_log_base=2,
                      head_chunk=args.head_chunk, query_chunk=args.query_chunk,
                      head_analysis_device=(str(bundle.device) if args.head_analysis_device == "auto" and str(bundle.device).startswith("cuda") else "cpu"),
                      js_compute_dtype="float32", js_accumulator_dtype="float64")
    if output_head_run:
        report.pop("n_hidden_states")
        report.update(stage="milestone5b_head_output_similarity", kind="head",
                      n_attention_layers=layout_layers, heads_per_layer=layout_heads,
                      n_heads=layout.n_heads, head_dim=layout.head_dim,
                      head_output_adapter=layout.adapter, attention_backend="eager",
                      representation="pre_output_projection_head_vectors",
                      pooling="flattened_tokens" if args.method == "head_flatten_cosine" else "masked_mean",
                      aggregation="dataset_level_centered_gram" if args.method == "head_linear_cka" else "mean_per_example_cosine_after_dataset_centering" if args.method == "head_centered_cosine" else "mean_per_example_cosine")
    if evaluation is not None:
        report["stage"] = ("milestone5b_head_output_and_evaluation" if output_head_run else
                           "milestone5a_head_attention_and_evaluation" if jsd_run else "milestone4_similarity_and_evaluation")
        report["evaluation"] = evaluation
        report["outputs"]["evaluation_examples"] = "evaluation_examples.json"
        (output / "evaluation_examples.json").write_text(json.dumps(evaluation_examples, indent=2, allow_nan=False) + "\n", encoding="utf-8")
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
    print(f"{'Head divergence' if jsd_run else 'Head output similarity' if output_head_run else 'Similarity'}: {array.shape[0]}x{array.shape[1]}, {result.n_examples} examples")
    if jsd_run:
        print(f"Attention layout: {layout_layers} layers × {layout_heads} heads; {result.n_queries} query rows across examples")
    elif output_head_run:
        print(f"Attention layout: {layout_layers} layers × {layout_heads} heads; head dimension: {layout.head_dim}")
    print(f"Diagonal range: {diagonal.min():.6f} .. {diagonal.max():.6f}")
    print(f"Max asymmetry: {max_asymmetry:.2e}")
    print(f"Saved: {output / 'heatmap.png'}; {output / 'similarity.npy'}")
    return report


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
