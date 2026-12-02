"""Python-first interface to the existing research pipeline.
"""
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Sequence
import json

from .notebook_utils import provenance, archive_results

ROOT = Path(__file__).resolve().parents[1]
DecoderTask = Literal["lambada", "hellaswag", "arc_challenge", "gsm8k", "winogrande"]
GlueTask = Literal["cola", "mrpc", "qnli", "rte", "sst2", "stsb", "wnli"]
Task = Literal["lambada", "hellaswag", "arc_challenge", "gsm8k", "winogrande",
               "cola", "mrpc", "qnli", "rte", "sst2", "stsb", "wnli"]
Method = Literal["flatten_cosine", "mean_pool_cosine", "centered_cosine", "linear_cka",
                 "js_divergence", "head_flatten_cosine", "head_mean_pool_cosine",
                 "head_centered_cosine", "head_linear_cka"]
PooledMethod = Literal["mean_pool_cosine", "centered_cosine", "linear_cka"]
Dtype = Literal["auto", "float32", "float16", "bfloat16"]
SampleMode = Literal["first", "fixed"]
PathLike = str | Path

DECODER_TASKS = ("lambada", "hellaswag", "arc_challenge", "gsm8k", "winogrande")
GLUE_TASKS = ("cola", "mrpc", "qnli", "rte", "sst2", "stsb", "wnli")
POOLED_METHODS = ("mean_pool_cosine", "centered_cosine", "linear_cka")
METHODS = ("flatten_cosine", *POOLED_METHODS, "js_divergence", "head_flatten_cosine",
           "head_mean_pool_cosine", "head_centered_cosine", "head_linear_cka")


def _path(path: PathLike) -> Path:
    return (ROOT / Path(path)).resolve()


def _choice(name, value, choices):
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}")


def _positive(**values):
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")


def _methods(methods):
    if isinstance(methods, str) or not methods:
        raise ValueError("methods must be a nonempty sequence, e.g. ('linear_cka',)")
    methods = tuple(methods)
    for method in methods:
        _choice("method", method, POOLED_METHODS)
    if len(set(methods)) != len(methods):
        raise ValueError("methods must not contain duplicates")
    return methods


def _output(name, output_dir):
    if output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        path = ROOT / "results" / "notebook" / f"{name}_{stamp}"
    else:
        path = _path(output_dir)
    # Do not silently overwrite or mix experiments, including failed runs.
    path.mkdir(parents=True, exist_ok=False)
    return path


def _execute(name, output_dir, parameters, execute):
    path = _output(name, output_dir)
    record = dict(operation=name, parameters=parameters, status="started",
                  environment=provenance(ROOT))
    target = path / "request.json"

    def save():
        target.write_text(json.dumps(record, indent=2, default=str) + "\n",
                          encoding="utf-8")

    save()
    try:
        execute(path)
    except BaseException as exc:
        record.update(status="failed", error_type=type(exc).__name__)
        save()
        raise
    record["status"] = "passed"
    save()
    print(f"Results: {path}")
    return path


def _run(name, runner, output_dir, options):
    return _execute(name, output_dir, options,
                    lambda path: runner(Namespace(**options, output_dir=str(path))))


def run_similarity(
    *, model_id: str = "EleutherAI/pythia-410m",
    task: DecoderTask = "lambada", method: Method = "mean_pool_cosine",
    samples: int = 20, sample_mode: SampleMode = "fixed",
    batch_size: int = 1, max_length: int = 512,
    device: str = "auto", dtype: Dtype = "float32",
    revision: str | None = None, seed: int = 0,
    evaluate: bool = True, export_atlas: bool = True,
    model_kind: Literal["causal_lm", "encoder"] = "causal_lm",
    max_queries: int = 8, head_chunk: int = 32, query_chunk: int = 8,
    head_analysis_device: Literal["auto", "cpu"] = "auto",
    max_new_tokens: int = 32, diagnose_lengths: bool = True,
    vmin: float | None = None, output_dir: PathLike | None = None,
) -> Path:
    """Calculate a layer or head matrix and optionally evaluate a decoder.

    Task-specific answer fields are selected automatically. For a GLUE task
    use run_bert(). For JSD, max_queries=0 uses all valid query positions.
    Set export_atlas=False for head matrices exceeding 512 labels.
    """
    from .run_similarity import run

    _choice("task", task, DECODER_TASKS)
    _choice("method", method, METHODS)
    _choice("sample_mode", sample_mode, ("first", "fixed"))
    _choice("dtype", dtype, ("auto", "float32", "float16", "bfloat16"))
    _choice("model_kind", model_kind, ("causal_lm", "encoder"))
    _choice("head_analysis_device", head_analysis_device, ("auto", "cpu"))
    _positive(samples=samples, batch_size=batch_size, max_length=max_length,
              head_chunk=head_chunk, query_chunk=query_chunk, max_new_tokens=max_new_tokens)
    if max_queries < 0:
        raise ValueError("max_queries must be nonnegative")
    if method in ("centered_cosine", "linear_cka", "head_centered_cosine", "head_linear_cka") and samples < 3:
        raise ValueError("Use at least three examples for centered metrics")
    if evaluate and model_kind != "causal_lm":
        raise ValueError("Decoder evaluation requires model_kind='causal_lm'")
    options = dict(model_id=model_id, model_kind=model_kind, revision=revision,
                   task=task, method=method, samples=samples, sample_mode=sample_mode,
                   text_field="prompt", batch_size=batch_size, max_length=max_length,
                   device=device, dtype=dtype, seed=seed, max_queries=max_queries,
                   head_chunk=head_chunk, query_chunk=query_chunk,
                   head_analysis_device=head_analysis_device, vmin=vmin,
                   diagnose_lengths=diagnose_lengths, evaluate=evaluate,
                   eval_context_field="prompt" if evaluate else None,
                   eval_answer_field=("answer" if task in ("lambada", "gsm8k") else "label") if evaluate else None,
                   eval_choices_field="choices", eval_max_new_tokens=max_new_tokens,
                   export_atlas=export_atlas)
    return _run("similarity", run, output_dir, options)


def run_bert(
    *, task: GlueTask = "sst2", model_id: str = "google-bert/bert-base-uncased",
    samples: int = 20, methods: Sequence[PooledMethod] = POOLED_METHODS,
    pooling: Literal["cls", "masked_mean"] = "cls",
    fine_tune: bool = False, train_samples: int = 2000, epochs: int = 3,
    train_batch_size: int = 8, learning_rate: float = 2e-5,
    batch_size: int = 8, max_length: int = 512, device: str = "auto",
    revision: str | None = None, seed: int = 0, export_atlas: bool = True,
    output_dir: PathLike | None = None,
) -> Path:
    """Create GLUE representation maps; optionally fine-tune and compare.

    Training uses the training split, maps use fixed validation rows.
    train_samples=0 uses the full training split. CLS maps omit embeddings.
    """
    from .glue import run

    _choice("task", task, GLUE_TASKS)
    _choice("pooling", pooling, ("cls", "masked_mean"))
    methods = _methods(methods)
    _positive(samples=samples, batch_size=batch_size, max_length=max_length,
              epochs=epochs, train_batch_size=train_batch_size)
    if samples < 3 or train_samples < 0 or learning_rate <= 0:
        raise ValueError("Use samples >= 3, train_samples >= 0 and a positive learning_rate")
    return _run("bert", run, output_dir, dict(
        task=task, model_id=model_id, samples=samples, methods=methods, pooling=pooling,
        fine_tune=fine_tune, train_samples=train_samples, epochs=epochs,
        train_batch_size=train_batch_size, lr=learning_rate, batch_size=batch_size,
        max_length=max_length, device=device, revision=revision, seed=seed, export_atlas=export_atlas))


def run_correctness(
    *, model_id: str = "Qwen/Qwen2.5-1.5B", task: DecoderTask = "arc_challenge",
    samples: int = 100, methods: Sequence[PooledMethod] = POOLED_METHODS,
    min_group: int = 10, correctness: Literal["correct", "normalized_correct"] = "correct",
    batch_size: int = 1, max_length: int = 512, device: str = "auto",
    dtype: Dtype = "float32", revision: str | None = None, seed: int = 0,
    max_new_tokens: int = 32, allow_below_chance: bool = False,
    export_atlas: bool = True, output_dir: PathLike | None = None,
) -> Path:
    """Evaluate once and compare equally sized correct/incorrect groups.

    The output contains conditional.json even when the comparison is skipped
    because of insufficient examples or below-chance performance.
    """
    from .conditional import run

    _choice("task", task, DECODER_TASKS)
    _choice("correctness", correctness, ("correct", "normalized_correct"))
    _choice("dtype", dtype, ("auto", "float32", "float16", "bfloat16"))
    if correctness == "normalized_correct" and task in ("lambada", "gsm8k"):
        raise ValueError("Normalized correctness is only available for multiple choice")
    methods = _methods(methods)
    _positive(samples=samples, min_group=min_group, batch_size=batch_size,
              max_length=max_length, max_new_tokens=max_new_tokens)
    if min_group < 3 or samples < 2 * min_group:
        raise ValueError("Use min_group >= 3 and samples >= 2 * min_group")
    return _run("correctness", run, output_dir, dict(
        model_id=model_id, task=task, samples=samples, methods=methods,
        min_group=min_group, correctness=correctness, batch_size=batch_size,
        max_length=max_length, device=device, dtype=dtype, revision=revision, seed=seed,
        eval_max_new_tokens=max_new_tokens, allow_below_chance=allow_below_chance,
        export_atlas=export_atlas))


def run_interventions(
    *, model_id: str = "EleutherAI/pythia-410m",
    task: Literal["lambada", "hellaswag"] = "lambada",
    samples: int = 20, sample_mode: SampleMode = "fixed", max_length: int = 512,
    device: str = "auto", dtype: Literal["float32", "float16", "bfloat16"] = "float32",
    revision: str | None = None, seed: int = 0, middle_start: int = 6,
    middle_stop: int = 22, skip_count: int = 2,
    variants: Sequence[Literal["skip_early", "skip_middle", "skip_late",
                               "reverse_middle", "shuffle_middle"]] | None = None,
    output_dir: PathLike | None = None,
) -> Path:
    """Evaluate frozen GPT-NeoX blocks under temporary execution changes.

    middle_stop is exclusive. Default boundaries are for Pythia-410M.
    """
    from .run_interventions import run

    _choice("task", task, ("lambada", "hellaswag"))
    _choice("sample_mode", sample_mode, ("first", "fixed"))
    _choice("dtype", dtype, ("float32", "float16", "bfloat16"))
    _positive(samples=samples, max_length=max_length, skip_count=skip_count)
    if variants is not None:
        if isinstance(variants, str) or not variants:
            raise ValueError("variants must be a nonempty sequence or None")
        for variant in variants:
            _choice("variant", variant, ("skip_early", "skip_middle", "skip_late", "reverse_middle", "shuffle_middle"))
    return _run("interventions", run, output_dir, dict(
        model_id=model_id, task=task, samples=samples, sample_mode=sample_mode,
        max_length=max_length, device=device, dtype=dtype, revision=revision, seed=seed,
        middle_start=middle_start, middle_stop=middle_stop, skip_count=skip_count,
        variants=variants))


def run_eda(
    *, model_id: str = "EleutherAI/pythia-410m",
    tasks: Sequence[Task] = DECODER_TASKS, samples: int = 500,
    max_length: int = 512, revision: str | None = None,
    output_dir: PathLike | None = None,
) -> Path:
    """Measure token lengths and label distributions without model weights."""
    from .eda import run_eda as analyze

    if isinstance(tasks, str) or not tasks:
        raise ValueError("tasks must be a nonempty sequence, e.g. ('lambada',)")
    for task in tasks:
        _choice("task", task, (*DECODER_TASKS, *GLUE_TASKS))
    _positive(samples=samples, max_length=max_length)
    options = dict(model_id=model_id, tasks=tuple(tasks), samples=samples,
                   max_length=max_length, revision=revision)
    return _execute("eda", output_dir, options, lambda path: analyze(
        model_id, tasks, path, samples=samples, max_length=max_length, revision=revision))


def compare(
    left: PathLike, right: PathLike, *, correlation_only: bool = False,
    limit: float | None = None, output_dir: PathLike | None = None,
) -> Path:
    """Compare compatible saved maps; differences are left minus right."""
    from .compare import save_comparison

    left, right = _path(left), _path(right)
    if output_dir is not None:
        target = _path(output_dir)
        if any(target == source or source in target.parents for source in (left, right)):
            raise ValueError("Comparison output must be outside both source directories")
    return _execute("comparison", output_dir, dict(left=left, right=right,
                    correlation_only=correlation_only, limit=limit),
                    lambda path: save_comparison(left, right, path,
                        correlation_only=correlation_only, limit=limit))


def probe_model(
    model_id: str, *, model_kind: Literal["causal_lm", "encoder"] = "causal_lm",
    device: str = "auto", dtype: Dtype = "float32", max_length: int = 128,
) -> dict:
    """Return measured model fit information for one forward pass."""
    from .model_probe import probe

    _positive(max_length=max_length)
    return probe(model_id, model_kind=model_kind, device=device, dtype=dtype, max_length=max_length)


def load_matrix(result: PathLike):
    """Load a saved similarity matrix as a NumPy array (no inference)."""
    import numpy as np
    return np.load(_path(result) / "similarity.npy", allow_pickle=False)


def read_report(result: PathLike, filename: str = "manifest.json") -> dict:
    """Read a JSON report from a result directory."""
    if Path(filename).name != filename:
        raise ValueError("filename must be a file name, not a path")
    return json.loads((_path(result) / filename).read_text(encoding="utf-8"))


def summarize(result: PathLike, *, thresholds: Sequence[float] = (.7, .8, .9)) -> dict:
    """Summarize an existing map and, for layers, its middle cluster."""
    from .research import summarize_run
    return summarize_run(_path(result), thresholds)


def review_results(result: PathLike, *, kind: Literal["bert", "conditional"] | None = None) -> dict:
    """Validate and summarize a saved fine-tuning or correctness experiment."""
    from .research import review_pair
    path = _path(result)
    if kind is None:
        if (path / "conditional.json").is_file():
            kind = "conditional"
        elif (path / "training.json").is_file():
            kind = "bert"
        else:
            raise ValueError("Expected a completed BERT or correctness experiment directory")
    _choice("kind", kind, ("bert", "conditional"))
    return review_pair(path, kind)


def show_results(result: PathLike, image_width: int | None = 600) -> None:
    """Display saved evaluation summaries and figures in a Jupyter notebook."""
    from IPython.display import display, Image
    path = _path(result)
    if not path.is_dir():
        raise FileNotFoundError(path)
    for filename in ("evaluation.json", "comparison.json", "conditional.json", "interventions.json"):
        report = path / filename
        if not report.is_file():
            continue
        data = read_report(path, filename)
        if filename == "conditional.json":
            data = {k: data[k] for k in ("status", "reason", "counts", "group_size") if k in data}
        elif filename == "interventions.json":
            data = [{k: row[k] for k in ("name", "accuracy_delta_pp")} for row in data["routes"]]
        elif filename == "comparison.json":
            data = {k: v for k, v in data.items() if k != "labels"}
        print(filename)
        display(data)
    for filename in ("heatmap.png", "difference.png", "token_lengths.png"):
        for image in sorted(path.rglob(filename)):
            if "checkpoint" in image.relative_to(path).parts:
                continue
            print(image.relative_to(path))
            display(Image(
                filename=str(image),
                width=image_width,
            ))


def archive(result: PathLike, target: PathLike | None = None) -> Path:
    """Package one result directory, excluding model checkpoint weights."""
    path = _path(result)
    return archive_results(path, _path(target) if target is not None else path.with_suffix(".zip"))
