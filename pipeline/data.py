"""Small adapter around the benchmark helpers.
"""

from collections.abc import Mapping
from itertools import islice
from typing import Any


INPUT_FIELDS = ("prompt", "input", "context", "text", "question")


def load_examples(task: str, count: int, sample_mode: str = "first") -> list[Any]:
    """Load examples using the benchmark loaders.

    ``first``: first ``count`` records returned by ``load_all(task)``.
    ``fixed``: first ``count`` records returned by ``load_sample(task)``

    The adapter intentionally fails loudly if the helper signature changes.
    """
    if count < 1:
        raise ValueError("count must be positive")
    if sample_mode not in ("first", "fixed"):
        raise ValueError("sample_mode must be 'first' or 'fixed'")

    try:
        from benchmarks import loaders as benchmark_loaders
    except ImportError as exc:
        raise RuntimeError(
            "Cannot import benchmarks.loaders. Run this from the repository root "
            "and check that benchmarks/ is present."
        ) from exc

    loader_name = "load_all" if sample_mode == "first" else "load_sample"
    loader = getattr(benchmark_loaders, loader_name, None)
    if not callable(loader):
        raise RuntimeError(f"benchmarks.loaders has no callable {loader_name}()")

    records = loader(task)
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError(
            f"{loader_name}('{task}') returned {type(records).__name__}, "
            "not an iterable of example records. Inspect the benchmark helper API."
        )

    try:
        examples = list(islice(iter(records), count))
    except TypeError as exc:
        raise TypeError(f"{loader_name}('{task}') is not iterable") from exc
    if len(examples) < count:
        raise ValueError(
            f"Requested {count} {task} examples, but {loader_name} returned "
            f"only {len(examples)}."
        )
    return examples


def get_input_text(example: Any, field: str = "auto") -> tuple[str, str]:
    """Return (text, field_used); never silently concatenate labels/answers.

    The loader's ``prompt`` field takes priority. For strict experiments,
    pass ``--text-field prompt`` so a change in the benchmark schema fails.
    """
    if isinstance(example, str):
        if not example.strip():
            raise ValueError("Empty string example")
        if field not in ("auto", "text"):
            raise ValueError("String example cannot supply field: " + field)
        return example, "<string>"

    if not isinstance(example, Mapping):
        raise TypeError(f"Expected a string or mapping, got {type(example).__name__}")

    candidates = INPUT_FIELDS if field == "auto" else (field,)
    for key in candidates:
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value, key
    raise ValueError(
        f"No non-empty string input found. Available keys: {list(example.keys())}. "
        f"Tried: {list(candidates)}. Use --text-field to specify the input key."
    )
