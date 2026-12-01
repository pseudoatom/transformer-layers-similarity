"""Matplotlib output for layer-similarity matrices."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Reliable for terminals and headless machines.
import matplotlib.pyplot as plt
import numpy as np


def save_similarity_heatmap(
    matrix: np.ndarray,
    output_path: str | Path,
    *,
    title: str,
    vmin: float | None = None,
    vmax: float = 1.0,
    colorbar_label: str = "Mean per-example cosine similarity",
    heads_per_layer: int | None = None,
    cmap: str = "viridis",
    includes_embedding: bool = True,
) -> None:
    """Save a layer similarity heatmap; includes embedding output as layer 0."""
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("Expected a square similarity matrix")
    if not np.isfinite(array).all():
        raise ValueError("Matrix contains NaN or Inf")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = array.shape[0]
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    # Set vmin explicitly when comparing matrices across experiments.
    image = ax.imshow(array, origin="upper", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("Hidden-state index (0 = embeddings)" if includes_embedding else "Transformer block (1-based)")
    ax.set_ylabel("Hidden-state index (0 = embeddings)" if includes_embedding else "Transformer block (1-based)")
    step = 1 if count <= 15 else 2 if count <= 30 else max(1, count // 15)
    ticks = list(range(0, count, step))
    if ticks[-1] != count - 1:
        ticks.append(count - 1)
    if heads_per_layer is not None:
        layers = count // heads_per_layer
        step = max(1, (layers + 11) // 12)
        layer_ticks = list(range(0, layers, step))
        ticks = [i * heads_per_layer + (heads_per_layer - 1) / 2 for i in layer_ticks]
        ax.set_xticks(ticks, [f"L{i}" for i in layer_ticks], rotation=45)
        ax.set_yticks(ticks, [f"L{i}" for i in layer_ticks])
        ax.set_xlabel("Attention heads (grouped by layer)")
        ax.set_ylabel("Attention heads (grouped by layer)")
        for i in range(1, layers):
            ax.axvline(i * heads_per_layer - .5, color="white", alpha=.18, linewidth=.4)
            ax.axhline(i * heads_per_layer - .5, color="white", alpha=.18, linewidth=.4)
    else:
        ax.set_xticks(ticks, ticks if includes_embedding else [i+1 for i in ticks])
        ax.set_yticks(ticks, ticks if includes_embedding else [i+1 for i in ticks])
    fig.colorbar(image, ax=ax, label=colorbar_label)
    fig.savefig(output, dpi=180)
    plt.close(fig)
