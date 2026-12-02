"""Offline comparison of two saved, label-aligned similarity matrices."""
import argparse
import json
from pathlib import Path

import numpy as np

from .export import METHODS
from .visualization import save_similarity_heatmap


def load_run(path):
    path = Path(path)
    report = json.loads((path / 'manifest.json').read_text(encoding='utf-8'))
    matrix = np.load(path / 'similarity.npy', allow_pickle=False)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 3:
        raise ValueError('Expected a square matrix with at least three rows')
    labels = report['labels']
    if len(labels) != matrix.shape[0] or len(set(labels)) != len(labels):
        raise ValueError('Matrix and unique labels do not match')
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, atol=1e-4, rtol=0):
        raise ValueError('Non-finite or asymmetric matrix')
    return report, matrix.astype(np.float64)


def compare_runs(left, right, *, correlation_only=False):
    """Compare off-diagonal entries; signed difference is left minus right.

    Same model/revision, precision, labels and input settings are required.
    Cross-metric correlation is permitted only with matching pooling and inputs.
    """
    a, x = load_run(left)
    b, y = load_run(right)
    for key in ('model_id', 'model_kind', 'labels', 'dtype', 'max_length',
                'sample_mode', 'n_examples', 'heads_per_layer', 'head_output_adapter',
                'attention_backend', 'max_queries'):
        if a.get(key) != b.get(key):
            raise ValueError(f'Incompatible manifests: {key}')
    if (a.get('pooling') == 'cls') != (b.get('pooling') == 'cls'):
        raise ValueError('Incompatible pooling: CLS versus non-CLS')
    revision_a, revision_b = a.get('resolved_revision'), b.get('resolved_revision')
    if revision_a != revision_b or a.get('requested_revision') != b.get('requested_revision'):
        raise ValueError('Incompatible model revisions')
    warnings = []
    if not revision_a:
        warnings.append('Resolved checkpoint revision absent; identical weights not verified.')
    if a.get('task') == b.get('task'):
        ids_a, ids_b = a.get('sample_indices'), b.get('sample_indices')
        if ids_a is not None and ids_b is not None and None not in ids_a and None not in ids_b and ids_a != ids_b:
            raise ValueError('Same-task comparison requires identical sample identities')
        if not a.get('input_sha256') or a.get('input_sha256') != b.get('input_sha256'):
            raise ValueError('Same-task comparison requires identical input hashes')
    else:
        warnings.append('Different task inputs may differ in length, formatting and vocabulary; not a controlled task-type effect.')
    ma, mb = a['method'], b['method']
    if ma not in METHODS or mb not in METHODS:
        raise ValueError('Unknown metric')
    if ma != mb:
        if not correlation_only:
            raise ValueError('Difference maps require identical methods; use --correlation-only for a metric comparison')
        if a['task'] != b['task'] or METHODS[ma][1] != METHODS[mb][1]:
            raise ValueError('Cross-metric correlation requires the same task and pooling')
        if (ma.startswith('head_') or ma == 'js_divergence') != (mb.startswith('head_') or mb == 'js_divergence'):
            raise ValueError('Representation levels differ')
    idx = np.triu_indices_from(x, k=1)
    vx, vy = x[idx], y[idx]
    correlation = None if vx.std() == 0 or vy.std() == 0 else float(np.corrcoef(vx, vy)[0,1])
    # Correlation is descriptive: pairwise entries share layers/heads.
    result = {'left': str(left), 'right': str(right), 'model_id': a['model_id'],
              'left_task': a['task'], 'right_task': b['task'], 'left_method': ma,
              'right_method': mb, 'n_examples_per_run': a['n_examples'],
              'n_distinct_pairs': len(vx), 'pearson_correlation': correlation,
              'labels': a['labels'], 'warnings': warnings, 'includes_embedding': a.get('pooling') != 'cls'}
    if correlation_only:
        return result, None, a.get('heads_per_layer')
    delta = x - y
    d = delta[idx]
    result.update(mean_signed_difference=float(d.mean()), mean_absolute_difference=float(np.abs(d).mean()),
                  max_absolute_difference=float(np.abs(d).max()), difference_definition='left minus right')
    return result, delta, a.get('heads_per_layer')


def save_comparison(left, right, output, *, correlation_only=False, limit=None):
    report, delta, heads = compare_runs(left, right, correlation_only=correlation_only)
    output = Path(output).resolve()
    # Protect source runs (including nested outputs and symlink aliases).
    sources = (Path(left).resolve(), Path(right).resolve())
    if any(output == source or source in output.parents for source in sources):
        raise ValueError('Comparison output must be outside both source run directories')
    if (output / 'manifest.json').exists() or (output / 'similarity.npy').exists():
        raise ValueError('Comparison output overlaps an existing similarity run')
    output.mkdir(parents=True, exist_ok=True)
    if delta is not None:
        scale = max(float(np.max(np.abs(delta))), 1e-12) if limit is None else float(limit)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('Color limit must be finite and positive')
        if scale < np.max(np.abs(delta)):
            report['warnings'].append('Some cells exceed the requested color limits and are saturated in the plot.')
        report['plot_limit'] = scale
        np.save(output / 'difference.npy', delta)
        save_similarity_heatmap(delta, output / 'difference.png',
            title=f"{report['left_task']}: {report['right_task']}, {report['left_method']}",
            vmin=-scale, vmax=scale, colorbar_label='Left minus right',
            heads_per_layer=heads, cmap='RdBu_r', includes_embedding=report['includes_embedding'])
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--correlation-only', action='store_true')
    parser.add_argument('--limit', type=float, default=None, help='Symmetric difference plot limit')
    args = parser.parse_args()
    result = save_comparison(args.left, args.right, args.output_dir,
                             correlation_only=args.correlation_only, limit=args.limit)
    print(json.dumps({k:v for k,v in result.items() if k != 'labels'}, indent=2))


if __name__ == '__main__':
    main()
