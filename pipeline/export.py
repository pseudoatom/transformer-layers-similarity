"""Convert saved similarity experiments to Layer Atlas schema v1, without inference."""
import argparse
import json
from pathlib import Path

import numpy as np

METHODS = {
    'flatten_cosine': ('cosine', 'flattened_tokens'),
    'mean_pool_cosine': ('cosine', 'masked_mean'),
    'linear_cka': ('linear_cka', 'masked_mean'),
}
# Legacy FP32 cosine dot products have shown overshoots of about 2e-5.
REPAIR_TOL = 1e-4
SAMPLES_FILE = Path(__file__).resolve().parents[1] / 'benchmarks' / 'samples.json'


def sampling_metadata(task, mode):
    """Use the benchmark manifest, not the CLI RNG seed, for sample selection metadata."""
    spec = json.loads(SAMPLES_FILE.read_text(encoding='utf-8'))
    entry = spec['tasks'].get(task, {})
    return {'split': entry.get('split', ''),
            'sampling_seed': spec['seed'] if mode == 'fixed' and entry else None}


def prepare_matrix(matrix, metric):
    """Reject substantive errors; symmetrize/clip only tiny numerical deviations."""
    if metric not in ('cosine', 'linear_cka'):
        raise ValueError(f'Unsupported metric: {metric}')
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or not 2 <= x.shape[0] <= 512:
        raise ValueError('Expected square matrix with 2–512 rows')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite similarity matrix')
    lower = -1 if metric == 'cosine' else 0
    if x.min() < lower - REPAIR_TOL or x.max() > 1 + REPAIR_TOL:
        raise ValueError('Similarity outside metric range beyond repair tolerance')
    if np.max(np.abs(x - x.T)) > REPAIR_TOL:
        raise ValueError('Matrix asymmetry exceeds repair tolerance')
    if np.max(np.abs(np.diag(x) - 1)) > REPAIR_TOL:
        raise ValueError('Self-similarity differs from 1 beyond repair tolerance')
    cleaned = np.clip((x + x.T) / 2, lower, 1)
    return cleaned, float(np.max(np.abs(cleaned - x)))


def build_atlas_run(report, matrix):
    """Construct an Atlas payload and validate against the team's actual app."""
    from app.server import validate_run

    method = report['method']
    if method not in METHODS:
        raise ValueError(f'Unsupported similarity method: {method}')
    metric, pooling = METHODS[method]
    cleaned, correction = prepare_matrix(matrix, metric)
    task = report['task']
    count = report['n_examples']
    if report['n_hidden_states'] != cleaned.shape[0]:
        raise ValueError('Matrix size differs from manifest hidden-state count')
    sampling = report.get('sampling')
    legacy = sampling is None
    if legacy:
        sampling = sampling_metadata(task, report.get('sample_mode'))
    evaluation = report.get('evaluation')
    accuracy = None
    chance = None
    if evaluation is not None:
        if evaluation['task'] != task or evaluation['n_requested'] != count:
            raise ValueError('Evaluation task/sample count differs from similarity manifest')
        if not 0 < evaluation['n_evaluated'] <= count:
            raise ValueError('Invalid evaluation coverage')
        accuracy = evaluation['accuracy']
        if task == 'hellaswag':
            chance = 0.25  # evaluator requires exactly four candidates
    notes = {
        'sample_mode': report.get('sample_mode'),
        'sampling_metadata_source': 'current benchmarks/samples.json (legacy run; not independently verified)' if legacy else 'recorded at inference',
        'run_rng_seed': report.get('seed'),
        'representation': report.get('representation'),
        'aggregation': report.get('aggregation'),
        'length_diagnostics': report.get('length_diagnostics'),
        'evaluation': evaluation,
        'export_max_abs_correction': correction,
        'export_repair_tolerance': REPAIR_TOL,
        'hidden_state_note': 'Labels follow returned hidden-state indices; final state may include model final normalization.',
    }
    provenance = {k: report.get(k) for k in ('created_utc', 'requested_revision', 'resolved_revision', 'input_sha256', 'device', 'dtype', 'input_fields', 'cosine_compute_dtype')}
    # Atlas stores one primary accuracy field; retain all evaluation details in notes.
    payload = {
        'schema_version': 1,
        'name': f"{report['model_id']} {task} {method} n={count} ({report.get('sample_mode', 'unknown')})",
        'model': report['model_id'], 'task': task, 'kind': 'layer',
        'metric': metric, 'pooling': pooling, 'sample_count': count,
        'split': sampling.get('split', ''), 'seed': sampling.get('sampling_seed'),
        'max_tokens': report.get('max_length'), 'accuracy': accuracy,
        'chance_accuracy': chance, 'labels': report['labels'],
        'matrix': cleaned.tolist(),
        'notes': json.dumps(notes, indent=2, allow_nan=False),
        'provenance': json.dumps(provenance, indent=2, allow_nan=False),
    }
    return validate_run(payload)


def export_run(run_dir):
    """Read an existing run, write layer_atlas.json, leave raw files unchanged."""
    directory = Path(run_dir)
    report = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    matrix = np.load(directory / 'similarity.npy', allow_pickle=False)
    payload = build_atlas_run(report, matrix)
    output = directory / 'layer_atlas.json'
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dirs', nargs='+', type=Path)
    for directory in parser.parse_args().run_dirs:
        print(f'Validated Layer Atlas export: {export_run(directory)}')


if __name__ == '__main__':
    main()
