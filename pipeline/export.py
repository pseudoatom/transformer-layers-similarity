"""Convert saved similarity experiments to Layer Atlas schema v1, without inference."""
import argparse
import json
from pathlib import Path

import numpy as np

METHODS = {
    'flatten_cosine': ('cosine', 'flattened_tokens'),
    'mean_pool_cosine': ('cosine', 'masked_mean'),
    'linear_cka': ('linear_cka', 'masked_mean'),
    'centered_cosine': ('centered_cosine', 'masked_mean'),
    'head_centered_cosine': ('centered_cosine', 'masked_mean'),
    'js_divergence': ('js_divergence', 'attention_query_rows'),
    'head_flatten_cosine': ('cosine', 'flattened_tokens'),
    'head_mean_pool_cosine': ('cosine', 'masked_mean'),
    'head_linear_cka': ('linear_cka', 'masked_mean'),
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
    if metric not in ('cosine', 'centered_cosine', 'linear_cka', 'js_divergence'):
        raise ValueError(f'Unsupported metric: {metric}')
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != x.shape[1] or not 2 <= x.shape[0] <= 512:
        raise ValueError('Expected square matrix with 2–512 rows')
    if not np.isfinite(x).all():
        raise ValueError('Non-finite similarity matrix')
    lower = -1 if metric in ('cosine', 'centered_cosine') else 0
    if x.min() < lower - REPAIR_TOL or x.max() > 1 + REPAIR_TOL:
        raise ValueError('Similarity outside metric range beyond repair tolerance')
    if np.max(np.abs(x - x.T)) > REPAIR_TOL:
        raise ValueError('Matrix asymmetry exceeds repair tolerance')
    expected_diag = 0 if metric == 'js_divergence' else 1
    if np.max(np.abs(np.diag(x) - expected_diag)) > REPAIR_TOL:
        raise ValueError(f'Diagonal differs from {expected_diag} beyond repair tolerance')
    cleaned = np.clip((x + x.T) / 2, lower, 1)
    if metric == 'js_divergence':
        np.fill_diagonal(cleaned, 0)
    return cleaned, float(np.max(np.abs(cleaned - x)))


def build_atlas_run(report, matrix):
    """Construct an Atlas payload and validate against the team's actual app."""
    from app.server import validate_run

    method = report['method']
    if method not in METHODS:
        raise ValueError(f'Unsupported similarity method: {method}')
    metric, pooling = METHODS[method]
    if report.get("pooling") == "cls" and not method.startswith("head_"):
        pooling = "cls"
    cleaned, correction = prepare_matrix(matrix, metric)
    task = report['task']
    count = report['n_examples']
    head_run = method == 'js_divergence' or method.startswith('head_')
    size_key = 'n_heads' if head_run else 'n_hidden_states'
    if report[size_key] != cleaned.shape[0] or len(report['labels']) != cleaned.shape[0]:
        raise ValueError('Matrix size differs from manifest or label count')
    if head_run and report['n_attention_layers'] * report['heads_per_layer'] != cleaned.shape[0]:
        raise ValueError('Head layout differs from matrix size')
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
        chance = evaluation.get('chance_accuracy')
        if chance is None and task == 'hellaswag':
            chance = 0.25  # legacy evaluation requires exactly four candidates
        if chance is None and task == 'winogrande':
            chance = 0.5
    notes = {
        'sample_mode': report.get('sample_mode'),
        'sampling_metadata_source': 'current benchmarks/samples.json (legacy run; not independently verified)' if legacy else 'recorded at inference',
        'run_rng_seed': report.get('seed'),
        'representation': report.get('representation'),
        'aggregation': report.get('aggregation'),
        'length_diagnostics': report.get('length_diagnostics'),
        'evaluation': evaluation,
        'analysis_details': {k: report[k] for k in ('condition', 'parent_evaluation', 'checkpoint_stage', 'training', 'source_model_id', 'source_revision', 'sample_indices', 'checkpoint_path', 'validation_metrics', 'correctness_field', 'parent_input_sha256') if k in report},
        'export_max_abs_correction': correction,
        'export_repair_tolerance': REPAIR_TOL,
        'hidden_state_note': 'CLS maps exclude the embedding state; block labels are one-based.' if pooling == 'cls' else 'Labels follow returned hidden-state indices; final state may include model final normalization.',
    }
    if head_run:
        notes.pop('hidden_state_note')
        notes['attention'] = {k: report.get(k) for k in ('n_attention_layers', 'heads_per_layer', 'n_heads', 'max_queries', 'n_queries', 'query_selection', 'attention_backend', 'js_log_base', 'head_analysis_device', 'js_compute_dtype', 'js_accumulator_dtype')}
    if method.startswith('head_'):
        notes['attention'].update({k: report.get(k) for k in ('head_dim', 'head_output_adapter', 'pooling')})
    provenance = {k: report.get(k) for k in ('created_utc', 'requested_revision', 'resolved_revision', 'input_sha256', 'device', 'dtype', 'input_fields', 'cosine_compute_dtype')}
    # Atlas stores one primary accuracy field; retain all evaluation details in notes.
    payload = {
        'schema_version': 1,
        'name': f"{report['model_id']} {task} {method} n={count} ({report.get('sample_mode', 'unknown')})" + (f" q={report.get('max_queries')}" if method == 'js_divergence' else '') + (f" {report['condition']}" if report.get('condition') else ''),
        'model': report['model_id'], 'task': task, 'kind': 'head' if head_run else 'layer',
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
