"""Shared result writer for encoder and correctness-conditioned analyses."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .export import export_run, sampling_metadata
from .models import checkpoint_revision
from .visualization import save_similarity_heatmap


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False)+'\n', encoding='utf-8')


def input_hash(values):
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode('utf-8')).hexdigest()


def save_layer_result(bundle, result, task, records, output, *, method, max_length,
                      pooling, inputs, seed, sample_mode='fixed', evaluation=None,
                      export_atlas=False, extra=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if len(records) != result.n_examples or len(inputs) != len(records):
        raise ValueError('Result and input counts differ')
    config = bundle.model.config
    text_config = getattr(config, 'text_config', config)
    blocks = getattr(text_config, 'num_hidden_layers', None)
    if blocks is not None and blocks+(0 if pooling=='cls' else 1) != result.n_layers:
        raise ValueError('Unexpected returned hidden-state count')
    matrix = result.matrix.numpy()
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, atol=1e-6):
        raise ValueError('Invalid similarity matrix')
    report = dict(stage='milestone8', created_utc=datetime.now(timezone.utc).isoformat(),
                  model_id=bundle.model_id, model_kind=bundle.model_kind,
                  resolved_revision=checkpoint_revision(bundle, (extra or {}).get('requested_revision')),
                  task=task, sample_mode=sample_mode, seed=seed,
                  sampling=sampling_metadata(task, sample_mode), n_examples=result.n_examples,
                  n_hidden_states=result.n_layers, method=method, pooling=pooling,
                  representation=pooling, input_sha256=input_hash(inputs),
                  sample_indices=[r['idx'] for r in records], max_length=max_length,
                  device=str(bundle.device), dtype=str(bundle.dtype),
                  labels=[f'block_{i}' for i in range(1,result.n_layers+1)] if pooling=='cls' else ['embeddings']+[f'block_{i}' for i in range(1,result.n_layers)],
                  outputs={'matrix_numpy':'similarity.npy','heatmap':'heatmap.png'})
    if extra:
        report.update(extra)
    if evaluation is not None:
        report['evaluation']=evaluation
        write_json(output/'evaluation.json', evaluation)
    np.save(output/'similarity.npy', matrix)
    save_similarity_heatmap(matrix, output/'heatmap.png',
        title=f'{task}, {method}, {pooling}, n={result.n_examples}',
        vmin=0 if method=='linear_cka' else -1, colorbar_label=method, includes_embedding=pooling!='cls')
    write_json(output/'manifest.json', report)
    write_json(output/'similarity.json', {'metadata':report,'matrix':matrix.tolist()})
    if export_atlas:
        export_run(output)
    return report


def save_delta(left, right, output, title, *, includes_embedding=True):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    a,b=np.asarray(left),np.asarray(right)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError('Matrices must have matching square layouts')
    d=a-b
    x,y=a[np.triu_indices_from(a,1)],b[np.triu_indices_from(b,1)]
    delta=x-y
    report={'mean_signed_difference':float(delta.mean()),'mean_absolute_difference':float(np.abs(delta).mean()),
            'max_absolute_difference':float(np.abs(delta).max()),
            'pearson_correlation':float(np.corrcoef(x,y)[0,1]) if x.std()>0 and y.std()>0 else None,
            'definition':'left minus right'}
    np.save(output/'difference.npy',d)
    limit=max(float(np.abs(d).max()),1e-12)
    save_similarity_heatmap(d,output/'difference.png',title=title,vmin=-limit,vmax=limit,
                            colorbar_label='Left minus right',cmap='RdBu_r',includes_embedding=includes_embedding)
    write_json(output/'comparison.json',report)
    return report
