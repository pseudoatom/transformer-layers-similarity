"""Token-length and label diagnostics on the team's fixed benchmark samples."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

DECODER_TASKS = ('lambada', 'hellaswag', 'arc_challenge', 'gsm8k', 'winogrande')
GLUE_TASKS = ('cola', 'mrpc', 'qnli', 'rte', 'sst2', 'stsb', 'wnli')


def summarize_records(tokenizer, task, records, max_length):
    if not records or max_length < 1:
        raise ValueError('Nonempty records and positive max_length required')
    rows = []
    for record in records:
        if task in GLUE_TASKS:
            a, b = record['text_a'], record.get('text_b')
            args = (a,) if b is None else (a, b)
        elif task in DECODER_TASKS:
            args = (record['prompt'],)
        else:
            raise ValueError(f'Unknown task {task}')
        encoded = tokenizer(*args, padding=False, truncation=False,
                            return_attention_mask=False, verbose=False)
        length = len(encoded['input_ids'])
        rows.append({'idx': record['idx'], 'token_length': length,
                     'would_truncate': length > max_length, 'label': record.get('label')})
    lengths = np.asarray([r['token_length'] for r in rows])
    n_truncated = int((lengths > max_length).sum())
    report = {'task': task, 'n_examples': len(rows), 'max_length': max_length,
              'length_min': int(lengths.min()), 'length_max': int(lengths.max()),
              'length_mean': float(lengths.mean()), 'length_median': float(np.median(lengths)),
              'length_p90': float(np.quantile(lengths, .9)), 'length_p95': float(np.quantile(lengths, .95)),
              'n_truncated': n_truncated, 'truncation_fraction': n_truncated / len(rows)}
    if task in GLUE_TASKS and task != 'stsb':
        report['class_counts'] = dict(Counter(str(r['label']) for r in rows))
    if task == 'stsb':
        labels = np.asarray([r['label'] for r in rows], dtype=float)
        report['regression_labels'] = {'min': float(labels.min()), 'max': float(labels.max()), 'mean': float(labels.mean())}
    return report, rows


def run_eda(model_id, tasks, output_dir, *, samples=500, max_length=512, revision=None):
    from transformers import AutoTokenizer
    from benchmarks import load_sample
    if samples < 1 or max_length < 1:
        raise ValueError('Positive samples and max_length required')
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for task in tasks:
        records = load_sample(task)[:samples]
        summary, rows = summarize_records(tokenizer, task, records, max_length)
        summaries.append(summary)
        with (output / f'{task}_lengths.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['idx','token_length','would_truncate','label'])
            writer.writeheader(); writer.writerows(rows)
        print(f"{task}: n={len(rows)}, mean={summary['length_mean']:.1f}, p95={summary['length_p95']:.1f}, truncated={summary['n_truncated']}/{len(rows)}")
    report = {'tokenizer_id': model_id, 'requested_revision': revision, 'sample_mode': 'fixed',
              'requested_sample_cap': samples, 'max_length': max_length, 'tasks': summaries,
              'length_definition': 'Untruncated tokenizer input IDs, including tokenizer default special tokens; GLUE uses native sentence pairs.'}
    (output / 'eda.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(max(8, len(tasks)*.9), 5), constrained_layout=True)
    distributions = []
    for task in tasks:
        with (output / f'{task}_lengths.csv').open(encoding='utf-8') as f:
            distributions.append([int(r['token_length']) for r in csv.DictReader(f)])
    ax.boxplot(distributions)
    ax.set_xticks(range(1, len(tasks)+1), tasks, rotation=30, ha='right')
    ax.axhline(max_length, color='tab:red', linestyle='--', label=f'Max length = {max_length}')
    ax.set_ylabel('Untruncated token count'); ax.legend()
    fig.savefig(output / 'token_lengths.png', dpi=160); plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-id', default='EleutherAI/pythia-410m')
    parser.add_argument('--tasks', nargs='+', choices=(*DECODER_TASKS, *GLUE_TASKS), default=list(DECODER_TASKS))
    parser.add_argument('--samples', type=int, default=500)
    parser.add_argument('--max-length', type=int, default=512)
    parser.add_argument('--revision', default=None)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    run_eda(args.model_id, args.tasks, args.output_dir, samples=args.samples,
            max_length=args.max_length, revision=args.revision)


if __name__ == '__main__':
    main()
