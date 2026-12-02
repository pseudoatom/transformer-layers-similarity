"""Evaluate frozen GPT-NeoX models under controlled layer skipping/reordering."""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import random
import torch
from .data import load_examples
from .models import load_model, checkpoint_revision
from .evaluation import evaluate
from .interventions import neox_layers, make_routes, temporary_route, probe_route
from .export import sampling_metadata


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id', default='EleutherAI/pythia-410m')
    p.add_argument('--revision', default=None)
    p.add_argument('--task', choices=['lambada','hellaswag'], default='lambada')
    p.add_argument('--samples', type=int, default=100)
    p.add_argument('--sample-mode', choices=['first','fixed'], default='fixed')
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--device', default='auto')
    p.add_argument('--dtype', choices=['float32','float16','bfloat16'], default='float32')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--middle-start', type=int, default=6)
    p.add_argument('--middle-stop', type=int, default=22)
    p.add_argument('--skip-count', type=int, default=2)
    p.add_argument('--variants', nargs='+', choices=['skip_early','skip_middle','skip_late','reverse_middle','shuffle_middle'], default=None)
    p.add_argument('--output-dir', default='results/milestone5c')
    return p.parse_args(argv)


def run(args):
    if args.samples < 1 or args.max_length < 2:
        raise ValueError('Positive samples and max_length >= 2 required')
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    examples = load_examples(args.task, args.samples, args.sample_mode)
    bundle = load_model(args.model_id, model_kind='causal_lm', device=args.device,
                        dtype=args.dtype, revision=args.revision, attn_implementation='eager')
    _, original = neox_layers(bundle.model)
    routes = make_routes(len(original), args.middle_start, args.middle_stop, args.skip_count, args.seed)
    if args.variants is not None:
        routes = [r for r in routes if r.name == 'baseline' or r.name in args.variants]
    ids = bundle.tokenizer.encode(examples[0]['prompt'], add_special_tokens=False)[:min(16,args.max_length)]
    if not ids:
        raise ValueError('Empty probe tokens')
    baseline_probe = probe_route(bundle, original, routes[0].order, ids)
    reports = []
    baseline = None
    for route in routes:
        print(f'{route.name}: {list(route.order)}', flush=True)
        with temporary_route(bundle.model, route.order):
            current_probe = probe_route(bundle, original, route.order, ids)
            if route.name == 'baseline':
                torch.testing.assert_close(current_probe, baseline_probe, rtol=1e-5, atol=1e-5)
            metrics = evaluate(bundle, examples, task=args.task, context_field='prompt',
                               answer_field='answer' if args.task == 'lambada' else 'label',
                               max_length=args.max_length)
        restored_probe = probe_route(bundle, original, routes[0].order, ids)
        torch.testing.assert_close(restored_probe, baseline_probe, rtol=1e-5, atol=1e-5)
        if baseline is None:
            baseline = metrics
        if (metrics['n_evaluated'], metrics['skipped_sample_indices']) != (baseline['n_evaluated'], baseline['skipped_sample_indices']):
            raise RuntimeError('Evaluation coverage differs from baseline')
        row = dict(name=route.name, order=list(route.order), n_executed_blocks=len(route.order),
                   skipped_blocks=sorted(set(range(len(original)))-set(route.order)),
                   evaluation=metrics, accuracy_delta_pp=100*(metrics['accuracy']-baseline['accuracy']))
        if 'token_normalized_accuracy' in metrics:
            row['normalized_accuracy_delta_pp'] = 100*(metrics['token_normalized_accuracy']-baseline['token_normalized_accuracy'])
        if 'target_perplexity' in metrics:
            row['target_perplexity_ratio'] = metrics['target_perplexity']/baseline['target_perplexity']
        reports.append(row)
        print(f"Accuracy: {metrics['accuracy']:.4f}; delta: {row['accuracy_delta_pp']:+.1f} pp; evaluated: {metrics['n_evaluated']}", flush=True)
    import transformers
    result = dict(stage='milestone5c_layer_interventions', created_utc=datetime.now(timezone.utc).isoformat(),
                  model_id=bundle.model_id, requested_revision=args.revision,
                  resolved_revision=checkpoint_revision(bundle,args.revision),
                  task=args.task, sample_mode=args.sample_mode, sampling=sampling_metadata(args.task,args.sample_mode),
                  n_examples=len(examples), records_sha256=hashlib.sha256(json.dumps(examples,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
                  sample_indices=[r.get('idx') for r in examples], max_length=args.max_length,
                  seed=args.seed, device=str(bundle.device), dtype=str(bundle.dtype), attention_backend='eager',
                  torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                  original_depth=len(original), middle_start=args.middle_start, middle_stop_exclusive=args.middle_stop,
                  skip_count=args.skip_count, use_cache=False, routes=reports)
    output = Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=True)
    (output/'interventions.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    columns = ['variant','n_executed_blocks','n_evaluated','accuracy','accuracy_delta_pp',
               'token_normalized_accuracy','normalized_accuracy_delta_pp','target_perplexity','target_perplexity_ratio']
    with (output/'interventions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        writer.writeheader()
        for row in reports:
            flat={**row, **row['evaluation'], 'variant':row['name']}
            writer.writerow({k:flat.get(k) for k in columns})
    print(f'Saved: {output / "interventions.json"}; {output / "interventions.csv"}')
    return result


if __name__ == '__main__':
    run(parse_args())
