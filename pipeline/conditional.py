"""Correctness-conditioned maps using matched-size subsets of a fresh evaluation."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch

from .data import load_examples
from .evaluation import evaluate, SUPPORTED_EVAL_TASKS
from .extraction import iter_hidden_state_batches, HiddenStateBatch
from .models import load_model
from .similarity import compute_similarity
from .milestone8_io import save_layer_result, save_delta, write_json, input_hash

METHODS=('mean_pool_cosine','centered_cosine','linear_cka')


def split_outcomes(records, outcomes, correctness='correct', min_group=10, seed=0):
    if min_group<3 or len(outcomes)!=len(records): raise ValueError('Invalid outcome count or minimum group')
    groups={True:[],False:[]}
    for i,(r,o) in enumerate(zip(records,outcomes)):
        if o['sample_position']!=i or o['idx']!=r['idx']: raise ValueError('Outcome/sample identity mismatch')
        if o['status']!='evaluated': continue
        hit=o.get(correctness)
        if type(hit) is not bool: raise ValueError(f'Missing boolean {correctness}')
        groups[hit].append(i)
    n=min(len(groups[True]),len(groups[False]))
    counts={'correct':len(groups[True]),'incorrect':len(groups[False]),'excluded':len(records)-sum(map(len,groups.values()))}
    if n<min_group: return counts,None
    rng=random.Random(seed)
    return counts,{name:sorted(rng.sample(groups[key],n)) for key,name in [(True,'correct'),(False,'incorrect')]}


def collect_pooled(bundle, texts, batch_size, max_length):
    # Preserve sample order, keep only [L,N,D] pooled representations on CPU.
    chunks=[]
    for batch in iter_hidden_state_batches(bundle,texts,batch_size=batch_size,max_length=max_length):
        mask=batch.attention_mask
        weights=mask[:, :, None].float()
        lengths=weights.sum(1)
        if (lengths==0).any(): raise ValueError('Empty token sequence')
        pooled=torch.stack([(s*weights).sum(1)/lengths for s in batch.hidden_states])
        chunks.append(pooled)
    return torch.cat(chunks,dim=1)


def pooled_similarity(x, method):
    n=x.shape[1]
    return compute_similarity([HiddenStateBatch(tuple(s[:,None,:] for s in x),torch.ones(n,1,dtype=torch.bool),tuple(range(n)))],method=method)


def run(args):
    if args.samples<3 or args.min_group<3 or args.batch_size<1: raise ValueError('Invalid counts')
    random.seed(args.seed); torch.manual_seed(args.seed)
    records=load_examples(args.task,args.samples,'fixed'); texts=[r['prompt'] for r in records]
    output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    bundle=load_model(args.model_id,device=args.device,dtype=args.dtype,revision=args.revision)
    answer='answer' if args.task in ('lambada','gsm8k') else 'label'
    metrics=evaluate(bundle,records,task=args.task,context_field='prompt',answer_field=answer,max_length=args.max_length,max_new_tokens=args.eval_max_new_tokens,include_examples=True)
    outcomes=metrics.pop('per_example'); write_json(output/'evaluation.json',metrics); write_json(output/'evaluation_examples.json',outcomes)
    counts,groups=split_outcomes(records,outcomes,args.correctness,args.min_group,args.seed)
    chosen_accuracy=metrics['accuracy'] if args.correctness=='correct' else metrics['token_normalized_accuracy']
    chance=metrics.get('chance_accuracy')
    report={'task':args.task,'model_id':args.model_id,'input_sha256':input_hash(texts),'counts':counts,
            'parent_evaluation':metrics,'correctness_field':args.correctness,'seed':args.seed,'min_group':args.min_group,
            'above_expected_chance':None if chance is None else chosen_accuracy>chance,'status':'completed',
            'group_selection':'equal counts, deterministic random subsampling without replacement'}
    if groups is None:
        report.update(status='skipped',reason='insufficient correct or incorrect examples')
    elif chance is not None and chosen_accuracy<=chance and not args.allow_below_chance:
        report.update(status='skipped',reason='accuracy does not exceed expected random-choice baseline')
    if report['status']=='skipped':
        write_json(output/'conditional.json',report); print(report['reason'],counts); return report
    report['group_sample_indices']={k:[records[i]['idx'] for i in ids] for k,ids in groups.items()}
    report['group_size']=len(groups['correct'])
    maps={}
    for name,ids in groups.items():
        chosen=[records[i] for i in ids]; chosen_texts=[texts[i] for i in ids]
        x=collect_pooled(bundle,chosen_texts,args.batch_size,args.max_length)
        for method in args.methods:
            result=pooled_similarity(x,method); maps[name,method]=result.matrix.numpy()
            save_layer_result(bundle,result,args.task,chosen,output/name/method,method=method,max_length=args.max_length,
                pooling='masked_mean',inputs=chosen_texts,seed=args.seed,export_atlas=args.export_atlas,
                extra={'condition':name,'parent_evaluation':metrics,'requested_revision':args.revision,
                       'correctness_field':args.correctness,'parent_input_sha256':report['input_sha256']})
    report['comparisons']={method:save_delta(maps['correct',method],maps['incorrect',method],output/'difference'/method,
        f'{args.task}: correct − incorrect · {method}') for method in args.methods}
    write_json(output/'conditional.json',report); print('Balanced group size:',report['group_size']); return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id',default='Qwen/Qwen2.5-1.5B');p.add_argument('--revision');p.add_argument('--task',required=True,choices=SUPPORTED_EVAL_TASKS)
    p.add_argument('--samples',type=int,default=100);p.add_argument('--min-group',type=int,default=10)
    p.add_argument('--correctness',choices=['correct','normalized_correct'],default='correct')
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='auto');p.add_argument('--dtype',choices=['auto','float32','float16','bfloat16'],default='auto')
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--max-length',type=int,default=512);p.add_argument('--eval-max-new-tokens',type=int,default=32)
    p.add_argument('--allow-below-chance',action='store_true');p.add_argument('--export-atlas',action='store_true');p.add_argument('--output-dir',required=True)
    args=p.parse_args()
    if args.correctness=='normalized_correct' and args.task in ('lambada','gsm8k'): p.error('normalized correctness is only available for multiple choice')
    run(args)

if __name__=='__main__': main()
