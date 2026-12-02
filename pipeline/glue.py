"""Native sentence-pair encoder maps and optional supervised GLUE fine-tuning."""
import argparse
import random
from pathlib import Path

import numpy as np
import torch

from .eda import GLUE_TASKS, summarize_records
from .extraction import HiddenStateBatch
from .models import ModelBundle, load_model, choose_device, checkpoint_revision
from .similarity import compute_similarity
from .result_io import save_layer_result, save_delta, write_json

METHODS=('mean_pool_cosine','centered_cosine','linear_cka')


def tokenize_records(tokenizer, records, max_length):
    a=[r['text_a'] for r in records]; b=[r.get('text_b') for r in records]
    if any(v is None for v in b) and not all(v is None for v in b):
        raise ValueError('Mixed single and paired examples in batch')
    args=(a,) if all(v is None for v in b) else (a,b)
    return tokenizer(*args, padding=True, truncation=True, max_length=max_length,
                     return_tensors='pt', return_attention_mask=True)


@torch.inference_mode()
def iter_glue_batches(bundle, records, *, batch_size=8, max_length=512, pooling='cls'):
    if not records or batch_size<1 or max_length<1 or pooling not in ('cls','masked_mean'):
        raise ValueError('Invalid extraction configuration')
    bundle.model.eval()
    for start in range(0,len(records),batch_size):
        rows=records[start:start+batch_size]
        inputs=tokenize_records(bundle.tokenizer,rows,max_length)
        mask=inputs['attention_mask'].bool().cpu()
        if not mask.any(1).all():
            raise ValueError('All-padding input')
        if pooling=='cls':
            cls=bundle.tokenizer.cls_token_id
            if cls is None or not (inputs['input_ids'][:,0]==cls).all() or not mask[:,0].all():
                raise ValueError('Expected CLS token at position zero')
        out=bundle.model(**{k:v.to(bundle.device) for k,v in inputs.items()},output_hidden_states=True,return_dict=True)
        states=out.hidden_states
        if not states or any(s.ndim!=3 or tuple(s.shape[:2])!=tuple(mask.shape) for s in states):
            raise ValueError('Invalid hidden state layout')
        # A constant initial CLS embedding has undefined centered cosine/CKA.
        states=tuple((s[:,:1,:] if pooling=='cls' else s).detach().float().cpu() for s in (states[1:] if pooling=='cls' else states))
        if pooling=='cls': mask=mask[:,:1]
        yield HiddenStateBatch(states,mask,tuple(range(start,start+len(rows))))


def glue_metrics(task, predicted, labels):
    p=np.asarray(predicted); y=np.asarray(labels)
    if p.shape!=y.shape or p.ndim!=1 or not len(y): raise ValueError('Invalid predictions')
    if task=='stsb':
        def corr(a,b):
            return float(np.corrcoef(a,b)[0,1]) if a.std()>0 and b.std()>0 else None
        def rank(a):
            _,inv,counts=np.unique(a,return_inverse=True,return_counts=True)
            return (np.cumsum(counts)-(counts+1)/2)[inv]
        return {'pearson':corr(p,y),'spearman':corr(rank(p),rank(y)), 'mse':float(((p-y)**2).mean())}
    tp=int(((p==1)&(y==1)).sum()); tn=int(((p==0)&(y==0)).sum())
    fp=int(((p==1)&(y==0)).sum()); fn=int(((p==0)&(y==1)).sum())
    d=((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))**.5
    return {'accuracy':float((p==y).mean()),'chance_accuracy':.5,
            'majority_baseline':float(max((y==0).mean(),(y==1).mean())),
            **({'matthews_correlation':(tp*tn-fp*fn)/d if d else 0.0} if task=='cola' else {}),
            **({'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0} if task=='mrpc' else {})}


def load_train(task, cap, seed):
    from benchmarks.loaders import SOURCES, format_row
    from datasets import load_dataset
    path,config,_=SOURCES[task]
    ds=load_dataset(path,config,split='train')
    ids=list(range(len(ds)))
    random.Random(seed).shuffle(ids)
    if cap: ids=ids[:cap]
    return [{'idx':i,**format_row(task,ds[i])} for i in ids]


def train_classifier(bundle, records, task, *, batch_size, max_length, epochs, lr, seed):
    if epochs<1 or batch_size<1 or lr<=0 or not records: raise ValueError('Invalid training settings')
    model=bundle.model
    model.requires_grad_(True)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    n_steps=0; losses=[]
    for epoch in range(epochs):
        model.train(); ids=list(range(len(records))); random.Random(seed+epoch).shuffle(ids)
        total=0
        for start in range(0,len(ids),batch_size):
            rows=[records[i] for i in ids[start:start+batch_size]]
            tokens=tokenize_records(bundle.tokenizer,rows,max_length)
            labels=torch.tensor([r['label'] for r in rows],device=bundle.device,
                                dtype=torch.float32 if task=='stsb' else torch.long)
            opt.zero_grad(set_to_none=True)
            out=model(**{k:v.to(bundle.device) for k,v in tokens.items()},labels=labels,return_dict=True)
            if not torch.isfinite(out.loss): raise ValueError('Nonfinite training loss')
            out.loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=out.loss.item()*len(rows); n_steps+=1
        losses.append(total/len(records)); print(f'Epoch {epoch+1}: train loss={losses[-1]:.5f}')
    model.eval(); model.requires_grad_(False)
    return {'n_train':len(records),'train_split':'train','train_indices':[r['idx'] for r in records],
            'epochs':epochs,'learning_rate':lr,'batch_size':batch_size,'optimizer_steps':n_steps,'epoch_train_loss':losses,'seed':seed}


@torch.inference_mode()
def evaluate_classifier(bundle, records, task, batch_size, max_length):
    bundle.model.eval(); predictions=[]
    for start in range(0,len(records),batch_size):
        rows=records[start:start+batch_size]
        tokens=tokenize_records(bundle.tokenizer,rows,max_length)
        out=bundle.model(**{k:v.to(bundle.device) for k,v in tokens.items()},return_dict=True)
        if not torch.isfinite(out.logits).all(): raise ValueError('Nonfinite logits')
        p=out.logits.squeeze(-1) if task=='stsb' else out.logits.argmax(-1)
        predictions.extend(p.cpu().tolist())
    labels=[r['label'] for r in records]
    metrics=glue_metrics(task,predictions,labels)
    return {'task':task,'n_requested':len(records),'n_evaluated':len(records),'protocol':'supervised_validation',**metrics}, [dict(idx=r['idx'],label=r['label'],prediction=p) for r,p in zip(records,predictions)]


def load_classifier(model_id, task, device, revision):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    kwargs=dict(revision=revision,trust_remote_code=False)
    tokenizer=AutoTokenizer.from_pretrained(model_id,**kwargs); tokenizer.padding_side='right'
    model=AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=1 if task=='stsb' else 2,
        dtype=torch.float32,**kwargs).to(device)
    return ModelBundle(model,tokenizer,device,torch.float32,model_id,'encoder')


def run(args):
    from benchmarks import load_sample
    if args.samples<3 or args.train_samples<0 or args.batch_size<1 or args.max_length<1:
        raise ValueError('Invalid counts or length')
    random.seed(args.seed); torch.manual_seed(args.seed)
    records=load_sample(args.task)[:args.samples]
    if len(records)<3: raise ValueError('At least 3 validation examples required')
    output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    inputs=[[r['text_a'],r['text_b']] for r in records]
    bundle=load_model(args.model_id,model_kind='encoder',device=args.device,dtype='float32',revision=args.revision)
    diagnostics,_=summarize_records(bundle.tokenizer,args.task,records,args.max_length)
    source_revision=checkpoint_revision(bundle,args.revision)
    maps={}
    for method in args.methods:
        result=compute_similarity(iter_glue_batches(bundle,records,batch_size=args.batch_size,max_length=args.max_length,pooling=args.pooling),method=method)
        maps[method]=result.matrix.numpy()
        save_layer_result(bundle,result,args.task,records,output/'pretrained'/method,method=method,max_length=args.max_length,
                          pooling=args.pooling,inputs=inputs,seed=args.seed,export_atlas=args.export_atlas,
                          extra={'checkpoint_stage':'pretrained','requested_revision':args.revision,'length_diagnostics':diagnostics})
    if not args.fine_tune: return
    del bundle
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    device=choose_device(args.device)
    bundle=load_classifier(args.model_id,args.task,device,source_revision or args.revision)
    train_records=load_train(args.task,args.train_samples,args.seed)
    training=train_classifier(bundle,train_records,args.task,batch_size=args.train_batch_size,max_length=args.max_length,epochs=args.epochs,lr=args.lr,seed=args.seed)
    checkpoint=output/'checkpoint'; bundle.model.save_pretrained(checkpoint); bundle.tokenizer.save_pretrained(checkpoint)
    metrics,predictions=evaluate_classifier(bundle,records,args.task,args.batch_size,args.max_length)
    write_json(output/'evaluation.json',metrics); write_json(output/'evaluation_examples.json',predictions); write_json(output/'training.json',training)
    bundle.model_id=f'{args.model_id} fine-tuned {args.task} seed {args.seed}'
    print(metrics)
    for method in args.methods:
        result=compute_similarity(iter_glue_batches(bundle,records,batch_size=args.batch_size,max_length=args.max_length,pooling=args.pooling),method=method)
        # STS-B is regression; do not attach a fabricated accuracy to Atlas.
        save_layer_result(bundle,result,args.task,records,output/'finetuned'/method,method=method,max_length=args.max_length,
            pooling=args.pooling,inputs=inputs,seed=args.seed,export_atlas=args.export_atlas,
            evaluation=metrics if 'accuracy' in metrics else None,
            extra={'checkpoint_stage':'finetuned','source_model_id':args.model_id,'source_revision':source_revision,
                   'resolved_revision':None,'checkpoint_path':str(checkpoint),
                   'training':{k:v for k,v in training.items() if k!='train_indices'},'length_diagnostics':diagnostics,'validation_metrics':metrics})
        save_delta(result.matrix.numpy(),maps[method],output/'difference'/method,f'{args.task}: fine-tuned − pretrained, {method}',includes_embedding=args.pooling!='cls')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-id',default='google-bert/bert-base-uncased'); p.add_argument('--revision')
    p.add_argument('--task',required=True,choices=GLUE_TASKS); p.add_argument('--samples',type=int,default=500)
    p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS)); p.add_argument('--pooling',choices=['cls','masked_mean'],default='cls')
    p.add_argument('--device',default='auto'); p.add_argument('--batch-size',type=int,default=8); p.add_argument('--max-length',type=int,default=512)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--fine-tune',action='store_true'); p.add_argument('--train-samples',type=int,default=2000,help='0 = full train split')
    p.add_argument('--train-batch-size',type=int,default=8); p.add_argument('--epochs',type=int,default=3); p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--export-atlas',action='store_true'); p.add_argument('--output-dir',required=True)
    run(p.parse_args())

if __name__=='__main__': main()
