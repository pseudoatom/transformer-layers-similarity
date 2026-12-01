"""One real forward pass and GPU-memory measurement, not an estimated fit."""
import argparse
import gc
import json
from pathlib import Path
import torch
from .models import load_model, choose_device
from .extraction import iter_hidden_state_batches
from .milestone8_io import write_json

DEFAULT_MODELS=('EleutherAI/pythia-70m','EleutherAI/pythia-160m','EleutherAI/pythia-410m','EleutherAI/pythia-1b','EleutherAI/pythia-1.4b','Qwen/Qwen2.5-1.5B','google/gemma-3-1b-pt','Qwen/Qwen3.5-0.8B-Base','google-bert/bert-base-uncased','answerdotai/ModernBERT-base')


def probe(model_id, *, model_kind, device, dtype, max_length):
    device=choose_device(device)
    if device.type=='cuda':
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    bundle=load_model(model_id,model_kind=model_kind,device=str(device),dtype=dtype)
    # Use distinct input tokens and record actual length; no claim about max-context fit.
    text=' '.join(['The experiment measures model representations.']*max_length)
    iterator=iter_hidden_state_batches(bundle,[text],batch_size=1,max_length=max_length)
    batch=next(iterator); iterator.close()
    if not all(torch.isfinite(s).all() for s in batch.hidden_states): raise ValueError('Nonfinite hidden states')
    config=bundle.model.config
    text_config=getattr(config,'text_config',config)
    expected=getattr(text_config,'num_hidden_layers',None)
    if expected is not None and len(batch.hidden_states)!=expected+1: raise ValueError('Unexpected hidden state count')
    report={'model_id':model_id,'model_kind':model_kind,'model_type':getattr(config,'model_type',None),
            'resolved_revision':getattr(config,'_commit_hash',None),'dtype':str(bundle.dtype),'device':str(device),
            'parameters':sum(p.numel() for p in bundle.model.parameters()),'n_hidden_states':len(batch.hidden_states),
            'shape':list(batch.hidden_states[-1].shape),'requested_max_length':max_length,'actual_tokens':int(batch.attention_mask.sum()),'status':'passed'}
    if device.type=='cuda':
        torch.cuda.synchronize(device)
        report.update(peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,
                      total_device_mib=torch.cuda.get_device_properties(device).total_memory/2**20)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',nargs='+',default=list(DEFAULT_MODELS));p.add_argument('--device',default='auto');p.add_argument('--dtype',choices=['auto','float32','float16','bfloat16'],default='float32');p.add_argument('--max-length',type=int,default=128);p.add_argument('--output',required=True)
    a=p.parse_args(); reports=[]
    if a.max_length<1: p.error('Positive max length required')
    for model in a.models:
        kind='encoder' if model in ('google-bert/bert-base-uncased','answerdotai/ModernBERT-base') else 'causal_lm'
        try: report=probe(model,model_kind=kind,device=a.device,dtype=a.dtype,max_length=a.max_length)
        except Exception as e: report={'model_id':model,'status':'failed','error_type':type(e).__name__,'error':str(e)}
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        reports.append(report); print(json.dumps(report))
        output=Path(a.output); output.parent.mkdir(parents=True,exist_ok=True); write_json(output,reports)
    if any(r['status']=='failed' for r in reports): raise SystemExit(1)

if __name__=='__main__': main()
