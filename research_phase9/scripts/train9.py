"""Matched Phase 9 training with atomic progress and exact RNG/data resume."""
import argparse,random,time,math,os
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from common import *
from budget import cache_nested,decode

def steps_for(n):
    if n==4000:return [360,720,1440]
    if n in (10000,25000,50000,100000):return CFG['stages'][str(n)]
    return [1440,2880,math.ceil(n/64)]

def order(data,seed,maxstep):
    rng=random.Random(seed)
    n=len(data)
    order=[]
    while len(order)<maxstep*64:
        one=list(range(n));rng.shuffle(one);order.extend(one)
    order=np.asarray(order[:maxstep*64],np.int32).reshape(maxstep,64)
    h=hashlib.sha256()
    h.update(order.tobytes())
    for r in data:h.update(bytes.fromhex(r['image_id']))
    return order,h.hexdigest()

def selection(h):
    return max(h,key=lambda r:(r['validation']['all']['f1'],r['validation']['infill']['f1'],-r['step']))['step']

def snapshots(a,data,x,seed,stops,tag,valid,v):
    out=R/'results'/f'{tag}.json'
    if out.exists():
        try:
            existing=load(out)
        except (UnicodeError,json.JSONDecodeError):
            out.replace(R/'logs'/f'{tag}_{time.time_ns()}_record.bad')
        else:
            assert existing['history'][-1]['step']==stops[-1]
            return
    m=model(a,seed).to('cuda',memory_format=torch.channels_last)
    recipe=HP[REC[a]]
    opt=torch.optim.AdamW(m.parameters(),lr=recipe['lr'],weight_decay=recipe['wd'],fused=True)
    labels=torch.tensor([LABELS.index(r['extrusion_class']) for r in data],device='cuda')
    ix,signature=order(data,seed,stops[-1])
    recovered=R/'checkpoints'/f'{tag}_resume.pt'
    previous=R/'checkpoints'/f'{tag}_resume_previous.pt'
    initial=0;history=[];s=0.;peak=0.;loss_sum=torch.zeros((),device='cuda');loss_n=0
    for candidate in (recovered,previous):
        if not candidate.exists():
            continue
        try:
            state=torch.load(candidate,weights_only=True,map_location='cuda')
        except (OSError,RuntimeError,EOFError,ValueError) as e:
            candidate.replace(R/'logs'/f'{candidate.stem}_{time.time_ns()}.bad')
            print('quarantined resume',candidate.name,repr(e),flush=True)
            continue
        assert state['sig']==signature and state['stops']==stops
        m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'].cpu());torch.cuda.set_rng_state(state['gpu_rng'].cpu())
        initial=state['step'];history=state['history'];s=state['seconds'];peak=state['peak']
        loss_sum.fill_(state['loss_sum']);loss_n=state['loss_n']
        print('resumed',tag,initial,flush=True)
        break
    idx=torch.from_numpy(ix).to('cuda',dtype=torch.long)
    resident=isinstance(x,torch.Tensor)
    started=time.perf_counter()
    m.train()
    torch.cuda.reset_peak_memory_stats()
    for j in range(initial+1,stops[-1]+1):
        b=idx[j-1]
        inputs=x[b] if resident else torch.from_numpy(np.array(x[ix[j-1]],copy=True)).to('cuda')
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pred=m(prior.normalized(inputs));loss=F.cross_entropy(pred,labels[b])
        loss.backward();opt.step()
        loss_sum=loss_sum+loss.detach()
        loss_n+=1
        if j in stops:
            val=prior.logits(m,v,batch=64)
            sm=prior.metrics(valid,val)
            history.append(dict(step=j,loss=float(loss_sum)/loss_n,validation=sm))
            assert np.isfinite(history[-1]['loss'])
            loss_sum.zero_();loss_n=0
            prior.save(R/'checkpoints'/f'{tag}_s{j}.pt',dict(state=m.state_dict(),step=j))
            csv_out(R/'results'/f'{tag}_s{j}_validation.csv',prior.predictions(valid,val))
            m.train()
            print(tag,j,round(sm['all']['f1'],4),round(sm['infill']['f1'],4),flush=True)
        if j%180==0 or j==stops[-1]:
            peak=max(peak,torch.cuda.max_memory_allocated()/2**20)
            if recovered.exists():
                recovered.replace(previous)
            prior.save(recovered,dict(model=m.state_dict(),optimizer=opt.state_dict(),
                cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),sig=signature,stops=stops,step=j,
                history=history,seconds=s+time.perf_counter()-started,peak=peak,loss_sum=float(loss_sum),loss_n=loss_n))
    assert len(history)==len(stops)
    dump(out,dict(architecture=a,seed=seed,count=len(data),order_hash=signature,history=history,
        selection=selection(history),composition={'/'.join(k):v for k,v in Counter(
          (r['domain'],r['pattern'],r['extrusion_class']) for r in data).items()},
        seconds=s+time.perf_counter()-started,peak_mib=peak))
    print('complete',tag,round(s+time.perf_counter()-started,1),flush=True)

def source_rows():
    root=rows(R/'manifests/source_design.csv.gz')
    choices={'real3':(500,0),'real6':(1000,0),'mixed6':(500,500),'syn9':(500,1000),'real9':(1000,500)}
    for draw in (1,2):
        for name,limits in choices.items():
            part=[r for r in root if int(r['draw'])==draw and int(r['rank'])<=limits[r['domain']=='synthetic']]
            assert len(part)==sum(limits)*6
            yield draw,name,part

def full_cache():
    dest=R/'cache/full_eligible.npy'
    sig=load(R/'configs/inputs.json')['catalogue']
    p=R/'manifests/full_eligible.csv.gz'
    assert sha(p)==sig
    data=rows(p)
    if dest.exists():
        assert load(dest.with_suffix('.json'))==dict(source=sig,count=len(data))
        return data,np.load(dest,mmap_mode='r')
    tmp=dest.with_suffix('.building')
    img=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(len(data),224,224,3))
    for i,r in enumerate(data):
        img[i]=decode(r,verify=True)
        if (i+1)%50000==0:print('decoded full eligible',i+1,flush=True)
    img.flush();del img;tmp.replace(dest)
    dump(dest.with_suffix('.json'),dict(source=sig,count=len(data)))
    return data,np.load(dest,mmap_mode='r')

def run(args):
    lock=load(R/'configs/inputs.json')
    assert sha(R/'configs/protocol.json')==lock['protocol'] and sha(R/'manifests/source_design.csv.gz')==lock['source_design']
    assert (R/'results/adaptive.json').exists() and (R/'results/compute_pilot.json').exists()
    prior.runtime()
    valid=cohort('validation')
    v=prior.read_pixels(valid)
    if args.stage=='scale':
        for budget in args.budgets:
            data,arr=full_cache() if budget=='full' else cache_nested(int(budget))
            x=arr if budget=='full' else torch.from_numpy(np.array(arr,copy=True)).to('cuda')
            for seed in CFG['seeds']:
                for a in MODELS:
                    # Reuse compatible 4K Phase 8C runs, or fill missing Mobile and seed-53 runs.
                    if budget=='4000' and a in ('R18','Swin') and seed in (51,52) and load(R/'results/eligibility.json')['archived_4k_retained']==4000:
                        continue
                    snapshots(a,data,x,seed,steps_for(len(data)),f'{a}_scale_{budget}_{seed}',valid,v)
            del x,arr
            torch.cuda.empty_cache()
    elif args.stage=='source':
        for draw,name,part in source_rows():
            # Verify source-design hashes when opening the pixels.
            x=torch.from_numpy(np.stack([decode(r,verify=True) for r in part])).to('cuda')
            for seed in (51,52):
                for a in ('R18','Swin'):
                    snapshots(a,part,x,seed,[360,720],f'{a}_source_{draw}_{name}_{seed}',valid,v)
            del x
            torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['scale','source'])
    p.add_argument('budgets',nargs='*')
    run(p.parse_args())
