"""Bounded convergence and fit stages. No evaluation is read by this script."""
import argparse
from collections import Counter
import hashlib
import json
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from architectures import R,W,P8,CFG,WEIGHTS,RES,weight,model,fingerprint,LABELS,prior

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def save_json(p,obj):prior.dump(p,obj)

def load_rows():
    source=P8/'manifests/frozen_roster.csv'
    assert fingerprint(source)==load(P8/'manifests/evaluation_lock.json')['roster']
    return prior.table(source)

def prepare():
    rows=load_rows()
    assert len(rows)==15200 and all('/train/' in x['relative_path'] for x in rows)
    assert len({x['decoded_sha256'] for x in rows})==len(rows)
    weights={}
    reports={p.name:fingerprint(p) for p in sorted(P8.glob('*.md'))}
    for name in CFG['models']:
        try:
            m=model(name,51)
            path,sha=weight(name) if name in WEIGHTS else (RES,fingerprint(RES))
            weights[name]=dict(status='verified',sha256=sha,path=path.relative_to(W).as_posix(),
                               parameters=sum(p.numel() for p in m.parameters()),
                               url=WEIGHTS[name][2] if name in WEIGHTS else 'https://download.pytorch.org/models/resnet18-f37072fd.pth')
        except (RuntimeError,ValueError,FileNotFoundError) as e:
            weights[name]=dict(status='unavailable',reason=repr(e),url=WEIGHTS[name][2] if name in WEIGHTS else '')
    assert all(weights[n]['status']=='verified' for n in ('R18','M02'))
    save_json(R/'configs/inputs.json',dict(weights=weights,roster=fingerprint(P8/'manifests/frozen_roster.csv'),
              phase8b_reports=reports,protocol=fingerprint(R/'FROZEN_PROTOCOL.md'),
              config=fingerprint(R/'configs/protocol.json'),official_test=False))
    print(weights,flush=True)

def available():
    i=load(R/'configs/inputs.json')
    assert i['config']==fingerprint(R/'configs/protocol.json') and i['protocol']==fingerprint(R/'FROZEN_PROTOCOL.md')
    return [n for n in CFG['models'] if i['weights'][n]['status']=='verified']

def schedule(fit,seed,num):
    rng=random.Random(seed)
    repeats=[]
    while len(repeats)<num*64:
        cycle=list(range(len(fit)))
        rng.shuffle(cycle)
        repeats.extend(cycle)
    order=np.array(repeats[:num*64]).reshape(num,64)
    h=hashlib.sha256('\n'.join(','.join(fit[i]['image_id'] for i in x) for x in order).encode()).hexdigest()
    return order,h

def train(name,seed,pool,budget,arm,fit,x,valid,v,extend=False):
    tag=f'{name}_{arm}_{pool}_{budget}_{seed}'
    dest=R/'results'/f'{tag}.json'
    target=2880 if extend else (360 if arm=='replay' else 1440)
    record=load(dest) if dest.exists() else None
    if record and (not extend or record.get('extended',False)): return
    ix,draw=schedule(fit,seed,target)
    y=torch.tensor([LABELS.index(x['extrusion_class']) for x in fit],device='cuda')
    if arm=='replay':
        ref=load(P8/'results'/f'{name}_{pool}_{budget}_{seed}.json')
        assert draw==ref['sampling_sha256']
    m=model(name,seed).to('cuda',memory_format=torch.channels_last)
    h2=CFG['schedules'].get(arm,{'lr':.0003,'wd':0.})
    optimizer=(torch.optim.Adam if arm=='replay' else torch.optim.AdamW)(
              m.parameters(),lr=h2['lr'],weight_decay=h2['wd'],fused=True)
    start=0
    hist=[]
    if extend:
        state=torch.load(R/'checkpoints'/f'{tag}_1440.pt',map_location='cuda',weights_only=True)
        m.load_state_dict(state['state'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'].cpu())
        torch.cuda.set_rng_state(state['gpu_rng'].cpu())
        hist=record['history']
        start=1440
    validation_steps={120,240,360} if arm=='replay' else {360,720,1440,1800,2160,2520,2880}
    transferred=torch.from_numpy(ix[start:]).to('cuda')
    m.train()
    began=time.perf_counter()
    loss_list=[]
    stale=0
    best=max((r['validation']['all']['f1'] for r in hist),default=-1)
    torch.cuda.reset_peak_memory_stats()
    for step,b in enumerate(transferred,start+1):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits=m(prior.normalized(x[b]))
            loss=F.cross_entropy(logits,y[b])
        loss.backward()
        optimizer.step()
        loss_list.append(loss.detach())
        if step in validation_steps:
            avg=float(torch.stack(loss_list).mean())
            assert np.isfinite(avg),tag
            loss_list=[]
            z=prior.logits(m,v,batch=64 if name not in ('R18','M02') else 128)
            score=prior.metrics(valid,z)
            hist.append(dict(step=step,loss=avg,validation=score,elapsed=time.perf_counter()-began))
            print(tag,step,round(score['all']['f1'],4),round(score['infill']['f1'],4),flush=True)
            prior.csvwrite(R/'results'/f'{tag}_{step}_validation.csv',prior.predictions(valid,z))
            saved=dict(state=m.state_dict(),step=step,seed=seed)
            if step==1440:
                saved.update(optimizer=optimizer.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state())
            prior.save(R/'checkpoints'/f'{tag}_{step}.pt',saved)
            m.train()
            if score['all']['f1']>best:
                best=score['all']['f1']
                stale=0
            else:stale+=1
            if extend and stale>=CFG['extended_gate']['patience_checks']:break
    seconds=time.perf_counter()-began+(record['seconds'] if record else 0)
    output=dict(model=name,seed=seed,budget=budget,pool=pool,schedule=arm,
                history=hist,seconds=seconds,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                sampling_sha256=draw,extended=extend)
    if arm=='replay':
        old=prior.table(P8/'results'/f'{name}_{pool}_{budget}_{seed}_validation.csv')
        new=prior.predictions(valid,z)
        assert [r['image_id'] for r in old]==[r['image_id'] for r in new]
        output['replay_agreement']=sum(a['predicted']==b['predicted'] for a,b in zip(old,new,strict=True))
        output['replay_max_logit_delta']=max(abs(float(a[k])-b[k]) for a,b in zip(old,new,strict=True) for k in LABELS)
        output['original_360']=ref['history'][-1]['validation']
    save_json(dest,output)
    print('complete',tag,round(seconds,1),flush=True)

def best(record):
    return max(record['history'],key=lambda k:(k['validation']['all']['f1'],k['validation']['infill']['f1'],-k['step']))

def from_run(name,pool,budget,seed,arm):
    return load(R/'results'/f'{name}_{arm}_{pool}_{budget}_{seed}.json')

def recipe():
    choice={}
    for name in available():
        candidates={arm:best(from_run(name,82001,2000,51,arm)) for arm in CFG['schedules']}
        choice[name]=max(candidates,key=lambda a:(candidates[a]['validation']['all']['f1'],
                         candidates[a]['validation']['infill']['f1'],a=='a'))
    save_json(R/'configs/recipes.json',choice)
    print('Validation-selected schedules',choice,flush=True)
    return choice

def pick_efficiency(primary):
    summaries={a:np.mean([best(r)['validation']['all']['f1'] for r in runs]) for a,runs in primary.items()}
    fully=[a for a in ('DeiT','Swin') if a in summaries and summaries[a]>=summaries['R18']-.02]
    other=[a for a in ('M02','Mobile','DeiT') if a in summaries]
    choices=fully or other
    candidate=max(choices,key=summaries.get) if choices else None
    return dict(efficiency=['R18',candidate] if candidate else ['R18'],
          validation_mean={a:float(x) for a,x in summaries.items()})

def run(stage):
    names=available()
    prior.runtime()
    rows=load_rows()
    valid=[r for r in rows if r['partition']=='validation']
    xv=prior.read_pixels(valid)
    def fit_data(pool,budget):
        rr=[r for r in rows if r['training_subset_seed']==str(pool)][:budget]
        assert len(rr)==budget and sum(r['domain']=='real' for r in rr)==budget//2
        return rr,prior.read_pixels(rr)
    if stage=='replay':
        fit,x=fit_data(82001,2000)
        for seed in CFG['seeds']:
            for name in ('R18','M02'):
                train(name,seed,82001,2000,'replay',fit,x,valid,xv)
    elif stage=='smoke':
        x=torch.randint(0,256,(64,224,224,3),dtype=torch.uint8,device='cuda')
        out={}
        for name in names:
            m=model(name,51).to('cuda',memory_format=torch.channels_last)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=time.perf_counter()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=m(prior.normalized(x))
                loss=F.cross_entropy(z,torch.arange(len(z),device='cuda')%3)
            loss.backward()
            torch.cuda.synchronize()
            assert z.shape==(64,3) and torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
            out[name]=dict(seconds=time.perf_counter()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20)
            print(name,out[name],flush=True)
        save_json(R/'results/smoke.json',out)
    elif stage=='primary':
        fit,x=fit_data(82001,2000)
        for name in names:
            for arm in CFG['schedules']:
                train(name,51,82001,2000,arm,fit,x,valid,xv)
        chosen=recipe()
        for seed in (52,53):
            for name,arm in chosen.items():
                train(name,seed,82001,2000,arm,fit,x,valid,xv)
        gates={}
        for name,arm in chosen.items():
            gains=[]
            for seed in CFG['seeds']:
                rr=from_run(name,82001,2000,seed,arm)
                val={row['step']:row['validation']['all']['f1'] for row in rr['history']}
                gains.append(val[1440]-val[720])
            gate=sum(g>=.01 for g in gains)>=2 and np.mean(gains)>=.01
            gates[name]=dict(extended=bool(gate),validation_gains=gains)
            if gate:
                for seed in CFG['seeds']:train(name,seed,82001,2000,arm,fit,x,valid,xv,extend=True)
        primary={name:[from_run(name,82001,2000,s,a) for s in CFG['seeds']] for name,a in chosen.items()}
        save_json(R/'configs/selection.json',dict(gates=gates,**pick_efficiency(primary)))
    elif stage=='efficiency':
        selected=load(R/'configs/selection.json')['efficiency']
        chosen=load(R/'configs/recipes.json')
        for budget in (500,1000,2000,4000):
            for pool in CFG['eff_subsets']:
                fit,x=fit_data(pool,budget)
                for seed in CFG['eff_seeds']:
                    for name in selected:train(name,seed,pool,budget,chosen[name],fit,x,valid,xv)
                del x

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('stage',choices=('prepare','smoke','replay','primary','efficiency'))
    stage=arg.parse_args().stage
    prepare() if stage=='prepare' else run(stage)
