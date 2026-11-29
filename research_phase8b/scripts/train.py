"""Train preregistered paired models using only fit and validation images."""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from sklearn.metrics import f1_score
from models import R,W,MODEL_NAMES,LABELS,Classifier,SpatialHead

CFG=json.loads((R/'configs/experiment.json').read_text())
SRC=W/'research_audit/raw_data/extracted'
DEVICE='cuda'
ROSTER=R/'manifests/frozen_roster.csv'

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def table(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def dump(path,obj):
    temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    temp.replace(path)

def save(path,obj):
    tmp=path.with_suffix('.pending')
    torch.save(obj,tmp)
    tmp.replace(path)

def csvwrite(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def prepare():
    original=W/'research_phase8a_addendum/manifests/provisional_cohorts.csv'
    audit=W/'research_phase8a_addendum/results'
    prior=[r for r in table(W/'research_audit/manifests/baseline_sample/image_manifest.csv') if r['split']=='train']
    prior+=table(W/'research_trials/manifests/official_development.csv')
    prior+=table(W/'research_phase5/manifests/frozen_real_risk.csv')
    new=table(original)
    assert all('/train/' in r['relative_path'] and r['printing_run_id']=='unknown' for r in new)
    for field in ('image_id','sha256','decoded_sha256','dhash'):
        assert len({r[field] for r in new})==15200
        assert not({r[field] for r in prior}&{r[field] for r in new})
    for r in new:
        assert digest(SRC/r['relative_path'])==r['sha256']
    sensitivities=table(audit/'overlap_sensitivity.csv')
    assert len(sensitivities)==30 and all(int(r['min_dhash_distance'])>=4 for r in sensitivities)
    shutil.copyfile(original,ROSTER)
    for stem in ('cohort_counts','overlap_sensitivity'):
        shutil.copyfile(audit/f'{stem}.csv',R/'manifests'/f'{stem}.csv')
    report_paths=sorted(p for root in ('research_phase8a','research_phase8a_addendum')
                        for p in (W/root).glob('*.md'))
    dump(R/'manifests/frozen_inputs.json',dict(roster_sha256=digest(ROSTER),
         protocol_sha256=digest(R/'FROZEN_EXPERIMENT_PROTOCOL.md'),config_sha256=digest(R/'configs/experiment.json'),
         prior_reports={p.relative_to(W).as_posix():digest(p) for p in report_paths},
         historical_records=len(prior),training_pools=[82001,82002,82003],test_opened=False))
    print('Verified 15,200 train-origin file hashes and frozen protocol',flush=True)

def read_pixels(rows,source=SRC):
    images=[]
    for r in rows:
        with Image.open(source/r['relative_path']) as im:
            a=np.asarray(im.convert('RGB'))
        assert a.shape==(224,224,3),r['relative_path']
        images.append(a)
    return torch.from_numpy(np.stack(images)).to(DEVICE)

def normalized(x):
    return (x.permute(0,3,1,2).float().div_(255)-MEAN)/STD

def runtime():
    global MEAN,STD
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True
    MEAN=torch.tensor([.485,.456,.406],device=DEVICE)[None,:,None,None]
    STD=torch.tensor([.229,.224,.225],device=DEVICE)[None,:,None,None]

def logits(model,images,batch=128):
    model.eval()
    with torch.inference_mode(),torch.autocast(DEVICE,dtype=torch.bfloat16):
        return np.concatenate([model(normalized(x)).float().cpu().numpy() for x in images.split(batch)])

def metrics(rows,z):
    y=np.array([LABELS.index(r['extrusion_class']) for r in rows])
    p=z.argmax(1)
    result={}
    for name in ('all','line','infill'):
        mask=np.ones(len(y),bool) if name=='all' else np.array([r['pattern']==name for r in rows])
        a,b=y[mask],p[mask]
        matrix=np.bincount(3*a+b,minlength=9).reshape(3,3)
        result[name]=dict(n=len(a),accuracy=float((a==b).mean()),
            f1=float(f1_score(a,b,labels=[0,1,2],average='macro',zero_division=0)),
            class_f1=f1_score(a,b,labels=[0,1,2],average=None,zero_division=0).tolist(),
            precision=(matrix.diagonal()/matrix.sum(0).clip(1)).tolist(),
            recall=(matrix.diagonal()/matrix.sum(1).clip(1)).tolist(),confusion=matrix.tolist(),
            good_to_over=float(matrix[0,2]/matrix[0].sum()),
            defect_accept=float(matrix[1:,0].sum()/matrix[1:].sum()),
            good_flag=float(matrix[0,1:].sum()/matrix[0].sum()))
    return result

def predictions(rows,z):
    return [dict(image_id=r['image_id'],pattern=r['pattern'],label=r['extrusion_class'],predicted=LABELS[v.argmax()],
                 **dict(zip(LABELS,map(float,v)))) for r,v in zip(rows,z,strict=True)]

def order(fit,seed):
    rng=random.Random(seed)
    updates=CFG['updates']
    size=CFG['batch_size']
    ids=[]
    while len(ids)<updates*size:
        cycle=list(range(len(fit)))
        rng.shuffle(cycle)
        ids.extend(cycle)
    ix=np.array(ids[:updates*size]).reshape(updates,size)
    sha=hashlib.sha256('\n'.join(','.join(fit[i]['image_id'] for i in draw) for draw in ix).encode()).hexdigest()
    return ix,sha

def smoke(names=MODEL_NAMES, file='smoke_audit'):
    runtime()
    x=torch.randint(0,256,(64,224,224,3),dtype=torch.uint8,device=DEVICE)
    properties={}
    signatures=[]
    for name in names:
        model=Classifier(name,51).to(DEVICE,memory_format=torch.channels_last)
        signatures.append(hashlib.sha256(model.stem[0].weight.detach().cpu().numpy().tobytes()).hexdigest())
        if isinstance(model.head,SpatialHead):
            h=model.head
            feature=torch.arange(196,device=DEVICE).reshape(1,1,14,14).float()
            tokens=h.tokenize(feature)
            assert tokens.shape==(1,h.g*h.g,1) and torch.all(tokens[0,1:,0]>tokens[0,:-1,0])
            if h.attention:
                _,scores=h.mix(torch.zeros(1,h.g*h.g,128,device=DEVICE),torch.zeros(1,h.g*h.g,128,device=DEVICE),
                          torch.zeros(1,h.g*h.g,128,device=DEVICE),average_attn_weights=False)
                assert scores.shape==(1,4,h.g*h.g,h.g*h.g)
            else:
                base=torch.zeros(1,h.g*h.g,128,device=DEVICE)
                pert=base.clone()
                pert[0,0,0]=1
                with torch.no_grad(): assert (h.mix(pert)[0,1:]-h.mix(base)[0,1:]).abs().sum()>0
        torch.cuda.reset_peak_memory_stats()
        opt=torch.optim.Adam(model.parameters(),lr=CFG['learning_rate'],fused=True)
        start=time.perf_counter()
        for step in range(8):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE,dtype=torch.bfloat16):
                z=model(normalized(x))
                loss=F.cross_entropy(z,torch.arange(64,device=DEVICE)%3)
            loss.backward()
            assert z.shape==(64,3) and torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert model.stem[0].weight.grad.abs().sum()>0
            opt.step()
        torch.cuda.synchronize()
        elapsed=(time.perf_counter()-start)/8
        expected=logits(model,x[:4])
        temp=R/'checkpoints/smoke_roundtrip.pt'
        save(temp,{'state':model.state_dict()})
        model.load_state_dict(torch.load(temp,weights_only=True,map_location=DEVICE)['state'])
        assert np.array_equal(expected,logits(model,x[:4]))
        temp.unlink()
        h=model.head
        mac=(256 if name=='M01' else 512)*3
        if isinstance(h,SpatialHead):
            n=h.g*h.g
            mac=n*(256*128+2*128*256)+(4*n*128*128+2*n*n*128 if h.attention else
                (2*n*128*128+2*n*128*h.mix.channel[0].out_features+2*h.g*n*128))+128*3
            if name in ('F01','F02'):
                n=16
                mac+=n*(256*128+2*128*256)+(4*n*128*128+2*n*n*128 if h.attention else
                     (2*n*128*128+2*n*128*h.mix.channel[0].out_features+8*n*128))
        properties[name]=dict(parameters=sum(p.numel() for p in model.parameters()),head_parameters=sum(p.numel() for p in h.parameters()),
            mixer_parameters=sum(p.numel() for p in h.mix.parameters()) if isinstance(h,SpatialHead) else 0,
            grid=h.g if isinstance(h,SpatialHead) else 0,feature_tensor=[64,256,14,14],head_macs=mac,
            peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,smoke_seconds_per_step=elapsed)
        print(name,properties[name],flush=True)
    assert len(set(signatures))==1
    fit=[r for r in table(ROSTER) if r['training_subset_seed']=='82001'][:2000]
    assert np.array_equal(order(fit,51)[0],order(fit,51)[0])
    assert all(abs(properties[a]['mixer_parameters']-properties[b]['mixer_parameters'])<200
               for a,b in [('M02','M04'),('M03','M05'),('F01','F02')] if a in properties)
    dump(R/'results'/f'{file}.json',properties)

def train(name,pool,budget,seed,fit,images,valid,xvalid):
    tag=f'{name}_{pool}_{budget}_{seed}'
    path=R/'results'/f'{tag}.json'
    if path.exists():
        assert (R/'checkpoints'/f'{tag}.pt').exists()
        return
    order_ix,sha=order(fit,seed)
    indices=torch.from_numpy(order_ix).to(DEVICE)
    labels=torch.tensor([LABELS.index(r['extrusion_class']) for r in fit],device=DEVICE)
    model=Classifier(name,seed).to(DEVICE,memory_format=torch.channels_last)
    optim=torch.optim.Adam(model.parameters(),lr=CFG['learning_rate'],fused=True)
    history=[]
    torch.cuda.reset_peak_memory_stats()
    train_losses=[]
    started=time.perf_counter()
    model.train()
    for step,ix in enumerate(indices,1):
        optim.zero_grad(set_to_none=True)
        with torch.autocast(DEVICE,dtype=torch.bfloat16):
            output=model(normalized(images[ix]))
            loss=F.cross_entropy(output,labels[ix])
        loss.backward()
        optim.step()
        train_losses.append(loss.detach())
        if step in CFG['validation_updates']:
            loss_mean=float(torch.stack(train_losses).mean())
            assert math.isfinite(loss_mean),tag
            train_losses=[]
            val=logits(model,xvalid)
            score=metrics(valid,val)
            history.append(dict(step=step,loss=loss_mean,validation=score))
            model.train()
            print(tag,step,round(score['all']['f1'],4),round(score['infill']['f1'],4),flush=True)
    csvwrite(R/'results'/f'{tag}_validation.csv',predictions(valid,val))
    save(R/'checkpoints'/f'{tag}.pt',dict(state=model.state_dict(),seed=seed,step=step,sampling_sha256=sha))
    dump(path,dict(name=name,pool=pool,budget=budget,seed=seed,sampling_sha256=sha,
                   history=history,peak_gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                   seconds=time.perf_counter()-started))
    print('complete',tag,round(time.perf_counter()-started,2),flush=True)

def run(stage):
    frozen=json.loads((R/'manifests/frozen_inputs.json').read_text())
    assert digest(ROSTER)==frozen['roster_sha256'] and digest(R/'FROZEN_EXPERIMENT_PROTOCOL.md')==frozen['protocol_sha256']
    assert digest(R/'configs/experiment.json')==frozen['config_sha256']
    runtime()
    roster=table(ROSTER)
    valid=[r for r in roster if r['partition']=='validation']
    xvalid=read_pixels(valid)
    if stage=='primary':
        jobs=[(82001,2000,MODEL_NAMES,[51,52,53])]
    elif stage=='fusion':
        assert json.loads((R/'configs/selection.json').read_text())['fusion_gate']
        jobs=[(82001,2000,('F01','F02'),[51,52,53])]
    else:
        select=json.loads((R/'configs/selection.json').read_text())
        jobs=[(pool,n,select['selected_models'],[51,52]) for n in (500,2000,4000,1000)
              for pool in (82001,82002,82003)]
    for pool,budget,names,seeds in jobs:
        fit=sorted((r for r in roster if r['training_subset_seed']==str(pool)),key=lambda r:int(r['rank']))[:budget]
        assert len(fit)==budget and sum(r['domain']=='real' for r in fit)==budget//2
        images=read_pixels(fit)
        for seed in seeds:
            for name in names:
                train(name,pool,budget,seed,fit,images,valid,xvalid)
        del images

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','smoke','primary','efficiency','fusion-smoke','fusion'])
    a=p.parse_args().stage
    {'prepare':prepare,'smoke':smoke,'fusion-smoke':lambda:smoke(('F01','F02'),'fusion_smoke_audit')}.get(a,lambda:run(a))()
