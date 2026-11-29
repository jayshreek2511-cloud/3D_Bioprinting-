"""Measure actual sequential batch-1 routing including decode/transfer and host decision."""
import time
from collections import defaultdict
import random
import numpy as np
import torch
from common import *
from adaptive import archived,uncertain

def main():
    prior.runtime()
    audit=load(R/'results/adaptive.json')
    models={}
    for a in MODELS:
        _,p=archived(a)
        m=model(a,51).to('cuda',memory_format=torch.channels_last).eval()
        m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state'])
        models[a]=m
    rr=cohort('evaluation')
    strata=defaultdict(list)
    for r in rr:strata[r['pattern'],r['extrusion_class']].append(r)
    rng=random.Random(90329)
    held=[r for pool in strata.values() for r in rng.sample(pool,20)]
    rng.shuffle(held)
    selected={a:b for a,b in audit['policies'].items() if b['type'] in ('standalone','ensemble','cascade','random')}
    archived_route=defaultdict(set)
    for r in rows(R/'results/routing_predictions.csv.gz'):
        if r['policy'] in selected and r['routed']=='1':archived_route[r['policy']].add(r['image_id'])
    records=[]
    def run(a,x):
        return torch.softmax(models[a](x).float()/audit['temperature'][a],dim=1).cpu().numpy()[0]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        x=prior.normalized(prior.read_pixels(held[:1]))
        for _ in range(10):
            for a in MODELS:run(a,x)
        for r in held:
            names=list(selected)
            rng.shuffle(names)
            for name in names:
                spec=selected[name]; kind=spec['type']; a=spec['base']
                start=time.perf_counter()
                x=prior.normalized(prior.read_pixels([r]))
                first=run(a,x)
                route=kind=='ensemble'
                if kind=='cascade':
                    route=bool(uncertain(first[None],spec['signal'])[0]>=spec['threshold'])
                if kind=='random':
                    route=r['image_id'] in archived_route[name]
                if route:
                    second=run('Swin',x)
                    pred=(first+second)/2 if kind=='ensemble' else second
                else:pred=first
                decision=int(pred.argmax())
                elapsed=(time.perf_counter()-start)*1000
                records.append(dict(policy=name,image_id=r['image_id'],routed=int(route),
                                    arch_routed=int(r['image_id'] in archived_route[name]),ms=elapsed,predicted=LABELS[decision]))
    csv_out(R/'results'/'latency_samples.csv',records)
    out={}
    for name in selected:
        a=[r for r in records if r['policy']==name]
        times=np.array([r['ms'] for r in a])
        out[name]=dict(n=len(times),mean_ms=float(times.mean()),median_ms=float(np.median(times)),
                    p95_ms=float(np.quantile(times,.95)),routing_agree=float(np.mean([r['routed']==r['arch_routed'] for r in a])),
                    actual_escalation=float(np.mean([r['routed'] for r in a])))
    dump(R/'results'/'latency.json',out)
    print('Timed actual sequential policies on stratified 120-image panel',flush=True)

if __name__=='__main__':main()
