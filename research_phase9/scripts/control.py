"""Validation-only scope decisions and checkpoint sealing for Phase 9."""
import time, math
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from common import *
from adaptive import archived

def estimates():
    p=load(R/'results/compute_pilot.json')
    n=load(R/'results/eligibility.json')['eligible']
    stages={str(x):[360,720,1440] if x==4000 else CFG['stages'][str(x)] for x in CFG['budgets']}
    stages['full']=[1440,2880,math.ceil(n/64)]
    estimates={}
    for b,steps in stages.items():
        counts=n if b=='full' else int(b)
        estimates[b]=dict(images=counts,steps=steps,cached_bytes=counts*224*224*3,
             read_sha_decode_seconds=counts/p['jpeg_sha_images_per_s'],
             gpu_h_by_architecture_3seeds={a:steps[-1]*p['pilot'][a]['seconds_step']*3/3600 for a in MODELS})
    estimates['source']=dict(steps=720,fits=40,gpu_hours_total=sum(p['pilot'][a]['seconds_step']*720*20/3600 for a in ('R18','Swin')))
    dump(R/'results/estimates.json',estimates)
    print(estimates,flush=True)

def gate(n):
    report={}
    for a in MODELS:
        report[a]=[]
        for s in CFG['seeds']:
            d=load(R/'results'/f'{a}_scale_{n}_{s}.json')
            val=next(z['validation'] for z in d['history'] if z['step']==d['selection'])
            report[a].append(val['all']['f1'])
    best=max(('R18','Mobile'),key=lambda a:np.mean(report[a]))
    delta=np.array(report['Swin'])-report[best]
    value=dict(budget=n,validation=report,strong_cnn=best,delta=delta.tolist(),
               advance=bool(abs(delta.mean())>=.01 and max((delta>0).sum(),(delta<0).sum())>=2),
               rule='Continue if Swin differs from strongest CNN by at least one point mean on validation, with the same direction on two paired seeds. This includes robust losses.')
    dump(R/'configs'/f'gate_{n}.json',value)
    print(value,flush=True)

def seal():
    entries={};groups={}
    result_set=sorted(p for p in (R/'results').glob('*.json') if '_scale_' in p.name or '_source_' in p.name)
    caps=[]
    if load(R/'results/eligibility.json')['archived_4k_retained']==4000:
        for a in ('R18','Swin'):
            for seed in (51,52):
                stem=f'{a}_{REC[a]}_82001_4000_{seed}'
                obj=load(P8/'results'/f'{stem}.json')
                for source in obj['history']:
                    j=source['step']
                    tag=f'{a}_scale_4000_{seed}_s{j}'
                    file=P8/'checkpoints'/f'{stem}_{j}.pt'
                    entries[tag]=dict(model=a,seed=seed,step=j,source=file.relative_to(W).as_posix(),sha256=sha(file))
                groups[f'{a}_scale_4000_{seed}']=dict(model=a,seed=seed,budget=4000,
                        selection=max(obj['history'],key=lambda h:(h['validation']['all']['f1'],
                        h['validation']['infill']['f1'],-h['step']))['step'],seconds=obj['seconds'],
                        peak_mib=obj['peak_mib'],history=obj['history'],archive=True)
    pairing={}
    for path in result_set:
        stem=path.stem
        a,what,*fields=stem.split('_')
        item=load(path)
        pair=tuple([what,*fields])
        assert pairing.setdefault(pair,item['order_hash'])==item['order_hash']
        big=int(fields[0]) if what=='scale' and fields[0]!='full' else item['count']
        groups[stem]=dict(model=a,seed=item['seed'],budget=big,selection=item['selection'],
                seconds=item['seconds'],peak_mib=item['peak_mib'],history=item['history'],archive=False)
        if what=='scale':caps.append(big)
        for v in item['history']:
            j=v['step']
            if what=='source' and j!=720:continue
            tag=f'{stem}_s{j}'
            file=R/'checkpoints'/f'{tag}.pt'
            entries[tag]=dict(model=a,seed=item['seed'],step=j,source=file.relative_to(W).as_posix(),sha256=sha(file))
    complete=sorted(n for n in set(caps) if all(f'{a}_scale_{n}_{s}' in groups for a in MODELS for s in CFG['seeds']))
    largest=max(complete)
    diagnostic={f'{a}_scale_{n}_{s}_s{groups[f"{a}_scale_{n}_{s}"]["selection"]}'
                for a in MODELS for n in {10000,largest} for s in CFG['seeds'] if f'{a}_scale_{n}_{s}' in groups}
    frozen_scripts={name:sha(R/'scripts'/name) for name in ('control.py','analysis.py','metrics_local.py')}
    out=dict(entries=entries,runs=groups,diagnostics=sorted(diagnostic),largest_complete=largest,
       frozen_roster=sha(P8/'configs/roster.csv'),protocol=sha(R/'configs/protocol.json'),
       analysis_files=frozen_scripts,analysis_protocol=sha(R/'FROZEN_PROTOCOL.md'),
       evaluation_export=sha(R/'manifests/evaluation.csv'),
       validation_export=sha(R/'manifests/validation.csv'),calibration_export=sha(R/'manifests/calibration.csv'),
       official_test_used=False,source_closed=True)
    dump(R/'configs'/'evaluation_lock.json',out)
    print('Sealed',len(entries),'checkpoints before Phase 9 inference',flush=True)

def predict():
    lock=load(R/'configs/evaluation_lock.json')
    assert sha(P8/'configs/roster.csv')==lock['frozen_roster'] and sha(R/'configs/protocol.json')==lock['protocol']
    assert sha(R/'FROZEN_PROTOCOL.md')==lock['analysis_protocol']
    assert sha(R/'manifests/evaluation.csv')==lock['evaluation_export']
    assert sha(R/'manifests/calibration.csv')==lock['calibration_export']
    assert sha(R/'manifests/validation.csv')==lock['validation_export']
    assert all(sha(R/'scripts'/n)==h for n,h in lock['analysis_files'].items())
    prior.runtime()
    rr={k:cohort(k) for k in ('evaluation','calibration')}
    assert len(rr['evaluation'])==2000 and len(rr['calibration'])==600
    x={k:prior.read_pixels(v) for k,v in rr.items()}
    sim=load(P8/'configs/simulation_roster.json')
    aa=[]
    for r in sim:
        with Image.open(W/'research_phase5'/r['image_path']) as image:
            aa.append(np.asarray(image.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)))
    x['simulation']=torch.from_numpy(np.stack(aa)).to('cuda')
    rr['simulation']=[dict(image_id=r['image_id'],pattern=r['pattern'],extrusion_class=r['nominal_class']) for r in sim]
    for tag,item in lock['entries'].items():
        model_path=W/item['source']
        assert sha(model_path)==item['sha256']
        group=['evaluation','calibration','simulation'] if tag in lock['diagnostics'] else ['evaluation']
        if all((R/'results'/f'{tag}_{k}.csv').exists() for k in group):continue
        m=model(item['model'],item['seed']).to('cuda',memory_format=torch.channels_last)
        m.load_state_dict(torch.load(model_path,map_location='cpu',weights_only=True)['state'])
        for k in group:
            z=prior.logits(m,x[k],batch=64)
            p=R/'results'/f'{tag}_{k}.csv'
            tmp=p.with_suffix('.writing')
            csv_out(tmp,prior.predictions(rr[k],z))
            tmp.replace(p)
        print(tag,flush=True)

if __name__=='__main__':
    import sys
    command=sys.argv[1]
    if command=='gate':gate(int(sys.argv[2]))
    else:{'estimate':estimates,'seal':seal,'predict':predict}[command]()
