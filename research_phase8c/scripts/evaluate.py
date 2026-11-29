"""Seal validation choices, then export comparable development predictions."""
import shutil
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from architectures import R,W,P8,CFG,model,prior,LABELS,fingerprint
from run import best,load,from_run,load_rows,save_json

def seal():
    i=load(R/'configs/inputs.json')
    assert fingerprint(P8/'manifests/frozen_roster.csv')==i['roster']
    recipes=load(R/'configs/recipes.json')
    chosen=load(R/'configs/selection.json')
    primary={}
    chosen_steps={}
    for name,arm in recipes.items():
        for seed in CFG['seeds']:
            tag=f'{name}_{arm}_82001_2000_{seed}'
            r=from_run(name,82001,2000,seed,arm)
            chosen_steps[tag]=best(r)['step']
            primary[tag]=[*CFG['horizons'],best(r)['step']]
    efficient={}
    for a in chosen['efficiency']:
        for b in CFG['budgets']:
            for p in CFG['eff_subsets']:
                for s in CFG['eff_seeds']:
                    tag=f'{a}_{recipes[a]}_{p}_{b}_{s}'
                    rr=from_run(a,p,b,s,recipes[a])
                    efficient[tag]=[1440]
    union={k:sorted(set(primary.get(k,[])+efficient.get(k,[]))) for k in primary.keys()|efficient.keys()}
    roster=load_rows()
    subset_rows={p:[r for r in roster if r['training_subset_seed']==str(p)] for p in CFG['eff_subsets']}
    for t in union:
        a,arm,p,b,s=t.split('_')
        rec=from_run(a,int(p),int(b),int(s),arm)
        # Extension fingerprints the full order. Check the common 1,440 prefix independently.
        fit=subset_rows[int(p)][:int(b)]
        from run import schedule
        _,h=schedule(fit,int(s),2880 if rec['extended'] else 1440)
        assert h==rec['sampling_sha256']
    source_files={'roster.csv':P8/'manifests/frozen_roster.csv',
                  'simulation_roster.json':P8/'manifests/simulation_roster.json',
                  'simulation_measurements.json':P8/'manifests/simulation_measurements.json'}
    frozen=R/'configs'
    for name,path in source_files.items():shutil.copyfile(path,frozen/name)
    out=dict(primary=primary,efficiency=efficient,best=chosen_steps,
             diagnostics_models=list(dict.fromkeys(['R18','M02',*chosen['efficiency']])),
             files={f'{t}_{step}':fingerprint(R/'checkpoints'/f'{t}_{step}.pt') for t,steps in sorted(union.items()) for step in steps},
             roster=fingerprint(frozen/'roster.csv'),
             sim=fingerprint(frozen/'simulation_roster.json'),
             scripts={p.name:fingerprint(p) for p in (R/'scripts').glob('*.py') if p.name in
                      ('architectures.py','run.py','evaluate.py','analyze.py','metrics.py','benchmark.py')})
    path=frozen/'lock.json'
    if path.exists():assert load(path)==out
    else:save_json(path,out)
    print('Sealed checkpoints',len(out['files']),'diagnostic models',out['diagnostics_models'],flush=True)

def run():
    lock=load(R/'configs/lock.json')
    for name,sha in lock['scripts'].items():assert fingerprint(R/'scripts'/name)==sha
    assert fingerprint(R/'configs/roster.csv')==lock['roster']
    assert fingerprint(R/'configs/simulation_roster.json')==lock['sim']
    rr=prior.table(R/'configs/roster.csv')
    rows={k:[r for r in rr if r['partition']==k] for k in ('evaluation','calibration')}
    assert all('/train/' in r['relative_path'] and r['domain']=='real' for v in rows.values() for r in v)
    prior.runtime()
    pixels={k:prior.read_pixels(v) for k,v in rows.items()}
    sim=load(R/'configs/simulation_roster.json')
    img=[]
    for v in sim:
        with Image.open(W/'research_phase5'/v['image_path']) as im:
            img.append(np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)))
    pixels['simulation']=torch.from_numpy(np.stack(img)).to('cuda')
    rows['simulation']=[dict(image_id=v['image_id'],pattern=v['pattern'],extrusion_class=v['nominal_class']) for v in sim]
    for tag,sha in lock['files'].items():
        a,arm,p,b,s,u=tag.split('_')
        path=R/'checkpoints'/f'{tag}.pt'
        assert fingerprint(path)==sha
        m=model(a,int(s)).to('cuda',memory_format=torch.channels_last)
        state=torch.load(path,map_location='cpu',weights_only=True)
        m.load_state_dict(state['state'])
        cohorts=['evaluation']
        if a in lock['diagnostics_models'] and lock['best'].get(tag.rsplit('_',1)[0])==int(u):
            cohorts+=['calibration','simulation']
        for c in cohorts:
            dest=R/'results'/f'{tag}_{c}.csv'
            if dest.exists():continue
            z=prior.logits(m,pixels[c],batch=64)
            prior.csvwrite(dest,prior.predictions(rows[c],z))
        print(tag,flush=True)

if __name__=='__main__':
    import sys
    {'seal':seal,'infer':run}[sys.argv[1]]()
