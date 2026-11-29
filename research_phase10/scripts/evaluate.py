"""Seal all model/cohort choices before scoring released development data."""
from pathlib import Path
import shutil
from PIL import Image
from full import R10,W,P9,C,t,np,torch,prior

def seal():
    old=t.load(P9/'configs/evaluation_lock.json')
    entries={}; trainings={}; selected={}; source={}
    for budget in ('10000','50000','100000','full'):
        selected[budget]={}
        for seed in C['paired_seeds']:
            for a in t.MODELS:
                tag=f'{a}_full_{seed}' if budget=='full' else f'{a}_scale_{budget}_{seed}'
                rec=t.load(R10/'results'/f'{tag}.json') if budget=='full' else old['runs'][tag]
                trainings[tag]=rec
                for v in rec['history']:
                    step=v['step'];name=f'{tag}_s{step}'
                    if budget=='full':
                        p=R10/'checkpoints'/f'{name}.pt'
                        src=dict(source=p.relative_to(W).as_posix(),sha256=t.sha(p))
                    else:
                        src=old['entries'][name]
                        if step!=rec['selection'] and not (budget in ('50000','100000') and step==2160):
                            continue
                    cohorts=['evaluation']
                    if step==rec['selection']:
                        selected[budget][f'{a}_{seed}']=name
                        cohorts.append('calibration')
                        if budget in ('100000','full'):cohorts.append('simulation')
                    entries[name]=dict(model=a,seed=seed,budget=budget,cohorts=cohorts,**{
                        k:src[k] for k in ('source','sha256')})
    for b in ('real_50000','real_100000','matchedmix_100000','fullreal'):
        for a in C['real_only_models']:
            for seed in C['paired_seeds']:
                name=f'{a}_{b}_{seed}'
                r=t.load(R10/'results'/f'{name}.json')
                trainings[name]=r
                steps=C['full_real_updates'] if b=='fullreal' else [2160,r['selection']]
                source[name]=dict(selected=f'{name}_s{r["selection"]}',matched=f'{name}_s{2880 if b=="fullreal" else 2160}')
                for step in sorted(set(steps)):
                    p=R10/'checkpoints'/f'{name}_s{step}.pt'
                    entries[p.stem]=dict(model=a,seed=seed,budget=b,cohorts=['evaluation'],
                        source=p.relative_to(W).as_posix(),sha256=t.sha(p))
    fullvals={a:trainings[f'{a}_full_51'] for a in t.MODELS}
    def value(a):
        rec=fullvals[a]
        s=next(r['validation'] for r in rec['history'] if r['step']==rec['selection'])
        return (s['all']['f1'],s['infill']['f1'],-t.MODELS.index(a))
    cmp=max(t.MODELS,key=value)
    coverage={};real_coverage={}
    for seed in C['paired_seeds']:
        order=t.load(R10/'manifests'/f'full_order_{seed}.json')
        assert order['unique']==480725 and order['wrap_repeats']==43
        assert all(trainings[f'{a}_full_{seed}']['order_hash']==order['hash'] for a in t.MODELS)
        coverage[str(seed)]=order
        real_order=t.load(R10/'manifests'/f'full_real_order_{seed}.json')
        assert real_order['unique']==C['full_real_count'] and real_order['wrap_repeats']==17
        assert all(trainings[f'{a}_fullreal_{seed}']['order_hash']==real_order['hash'] for a in C['real_only_models'])
        real_coverage[str(seed)]=real_order
    out=dict(entries=entries,trainings=trainings,selected=selected,source=source,paired_coverage=coverage,
       paired_real_coverage=real_coverage,primary_comparator=cmp,
       protocol=t.sha(R10/'FROZEN_PROTOCOL.md'),config=t.sha(R10/'configs/protocol.json'),
       cohorts={v:t.sha(R10/'manifests'/f'{v}.csv') for v in ('validation','calibration','evaluation')},
       simulation=t.sha(R10/'configs/simulation_roster.json'),
       frozen_code={p.name:t.sha(p) for p in (R10/'scripts').glob('*.py') if p.name not in ('reports.py','package.py')},
       official_test_used=False)
    p=R10/'configs/lock.json'
    if p.exists():assert t.load(p)==out
    else:t.dump(p,out)
    print('Sealed',len(entries),'unique checkpoints. Primary comparator:',cmp,flush=True)

def read_lock(verify=False):
    lock=t.load(R10/'configs/lock.json')
    assert t.sha(R10/'FROZEN_PROTOCOL.md')==lock['protocol']
    if verify:
        assert t.sha(R10/'configs/protocol.json')==lock['config']
        assert all(t.sha(R10/'scripts'/k)==v for k,v in lock['frozen_code'].items())
        assert all(t.sha(R10/'manifests'/f'{k}.csv')==v for k,v in lock['cohorts'].items())
    return lock

def run():
    lock=read_lock(True)
    prior.runtime()
    rows={k:t.rows(R10/'manifests'/f'{k}.csv') for k in ('evaluation','calibration')}
    assert all('/train/' in r['relative_path'] for v in rows.values() for r in v)
    pix={k:prior.read_pixels(v) for k,v in rows.items()}
    p=R10/'configs/simulation_roster.json'
    assert t.sha(p)==lock['simulation']
    sim=t.load(p)
    arr=[]
    for r in sim:
        with Image.open(W/'research_phase5'/r['image_path']) as im:
            arr.append(np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)))
    pix['simulation']=torch.from_numpy(np.stack(arr)).to('cuda')
    rows['simulation']=[dict(image_id=r['image_id'],pattern=r['pattern'],extrusion_class=r['nominal_class']) for r in sim]
    for tag,rec in lock['entries'].items():
        path=W/rec['source']
        assert t.sha(path)==rec['sha256']
        missing=[]
        for c in rec['cohorts']:
            dest=R10/'results'/f'{tag}_{c}.csv'
            if dest.exists():continue
            old=P9/'results'/dest.name
            if old.exists():shutil.copyfile(old,dest)
            else:missing.append(c)
        if missing:
            a,seed=rec['model'],rec['seed']
            m=t.model(a,seed).to('cuda',memory_format=torch.channels_last)
            m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])
            for c in missing:
                values=prior.logits(m,pix[c],batch=64)
                output=R10/'results'/f'{tag}_{c}.csv'
                pending=output.with_suffix('.pending')
                t.csv_out(pending,prior.predictions(rows[c],values))
                pending.replace(output)
        print(tag,missing,flush=True)

if __name__=='__main__':
    import sys
    {'seal':seal,'infer':run}[sys.argv[1]]()
