"""Create validation-only selection and seal all evaluation inputs and analysis."""
import json
import shutil
from train import R,W,CFG,digest,dump

def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def select():
    records={}
    for name in CFG['models']:
        records[name]=[load(R/'results'/f'{name}_82001_2000_{s}.json')['history'][-1]['validation']
                       for s in CFG['primary_seed']]
    def avg(name,cohort):
        return sum(r[cohort]['f1'] for r in records[name])/len(records[name])
    selected=max(('M02','M03'),key=lambda name:(avg(name,'infill'),avg(name,'all'),name=='M02'))
    static={'M02':'M04','M03':'M05'}[selected]
    diffs=[{k:b[k]['f1']-a[k]['f1'] for k in ('line','infill','all')} for a,b in zip(records['M02'],records['M03'])]
    fusion=any(sum(d['infill']*sign>=.01 and d['line']*sign<=-.01 for d in diffs)>=2 for sign in (1,-1))
    result=dict(attention=selected,static=static,selected_models=[selected,static,'R18'],
                fusion_gate=fusion,validation_grid_deltas=diffs,validation={n:{k:avg(n,k) for k in ('all','line','infill')} for n in records})
    existing=R/'configs/selection.json'
    if existing.exists():
        assert load(existing)==result
    else:
        dump(existing,result)
    print(json.dumps(result,indent=2))

def seal():
    choice=load(R/'configs/selection.json')
    models=choice['selected_models']
    jobs={(n,82001,2000,s) for n in CFG['models'] for s in CFG['primary_seed']}
    jobs.update((n,p,b,s) for n in models for p in CFG['efficiency_subsets']
                for b in CFG['efficiency_budgets'] for s in CFG['efficiency_seeds'])
    if choice['fusion_gate']:
        jobs.update((n,82001,2000,s) for n in ('F01','F02') for s in CFG['primary_seed'])
    entries={}
    sampling={}
    for name,pool,budget,seed in sorted(jobs):
        tag=f'{name}_{pool}_{budget}_{seed}'
        path=R/'results'/f'{tag}.json'
        result=load(path)
        assert result['history'][-1]['step']==CFG['updates']
        sig=result['sampling_sha256']
        key=(pool,budget,seed)
        assert sampling.setdefault(key,sig)==sig
        entries[tag]=dict(checkpoint=digest(R/'checkpoints'/f'{tag}.pt'),record=digest(path))
    scripts=['train.py','models.py','lock.py','evaluation.py','analysis.py','diagnostics.py']
    sim_sources={'simulation_roster.json':W/'research_phase5/manifests/independent_synthetic.json',
                 'simulation_measurements.json':W/'research_phase5/results/zoom_ratio_check.json'}
    for name,source in sim_sources.items():
        shutil.copyfile(source,R/'manifests'/name)
    seal_obj=dict(checkpoints=entries,config=digest(R/'configs/experiment.json'),
                  selection=digest(R/'configs/selection.json'),roster=digest(R/'manifests/frozen_roster.csv'),
                  protocol=digest(R/'FROZEN_EXPERIMENT_PROTOCOL.md'),
                  simulation_sources={n:digest(R/'manifests'/n) for n in sim_sources},
                  scripts={x:digest(R/'scripts'/x) for x in scripts},
                  analysis_note='All endpoint, mask, temperature, cutoff and bootstrap procedures frozen before evaluation inference')
    existing=R/'manifests/evaluation_lock.json'
    if existing.exists(): assert load(existing)==seal_obj
    else: dump(existing,seal_obj)
    print('Locked evaluation with',len(entries),'checkpoint hashes')

if __name__=='__main__':
    import sys
    {'select':select,'seal':seal}[sys.argv[1]]()
