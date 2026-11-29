"""Materialize a train-release-only feasibility roster. No model or test images are used."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import numpy as np

R=Path(__file__).resolve().parents[1]
W=R.parent
A=W/'research_audit/manifests'
ROOT=W/'research_audit/raw_data/extracted'
SEEDS=(82001,82002,82003)
BUDGETS=(500,1000,2000,4000)
FIELDS=('image_id','relative_path','domain','pattern','extrusion_class','sha256','decoded_sha256','dhash','printing_run_id')
CLASSES=('good','under','over')

def rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)

def write(path, data):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,list(data[0]))
        out.writeheader()
        out.writerows(data)

def quotas(domain, size):
    """Interleave classes while keeping pattern totals equal."""
    for p,pattern in enumerate(('line','infill')):
        for i in range(size//2):
            yield domain,pattern,CLASSES[(i+p)%3]

def main():
    history=[r for r in rows(A/'baseline_sample/image_manifest.csv') if r['split']=='train']
    history+=list(rows(W/'research_trials/manifests/official_development.csv'))
    history+=list(rows(W/'research_phase5/manifests/frozen_real_risk.csv'))
    hist_ids={r['image_id'] for r in history}
    hist_raw={r['sha256'] for r in history}
    hist_pixels={r['decoded_sha256'] for r in history}
    hist_hash={int(r['dhash'],16) for r in history if r['dhash']}
    exclusions={r['image_id'] for r in rows(A/'duplicate_groups.csv') if r['split']=='train'}
    pools=defaultdict(list)
    train_count=0
    for r in rows(A/'image_manifest.csv'):
        if r['split']!='train' or r['status']!='readable':continue
        train_count+=1
        if (r['image_id'] in hist_ids or r['image_id'] in exclusions or r['sha256'] in hist_raw
            or r['decoded_sha256'] in hist_pixels or not r['dhash'] or (r['width'],r['height'],r['channels'])!=('224','224','3')):
            continue
        pools[r['domain'],r['pattern'],r['extrusion_class']].append({k:r[k] for k in FIELDS})
    inventory=[dict(domain=k[0],pattern=k[1],extrusion_class=k[2],eligible_before_dhash=len(v))
               for k,v in sorted(pools.items())]
    write(R/'results/eligible_strata.csv',inventory)
    hashes=np.empty(len(hist_hash)+15200,dtype=np.uint64)
    hashes[:len(hist_hash)]=sorted(hist_hash)
    used=len(hist_hash)
    selected=[]
    removed=Counter()
    for bucket,seed,size in [('evaluation',81800,2000),('validation',81800,600),('calibration',81800,600),
                             *[('fit',s,4000) for s in SEEDS]]:
        rng=random.Random(seed+{'evaluation':0,'validation':1,'calibration':2,'fit':0}[bucket])
        for v in pools.values():
            rng.shuffle(v)
        by_cell=Counter()
        request=list(quotas('real',size)) if bucket!='fit' else [
             k for pair in zip(quotas('real',size//2),quotas('synthetic',size//2),strict=True) for k in pair]
        # Interleave line and infill within each domain so every budget is balanced.
        if bucket=='fit':
            midpoint=len(request)//2
            request=[k for pair in zip(request[:midpoint],request[midpoint:],strict=True) for k in pair]
        for rank,key in enumerate(request,1):
            while True:
                r=pools[key].pop()
                h=np.uint64(int(r['dhash'],16))
                if np.any(np.bitwise_count(hashes[:used]^h)<=3):
                    removed[bucket,seed]+=1
                    continue
                break
            hashes[used]=h
            used+=1
            by_cell[key]+=1
            selected.append(dict(partition=bucket,training_subset_seed=seed if bucket=='fit' else '',
                                 rank=rank,**r))
    assert len(selected)==15200 and len({r['image_id'] for r in selected})==15200
    for fld in ('sha256','decoded_sha256','dhash'):
        assert len({r[fld] for r in selected})==len(selected)
    assert all(r['printing_run_id']=='unknown' for r in selected)
    counts=[]
    for seed in SEEDS:
        fit=[r for r in selected if r['training_subset_seed']==seed]
        for n in BUDGETS:
            subset=fit[:n]
            group=Counter((r['domain'],r['pattern'],r['extrusion_class']) for r in subset)
            assert all(sum(v for (d,p,c),v in group.items() if (d,p)==key)==n//4
                       for key in {(d,p) for d,p,c in group})
            assert max(group.values())-min(group.values())<=1
            counts.extend(dict(partition=f'fit_{n}',training_subset_seed=seed,domain=d,pattern=p,label=c,n=v)
                          for (d,p,c),v in sorted(group.items()))
    for part in ('validation','calibration','evaluation'):
        group=Counter((r['domain'],r['pattern'],r['extrusion_class']) for r in selected if r['partition']==part)
        counts.extend(dict(partition=part,training_subset_seed='',domain=d,pattern=p,label=c,n=v)
                      for (d,p,c),v in sorted(group.items()))
    assert all('/train/' in r['relative_path'] for r in selected)
    for r in selected:
        with (ROOT/r['relative_path']).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==r['sha256']
    write(R/'manifests/provisional_cohorts.csv',selected)
    write(R/'results/cohort_counts.csv',counts)
    metadata=dict(train_readable_rows=train_count,historical_rows=len(history),historical_distinct_dhash=len(hist_hash),
                  train_exact_group_ids=len(exclusions),selected=len(selected),
                  near_duplicate_rejections={f'{k}-{s}':v for (k,s),v in removed.items()},
                  reserved_test_images_opened=0,training_runs=0)
    (R/'results/feasibility.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))

if __name__=='__main__':
    main()
