"""Audit all official-train inventory rows and generate nested/controlled designs."""
import random
from collections import Counter,defaultdict
from common import *

def stratum(r):return r['domain'],r['pattern'],r['extrusion_class']

def main():
    manifest=A/'image_manifest.csv'
    roster=P8/'configs/roster.csv'
    assert sha(roster)==OLD['roster']
    old=rows(roster)
    prior_eval=[r for r in old if r['partition']!='fit']
    prior_eval+=rows(W/'research_phase5/manifests/frozen_real_risk.csv')
    prior_eval += [r for r in rows(W/'research_trials/manifests/official_development.csv') if r['partition']!='train']
    # Includes held original train-folder validation IDs reconstructed by Phase 1, if available.
    baseline=A/'baseline_sample/image_manifest.csv'
    legacy=[r for r in rows(baseline) if r['split']=='train']
    prior_eval+=legacy
    b={k:{r[k] for r in prior_eval if r.get(k)} for k in ('image_id','sha256','decoded_sha256')}
    exact={r['image_id'] for r in rows(A/'duplicate_groups.csv') if r['split']=='train'}
    fields=('image_id','relative_path','domain','pattern','extrusion_class','sha256','decoded_sha256','dhash')
    counter=Counter()
    eligible=[]
    with manifest.open(encoding='utf-8-sig',newline='') as stream:
        for r in csv.DictReader(stream):
            if r['split']!='train':continue
            counter['official_train']+=1
            if r['status']!='readable' or not r['decoded_sha256']:counter['unreadable']+=1;continue
            if any(r[k] in v for k,v in b.items()):counter['protected_exact']+=1;continue
            if r['image_id'] in exact:counter['known_exact_group']+=1;continue
            eligible.append({k:r[k] for k in fields})
    assert counter['official_train']==488316
    assert len({r['image_id'] for r in eligible})==len(eligible)
    assert all('/train/' in r['relative_path'] for r in eligible)
    audit={'counts':dict(counter),'eligible':len(eligible),'archive_manifest_sha256':sha(manifest),
           'protected_source_rows':len(prior_eval),'natural_strata':{'/'.join(k):v for k,v in sorted(Counter(map(stratum,eligible)).items())},
           'exact_policy':'Exclude every train ID marked by the prior release-level exact duplicate audit, including any cross-reserved groups',
           'unreadable_policy':'Use the full archived image decode audit; no test pixel access'}
    selected=sorted([r for r in old if r['training_subset_seed']=='82001'],key=lambda r:int(r['rank']))
    legal={r['image_id']:r for r in eligible}
    # The Phase 8C 4K reference may be preserved as a nested prefix only if it passes current exclusions.
    base=[legal[r['image_id']] for r in selected if r['image_id'] in legal]
    audit['archived_4k_retained']=len(base)
    used={r['image_id'] for r in base}
    by=defaultdict(list)
    for r in eligible:
        if r['image_id'] not in used:by[stratum(r)].append(r)
    rng=random.Random(CFG['roster_seed'])
    for k in sorted(by):rng.shuffle(by[k])
    current=Counter(map(stratum,base))
    ranked=list(base)
    for i in range(len(base),100000):
        k=min(by,key=lambda x:(current[x],x))
        ranked.append(by[k].pop())
        current[k]+=1
    csv_out(R/'manifests'/'nested_balanced.csv.gz',[dict(rank=i,**r) for i,r in enumerate(ranked,1)])
    csv_out(R/'manifests'/'full_eligible.csv.gz',[dict(rank=i,**r) for i,r in enumerate(eligible,1)])
    counts=[]
    for n in CFG['budgets']:
        part=ranked[:n]
        for (d,p,y),k in sorted(Counter(map(stratum,part)).items()):
            counts.append(dict(budget=n,domain=d,pattern=p,label=y,n=k))
    for (d,p,y),k in sorted(Counter(map(stratum,eligible)).items()):
        counts.append(dict(budget='full',domain=d,pattern=p,label=y,n=k))
    csv_out(R/'results'/'composition.csv',counts)
    # Independent disjoint image-master draws per source for the source-efficiency contrasts.
    source=[]
    for j in (0,1):
        for k in sorted(by):
            for i in range(1000):
                source.append(dict(draw=j+1,rank=i+1,**by[k].pop()))
    csv_out(R/'manifests'/'source_design.csv.gz',source)
    dump(R/'results'/'eligibility.json',audit)
    dump(R/'configs'/'inputs.json',dict(catalogue=sha(R/'manifests'/'full_eligible.csv.gz'),nested=sha(R/'manifests'/'nested_balanced.csv.gz'),
            source_design=sha(R/'manifests'/'source_design.csv.gz'),roster=sha(roster),protocol=sha(R/'configs'/'protocol.json'),
            phase8c_recipes={k:REC[k] for k in MODELS},official_test_used=False))
    print(audit,flush=True)
if __name__=='__main__':main()
