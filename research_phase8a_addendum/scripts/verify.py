"""Independently verify roster separation and summarize stricter hash sensitivities."""
import json
from itertools import combinations
import numpy as np
from feasibility import R, W, A, SEEDS, rows, write

def distances(a,b,self_comparison=False):
    best=np.full(len(a),65,dtype=np.uint8)
    for i in range(0,len(a),128):
        v=np.bitwise_count(a[i:i+128,None]^b[None,:])
        if self_comparison:
            j=np.arange(len(v))
            v[j,i+j]=65
        best[i:i+len(v)]=v.min(1)
    return best

def main():
    roster=list(rows(R/'manifests/provisional_cohorts.csv'))
    groups={name:[r for r in roster if r['partition']==name] for name in ('evaluation','validation','calibration')}
    groups.update({f'fit_{s}':[r for r in roster if r['training_subset_seed']==str(s)] for s in SEEDS})
    groups['historical']=[r for r in rows(A/'baseline_sample/image_manifest.csv') if r['split']=='train']
    groups['historical']+=list(rows(W/'research_trials/manifests/official_development.csv'))
    groups['historical']+=list(rows(W/'research_phase5/manifests/frozen_real_risk.csv'))
    assert [len(groups[k]) for k in ('evaluation','validation','calibration')]==[2000,600,600]
    assert all(r['domain']=='real' for k in ('evaluation','validation','calibration') for r in groups[k])
    hashes={k:np.array([int(r['dhash'],16) for r in rr],np.uint64) for k,rr in groups.items()}
    report=[]
    def check(a,b):
        for field in ('image_id','sha256','decoded_sha256'):
            if a!=b:
                assert not ({r[field] for r in groups[a]}&{r[field] for r in groups[b]})
        near=distances(hashes[a],hashes[b],a==b)
        assert near.min()>3,(a,b)
        return dict(from_partition=a,to_partition=b,from_n=len(near),min_dhash_distance=int(near.min()),
                    from_images_with_any_neighbor_le4=int((near<=4).sum()),
                    from_images_with_any_neighbor_le6=int((near<=6).sum()))
    for a,b in combinations(groups,2):
        report.append(check(a,b))
    for a in groups:
        if a!='historical': report.append(check(a,a))
    for seed in SEEDS:
        full=f'fit_{seed}'
        part=f'fit_2000_{seed}'
        groups[part]=groups[full][:2000]
        hashes[part]=hashes[full][:2000]
        report.append(check('evaluation',part))
    write(R/'results/overlap_sensitivity.csv',report)
    print(f'Verified all {len(report)} partition comparisons.')
    for r in report:
        if r['from_partition']=='evaluation':print(r)

if __name__=='__main__':
    main()
