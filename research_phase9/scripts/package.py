"""Validate output coverage and create lightweight Phase 9 archive."""
from collections import Counter
import zipfile
from analysis import R,j,csv_read

DOCS=('PHASE9_PROGRESS','MASTER_PHASE9_REPORT','FULL_DATASET_ELIGIBILITY_AUDIT','COMPUTE_FEASIBILITY_REPORT',
 'ARCHITECTURE_SCALING_RESULTS','REAL_SYNTHETIC_DATA_EFFICIENCY','CONVERGENCE_AND_COMPUTATIONAL_COST',
 'ADAPTIVE_INFERENCE_RESULTS','ACCURACY_LATENCY_PARETO_ANALYSIS','RELIABILITY_AND_CALIBRATION','ROBUSTNESS_RESULTS',
 'RESEARCH_NOVELTY_ASSESSMENT','FINAL_METHODOLOGY_CANDIDATES','EXECUTIVE_SUMMARY_FOR_CHATGPT','FROZEN_PROTOCOL')

def main():
    docs={R/f'{n}.md' for n in DOCS}
    assert all(p.stat().st_size for p in docs)
    lock=j('configs/evaluation_lock.json');main=j('results/study.json')
    assert not lock['official_test_used']
    assert set(('4000','10000','25000'))<=set(main['scaling'])
    assert sum('_source_' in name for name in lock['runs'])==40
    ids=[r['image_id'] for r in csv_read('manifests/evaluation.csv')]
    assert len(ids)==len(set(ids))==2000
    protected=ids+[r['image_id'] for q in ('validation','calibration') for r in csv_read(f'manifests/{q}.csv')]
    assert len(protected)==len(set(protected))==3200
    for t in lock['entries']:
        assert [r['image_id'] for r in csv_read(f'results/{t}_evaluation.csv')]==ids
    sizes=j('results/eligibility.json')
    assert sizes['counts']['official_train']==488316
    full=csv_read('manifests/full_eligible_ids.csv.gz')
    assert len(full)==len({r['image_id'] for r in full})==sizes['eligible']
    nested=csv_read('manifests/nested_balanced.csv.gz')
    assert len(nested)==len({r['image_id'] for r in nested})==100000
    assert {r['image_id'] for r in nested} <= {r['image_id'] for r in full}
    assert not set(protected)&{r['image_id'] for r in full}
    for n in (4000,10000,25000,50000,100000):
        strata=Counter((r['domain'],r['pattern'],r['extrusion_class']) for r in nested[:n])
        assert len(strata)==12 and max(strata.values())-min(strata.values())<=1
    f=docs|{R/'manifests/full_eligible_ids.csv.gz',R/'manifests/nested_balanced.csv.gz',R/'manifests/source_design.csv.gz',
            R/'manifests/evaluation.csv',R/'manifests/validation.csv',R/'manifests/calibration.csv'}
    for pat in ('scripts/*.py','scripts/*.ps1','scripts/*.md','configs/*.json','results/*.json','results/*.csv','results/*.gz',
                'figures/*.png','logs/*.log'):
        f.update(R.glob(pat))
    out=R/'research_phase9_share.zip'
    tmp=out.with_suffix('.assembling')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(f):
            z.write(path,'research_phase9/'+path.relative_to(R).as_posix())
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist())==len(f)
        assert not any('/cache/' in p or '/checkpoints/' in p or p.endswith(('.pt','.npy','.jpg','.pth')) for p in z.namelist())
    tmp.replace(out)
    print(f'Verified {len(docs)} reports, {len(lock["entries"])} checkpoints, and {len(full):,} eligible IDs.')
    print(f'{out.name} has {len(f)} entries and {out.stat().st_size:,} bytes.')
if __name__=='__main__':main()
