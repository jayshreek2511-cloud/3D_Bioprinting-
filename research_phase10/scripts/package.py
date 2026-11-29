"""Validate complete Phase 10 diagnostics and package lightweight reproducible results."""
from pathlib import Path
import zipfile
from policies import R,load,rows

DOCS=('PHASE10_PROGRESS','MASTER_PHASE10_REPORT','FULL_DATASET_TRAINING_RESULTS','REAL_ONLY_TRAINING_RESULTS',
      'LARGE_DATA_CASCADE_RESULTS','ROUTING_AND_FUSION_ABLATIONS','NONINFERIORITY_ANALYSIS','RELIABILITY_AND_REFERRAL',
      'MEASURED_LATENCY_REPORT','ROBUSTNESS_AND_LEAKAGE_SENSITIVITY','RESEARCH_NOVELTY_VERIFICATION',
      'FINAL_METHODOLOGY_DECISION','RESERVED_TEST_EVALUATION_PROTOCOL','EXECUTIVE_SUMMARY_FOR_CHATGPT','FROZEN_PROTOCOL')

def main():
    docs={R/f'{a}.md' for a in DOCS}
    assert all(q.stat().st_size for q in docs)
    lock=load('configs/lock.json');study=load('results/study.json')
    assert not lock['official_test_used'] and len(lock['source'])==16
    assert all(r['unique']==480725 and r['wrap_repeats']==43 for r in lock['paired_coverage'].values())
    assert set(lock['selected'])=={'10000','50000','100000','full'}
    assert len(study['gates'])==7
    ids={k:[r['image_id'] for r in rows(f'manifests/{k}.csv')] for k in ('validation','calibration','evaluation')}
    assert len(ids['evaluation'])==2000 and len(ids['validation'])==len(ids['calibration'])==600
    assert len(set().union(*ids.values()))==3200
    fit=rows('manifests/full_eligible_ids.csv.gz')
    assert len(fit)==len({r['image_id'] for r in fit})==480725
    assert not set().union(*ids.values())&{r['image_id'] for r in fit}
    real=rows('manifests/full_real_ids.csv.gz')
    assert len(real)==len({r['image_id'] for r in real})==322543
    assert all(r['image_id']==fit[int(r['catalogue_offset'])]['image_id'] for r in real)
    assert all(r['unique']==322543 and r['wrap_repeats']==17 for r in lock['paired_real_coverage'].values())
    for tag,obj in lock['entries'].items():
        for c in obj['cohorts']:
            rr=rows(f'results/{tag}_{c}.csv')
            if c in ids:assert [r['image_id'] for r in rr]==ids[c]
            else:assert len(rr)==321
    assert load('results/phase9_reproduction.json')['raw_correction_random_count_and_timing_verified']
    exact=load('results/exact_overlap_audit.json')
    assert len(exact)==7 and all(not (v['sha256_overlap'] or v['decoded_sha256_overlap']) for v in exact.values())
    for s in ('full_exposure','full_latency_pareto','full_risk_coverage'):
        assert (R/'figures'/f'{s}.png').stat().st_size
    files=docs.copy()
    for pattern in ('scripts/*.py','scripts/*.ps1','scripts/*.md','configs/*.json','manifests/*.gz',
         'manifests/*.csv','manifests/*.json','figures/*.png','results/*.csv','results/*.json','results/*.gz','logs/*.log'):
        files.update(R.glob(pattern))
    out=R/'research_phase10_share.zip';tmp=out.with_suffix('.assembling')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(files):z.write(p,Path('research_phase10')/p.relative_to(R))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
        assert not any('/cache/' in n or '/checkpoints/' in n or n.endswith(('.jpg','.jpeg','.npy','.pth','.pt')) for n in z.namelist())
    tmp.replace(out)
    print(f'Verified {len(docs)} reports, {len(lock["entries"])} checkpoint exports, and {len(fit):,} eligible IDs.')
    print(f'{out.name} has {len(files)} files and {out.stat().st_size:,} bytes.')

if __name__=='__main__':main()
