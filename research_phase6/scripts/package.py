"""Verify deliverable boundaries and create separate analyst and reviewer bundles."""
import json
from pathlib import Path
import shutil
import zipfile
from infer import R, P5, table

REQUIRED = ('MASTER_PHASE6_REPORT','PREDICTION_ERROR_AUDIT','BLINDED_REVIEW_PROTOCOL',
            'REFERENCE_RELIABILITY','SELECTIVE_CLASSIFICATION','PATTERN_SPECIFIC_RELIABILITY',
            'SIMULATION_STRESS_TESTS','GEOMETRY_ERROR_DETECTION','INDEPENDENT_EVALUATION_READINESS',
            'RESEARCH_DIRECTION_DECISION','EXECUTIVE_SUMMARY_FOR_CHATGPT','TARGETED_LITERATURE_REVIEW')

def release(name, paths, prefix):
    out=R/name
    temp=out.with_suffix('.assembling')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(paths):
            z.write(f,Path(prefix)/f.relative_to(R))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(paths)
        assert all(Path(p).suffix not in ('.pth','.pt','.npy','.npz','.blend','.exr') for p in z.namelist())
    temp.replace(out)
    print(name,len(paths),out.stat().st_size)

def main():
    assert all((R/'reports'/f'{k}.md').stat().st_size>0 for k in REQUIRED)
    annotations=R/'annotations'
    key=table(R/'manifests/analyst_only_review_key.csv')
    a,b=[table(annotations/f'reviewer_{c}.csv') for c in ('A','B')]
    assert a==b and len(a)==120 and len({r['blind_id'] for r in a})==120
    assert [r['blind_id'] for r in a]==[r['blind_id'] for r in key]
    assert all(not v for row in a for k,v in row.items() if k!='blind_id')
    assert sum(r['pattern']=='line' for r in key)==60
    images=set((annotations/'images').glob('*.png'))
    assert images=={annotations/'images'/f"{r['blind_id']}.png" for r in a}
    reviewer=images | {annotations/'README.md',annotations/'reviewer_A.csv',annotations/'reviewer_B.csv'}
    release('research_phase6_blinded_review.zip',reviewer,'phase6_blinded_review')
    results=['B06_42_logits.csv','B06_43_logits.csv','B06_44_logits.csv']
    for f in results:
        rows=table(R/'results'/f)
        assert len(rows)==len({r['image_id'] for r in rows})==1221
        assert {k:sum(r['cohort']==k for r in rows) for k in ('calibration','evaluation','simulation')}=={
            'calibration':300,'evaluation':600,'simulation':321}
    config=json.loads((R/'configs/analysis.json').read_text())
    assert config['official_test_used'] is False and config['training_runs']==0
    for source in ('manifests/frozen_real_risk.csv','manifests/independent_synthetic.json',
                   'results/zoom_ratio_check.json','results/risk_results.json'):
        shutil.copyfile(P5/source,R/'manifests'/Path(source).name)
    files={R/'PHASE6_PROGRESS.md',annotations/'README.md',annotations/'reviewer_A.csv',annotations/'reviewer_B.csv'}
    for glob in ('reports/*.md','scripts/*.py','scripts/*.md','configs/*.json','figures/*.png','figures/*.jpg',
                 'results/*.json','results/*.csv','manifests/*.csv','manifests/*.json','logs/*.log'):
        files.update(R.glob(glob))
    release('research_phase6_share.zip',files,'research_phase6')

if __name__=='__main__':
    main()
