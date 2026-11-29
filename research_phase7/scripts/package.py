"""Validate and package only the lightweight Phase 7 results."""
import json
from pathlib import Path
import zipfile
from score import R, table

DOCS=('PHASE7_PROGRESS','MASTER_PHASE7_REPORT','DISTRIBUTION_FAMILIARITY',
      'INTERVENTION_STABILITY','COMBINED_RELIABILITY','SELECTIVE_POLICY_COMPARISON',
      'PATTERN_RELIABILITY','HUMAN_VALIDATION_STATUS','FINAL_EXPLORATORY_DECISION',
      'EXECUTIVE_SUMMARY_FOR_CHATGPT')

def main():
    files={R/f'{name}.md' for name in DOCS}
    assert all(f.stat().st_size>0 for f in files)
    p=json.loads((R/'configs/protocol.json').read_text())
    assert p['official_test_used'] is False and p['classifier_training_runs']==0
    fit=table(R/'manifests/feature_fit.csv')
    real=table(R/'manifests/real.csv')
    assert len(fit)==6000 and len(real)==900
    assert not ({r['image_id'] for r in fit}&{r['image_id'] for r in real})
    reports=table(R/'manifests/source_report_inventory.csv')
    assert {r['phase'] for r in reports}==set('123456')
    info=json.loads((R/'manifests/checkpoint_verification.json').read_text())
    assert [r['seed'] for r in info['checks']]==[42,43,44]
    assert all(r['archive_matches']==1200 and len(r['checkpoint_sha256'])==64 for r in info['checks'])
    scores=table(R/'results/per_image_scores.csv')
    for model in ('seed42','ensemble'):
        subset=[r for r in scores if r['model']==model]
        assert len(subset)==len({r['image_id'] for r in subset})==1221
        assert {k:sum(r['partition']==k for r in subset) for k in ('calibration','evaluation','base','held_palette','zoom')}=={
            'calibration':300,'evaluation':600,'base':107,'held_palette':107,'zoom':107}
    interventions=table(R/'results/intervention_pairs.csv')
    assert len(interventions)==len({(r['model'],r['image_id'],r['intervention']) for r in interventions})==9428
    for pattern in ('scripts/*.py','scripts/*.md','configs/*.json','manifests/*.csv','manifests/*.json',
                    'results/*.csv','results/*.json','figures/*.png','logs/*.log'):
        files.update(R.glob(pattern))
    out=R/'research_phase7_share.zip'
    tmp=out.with_suffix('.assembling')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(files):
            z.write(f,Path('research_phase7')/f.relative_to(R))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(files)
        assert not any(Path(p).suffix in ('.pt','.pth','.npz','.npy','.blend','.jpg','.jpeg','.exr') for p in z.namelist())
    tmp.replace(out)
    print(f'Verified {len(scores)} image-model scores, {len(interventions)} intervention pairs and {len(reports)} archive reports.')
    print(f'{out.name}: {len(files)} entries, {out.stat().st_size:,} bytes.')

if __name__=='__main__':
    main()
