"""Check the Phase 8A outputs and write a lightweight archive."""
import csv
from pathlib import Path
import zipfile

R=Path(__file__).resolve().parents[1]
DOCS=('PHASE8A_PROGRESS','MASTER_PHASE8A_REPORT','ORIGINAL_PROJECT_RECONSTRUCTION',
      'TRANSFORMER_EXPERIMENT_INVENTORY','ARCHITECTURE_COMPARISON_FAIRNESS','SPATIAL_TOKENIZATION_AUDIT',
      'PATTERN_SPECIFIC_TRANSFORMER_RESULTS','CANDIDATE_ARCHITECTURES','DATASET_CONSTRAINTS',
      'TARGETED_TRANSFORMER_LITERATURE','PROPOSED_EXPERIMENTS','RESEARCH_DIRECTION_DECISION',
      'EXECUTIVE_SUMMARY_FOR_CHATGPT')

def table(path):
    with (R/path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def main():
    reports={R/f'{k}.md' for k in DOCS}
    assert all(f.stat().st_size>0 for f in reports)
    runs=table('results/run_inventory.csv')
    assert len(runs)==21 and len({(r['arm'],r['seed']) for r in runs})==21
    assert all(len(r['checkpoint_sha256'])==64 for r in runs)
    checks=table('results/replay_checks.csv')
    assert len(checks)==36 and all(r['replay_confusion_matches']=='True' for r in checks)
    pred=table('results/compatible_predictions.csv')
    assert len(pred)==25200
    by_arm={}
    for r in pred:
        by_arm.setdefault((r['arm'],r['seed']),set()).add(r['image_id'])
    assert len(by_arm)==21 and all(len(ids)==1200 and ids==next(iter(by_arm.values())) for ids in by_arm.values())
    geometry=table('results/tensor_shapes.csv')
    assert {r['arm'] for r in geometry if r['stage']=='full-head forward rejects grid'}=={'B04','H02'}
    archive=table('manifests/source_report_inventory.csv')
    assert {r['phase'] for r in archive}==set('1234567')
    plots={R/'figures/architecture_paths.png'}
    assert all(f.stat().st_size for f in plots)
    files=reports|plots
    for glob in ('scripts/*.py','scripts/*.md','manifests/*.csv','results/*.csv','logs/*.log'):
        files.update(R.glob(glob))
    out=R/'research_phase8a_share.zip'
    temp=out.with_suffix('.assembling')
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(files):
            z.write(f,Path('research_phase8a')/f.relative_to(R))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
        assert all(Path(p).suffix in ('.md','.py','.csv','.log','.png') for p in z.namelist())
    temp.replace(out)
    print(f'Verified {len(reports)} reports, {len(archive)} archived source reports, {len(runs)} historical runs and {len(checks)} replay checks.')
    print(f'{out.name}: {len(files)} entries, {out.stat().st_size:,} bytes.')

if __name__=='__main__':
    main()
