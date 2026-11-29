"""Verify locked deliverables and package lightweight reports and numerical outputs."""
from pathlib import Path
import zipfile
from train import R,CFG,ROSTER,table,digest
from lock import load

REPORTS=('PHASE8B_PROGRESS','MASTER_PHASE8B_REPORT','FROZEN_EXPERIMENT_PROTOCOL','MODEL_IMPLEMENTATION_AUDIT',
         'SPATIAL_RESOLUTION_RESULTS','ATTENTION_SPECIFICITY_RESULTS','PATTERN_SPECIFIC_RESULTS',
         'DATA_EFFICIENCY_RESULTS','MULTISCALE_DECISION','SIMULATION_ROBUSTNESS','RELIABILITY_RESULTS',
         'LEAKAGE_SENSITIVITY','COMPUTATIONAL_COST','RESEARCH_SIGNIFICANCE','METHODOLOGY_DECISION',
         'EXECUTIVE_SUMMARY_FOR_CHATGPT')

def main():
    docs={R/f'{n}.md' for n in REPORTS}
    assert all(f.stat().st_size for f in docs)
    seal=load(R/'manifests/evaluation_lock.json')
    select=load(R/'configs/selection.json')
    assert len(seal['checkpoints'])==(90 if select['fusion_gate'] else 84)
    assert CFG['official_test_used'] is False and digest(ROSTER)==seal['roster']
    assert all(digest(R/'scripts'/n)==h for n,h in seal['scripts'].items())
    roster=table(ROSTER)
    obs=[r['image_id'] for r in roster if r['partition']=='evaluation']
    valid=[r['image_id'] for r in roster if r['partition']=='validation']
    cal=[r['image_id'] for r in roster if r['partition']=='calibration']
    assert len(obs)==2000 and len(valid)==len(cal)==600
    assert len(set(obs+valid+cal))==3200
    for tag in seal['checkpoints']:
        assert [r['image_id'] for r in table(R/'results'/f'{tag}_evaluation.csv')]==obs
        assert [r['image_id'] for r in table(R/'results'/f'{tag}_validation.csv')]==valid
    for m in select['selected_models']:
        for s in CFG['primary_seed']:
            assert [r['image_id'] for r in table(R/'results'/f'{m}_82001_2000_{s}_calibration.csv')]==cal
    files=docs.copy()
    for pat in ('scripts/*.py','scripts/*.md','configs/*.json','manifests/*.csv','manifests/*.json',
                'results/*.csv','results/*.json','logs/*.log','figures/*.png'):
        files.update(R.glob(pat))
    temp=R/'research_phase8b_share.assembling'
    out=R/'research_phase8b_share.zip'
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(files):
            z.write(f,Path('research_phase8b')/f.relative_to(R))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
        assert all(Path(f).suffix in ('.py','.md','.csv','.json','.log','.png') and '/checkpoints/' not in f
                   for f in z.namelist())
    temp.replace(out)
    print('Verified',len(docs),'reports and',len(seal['checkpoints']),'locked fit outputs.')
    print('Share package:',len(files),'entries,',out.stat().st_size,'bytes.')

if __name__=='__main__':
    main()
