"""Check completed Phase 8C deliverables and assemble the lightweight share ZIP."""
from pathlib import Path
import zipfile
from metrics import R,load,tab

DOCS=('PHASE8C_PROGRESS','MASTER_PHASE8C_REPORT','PRETRAINING_AUDIT','CONVERGENCE_RESULTS',
      'PRETRAINED_ARCHITECTURE_COMPARISON','COMPACT_MODEL_COMPARISON','DATA_EFFICIENCY_RESULTS',
      'RELIABILITY_RESULTS','FINAL_ARCHITECTURE_DECISION','PUBLICATION_SIGNIFICANCE','EXECUTIVE_SUMMARY_FOR_CHATGPT',
      'FROZEN_PROTOCOL')

def main():
    files={R/f'{name}.md' for name in DOCS}
    assert all(f.stat().st_size for f in files)
    cfg=load(R/'configs/protocol.json')
    lock=load(R/'configs/lock.json')
    available=load(R/'configs/recipes.json')
    assert cfg['official_test'] is False and cfg['evaluation_is_previously_exposed'] is True
    assert len(lock['primary'])==len(available)*3
    replay=tab(R/'results/replay_parity.csv')
    assert len(replay)==6
    assert sum(int(r['matches']) for r in replay)==3600 and all(float(r['max_logit_delta'])==0 for r in replay)
    roster=tab(R/'configs/roster.csv')
    assert all('/train/' in r['relative_path'] for r in roster)
    ids=[r['image_id'] for r in roster if r['partition']=='evaluation']
    assert len(ids)==len(set(ids))==2000
    for t in lock['files']:
        assert [r['image_id'] for r in tab(R/'results'/f'{t}_evaluation.csv')]==ids
    for pat in ('scripts/*.py','scripts/*.md','configs/*.json','configs/*.csv','results/*.json','results/*.csv','figures/*.png','logs/*.log'):
        files.update(R.glob(pat))
    tmp=R/'research_phase8c_share.assembling'
    out=R/'research_phase8c_share.zip'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for f in sorted(files):
            archive.write(f,Path('research_phase8c')/f.relative_to(R))
    with zipfile.ZipFile(tmp) as archive:
        assert archive.testzip() is None and len(archive.namelist())==len(files)
        assert all(Path(f).suffix in ('.py','.md','.json','.csv','.png','.log') and '/weights/' not in f and '/checkpoints/' not in f
                   for f in archive.namelist())
    tmp.replace(out)
    print('Verified',len(DOCS),'reports and',len(lock['files']),'checkpoint exports.')
    print(out.name,len(files),'entries,',out.stat().st_size,'bytes.')

if __name__=='__main__':main()
