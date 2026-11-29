from common import *
import subprocess,tempfile,zipfile
import numpy as np
from collections import defaultdict

def main():
    lock=locked()
    docs=('MASTER_PHASE11_REPORT','FINAL_MODEL_SPECIFICATION','OFFICIAL_TEST_INTEGRITY_AUDIT',
          'FINAL_CLASSIFICATION_RESULTS','SUBGROUP_ANALYSIS','STATISTICAL_COMPARISON','FINAL_RELIABILITY_REPORT',
          'COMPUTATIONAL_PERFORMANCE','RESEARCH_CONTRIBUTIONS','LIMITATIONS_AND_UNSUPPORTED_CLAIMS',
          'PAPER_RESULTS_TABLES','EXECUTIVE_SUMMARY_FOR_CHATGPT')
    assert all((R/f'{d}.md').stat().st_size for d in docs)
    for k,v in lock['models'].items():assert sha(W/v['source'])==v['sha256']
    for k,v in lock['source_sha256'].items():assert sha(W/k)==v
    i=load(R/'results/integrity.json'); c=load(R/'results/classification.json')
    assert i['archived_rows']==122380 and i['readable']==122380 and i['local_changed']==0
    fit=R/'manifests/full_fit_ids.csv.gz'
    original=W/lock['training']['manifest']
    assert sha(original)==lock['training']['sha256']
    ids=set()
    for x,y in zip(read(fit),read(original),strict=True):
        assert x['image_id']==y['image_id'] and x['rank']==y['rank']
        ids.add(x['image_id'])
    assert len(ids)==lock['training']['n']
    assert not any(r['image_id'] in ids for r in read(R/'manifests/official_test.csv.gz'))
    assert sum(c[lock['primary']]['released']['all']['true_class_counts'])==i['readable']
    for k in lock['models']:
        data=c[k]['released']; assert sum(data[t]['n'] for t in ('real','synthetic'))==i['readable']
        assert c[k]['exact_filtered']['all']['n']==sum(i['strata']['filtered'].values())
    metric_names=('classification.json','reliability.json','statistics.json')
    root_files={R/'FINAL_TEST_LOCK.json',R/'FINAL_TEST_LOCK.sha256',R/'CLAIMS_EVIDENCE_MAPPING.csv',
                 R/'REPRODUCE.md',R/'PHASE11_PROGRESS.md',*(R/f'{p}.md' for p in docs)}
    files=root_files|{p for folder in ('figures','manifests','results','research_code')
                      for p in (R/folder).iterdir() if p.is_file() and p.suffix in ('.png','.gz','.json','.py')}
    def bundle(dest,items):
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for item in sorted(items):z.write(item,Path(R.name)/item.relative_to(R))
    receipt=R/'results/reproduction_receipt.json'
    checks={}
    with tempfile.TemporaryDirectory(prefix='phase11_replay_') as folder:
        temp=Path(folder); staged=temp/'phase11_staged.zip'
        bundle(staged,files)
        with zipfile.ZipFile(staged) as z:
            assert z.testzip() is None
            z.extractall(temp)
        copy=temp/R.name
        subprocess.run([sys.executable,'-B',str(copy/'research_code/analysis.py')],check=True,cwd=copy)
        for name in metric_names:
            actual=sha(copy/'results'/name)
            assert actual==sha(R/'results'/name),name
            checks[name]=actual
        times=defaultdict(list)
        for r in read(copy/'results/frozen_phase10_standalone_timing.csv.gz'):times[r['policy']+'_51',r['panel']].append(float(r['ms']))
        stat=load(copy/'results/computational.json')['models']
        for (model,pan),x in times.items():
            s=stat[model][pan]
            assert s['n']==len(x)
            assert np.allclose([s[k] for k in ('mean','median','p95','p99')],[np.mean(x),*np.quantile(x,[.5,.95,.99])],rtol=0,atol=1e-12)
    save(receipt,dict(exact_reproduction=checks,timing_percentiles_reproduced=True,lock_sha256=sha(R/'FINAL_TEST_LOCK.json')))
    progress=R/'PHASE11_PROGRESS.md'
    report=progress.read_text(encoding='utf-8-sig')
    marker='## Frozen results'
    if marker not in report:
        progress.write_text(report.rstrip()+'''

## Frozen results

- Checkpoint selection and calibration were locked before official test access.
- Audited all local test images, scored the six frozen checkpoints and completed the paired image-level analysis, reliability, subgroup and leakage sensitivity tables.
- Independently extracted the staged share archive and reproduced the classification, statistical and reliability ledgers byte for byte. Recomputed the timing percentiles from recorded trials.
- Archived the resulting analysis. No checkpoint, threshold, preprocessing or model selection changed after test access.
''',encoding='utf-8')
    files.add(receipt)
    manifest=R/'FINAL_RESULTS_SHA256.txt'
    manifest.write_text(''.join(f'{sha(f)}  {f.relative_to(R).as_posix()}\n' for f in sorted(files)),encoding='utf-8')
    files.add(manifest)
    dest=R/'research_phase11_share.zip'; stage=R/'research_phase11_share.assembling'
    bundle(stage,files)
    with zipfile.ZipFile(stage) as z:
        assert len(z.namelist())==len(files) and z.testzip() is None
        assert not any(n.endswith(('.pt','.pth','.npy','.jpg','.jpeg')) for n in z.namelist())
    stage.replace(dest)
    (R/'research_phase11_share.sha256').write_text(sha(dest)+'  '+dest.name+'\n',encoding='utf-8')
    print('Verified',len(files),'files and three exact metric replays.',dest.stat().st_size,'bytes',flush=True)
if __name__=='__main__':main()
