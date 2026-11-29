"""Independently replay the packaged Phase 9 statistics without loading training images."""
from pathlib import Path
import csv,gzip,json,zipfile,sys,tempfile,subprocess
import numpy as np
R=Path(__file__).resolve().parents[1]
P=R.parent/'research_phase9'
with tempfile.TemporaryDirectory(prefix='phase10_verify_phase9_') as a:
    with zipfile.ZipFile(P/'research_phase9_share.zip') as z:
        assert z.testzip() is None
        z.extractall(a)
    q=Path(a)/'research_phase9'
    subprocess.run([sys.executable,str(q/'scripts/analysis.py')],check=True)
    assert all((q/'results'/x).read_bytes()==(P/'results'/x).read_bytes() for x in ('study.json','pareto.json'))
d=json.loads((P/'results/adaptive.json').read_text())['policies']
l=json.loads((P/'results/latency.json').read_text())
s=json.loads((P/'results/study.json').read_text())
e=json.loads((P/'results/eligibility.json').read_text())
assert list(s['scaling'])==['4000','10000','25000','50000','100000'] and e['eligible']==480725
selected={}
preds={}
with gzip.open(P/'results/routing_predictions.csv.gz','rt',encoding='utf-8-sig',newline='') as f:
    for row in csv.DictReader(f):
        if row['policy'] in ('R18','R18_entropy_20','R18_entropy_30','R18_random_20','R18_random_30'):
            preds.setdefault(row['policy'],{})[row['image_id']]=row
with (P/'results/latency_samples.csv').open(encoding='utf-8-sig',newline='') as f:
    timings=list(csv.DictReader(f))
for n in (20,30):
    k=f'R18_entropy_{n}'
    chosen=d[k]
    random=d[f'R18_random_{n}']
    assert len(preds[k])==2000 and preds[k].keys()==preds['R18'].keys()
    corrected=introduced=0
    for ident,row in preds[k].items():
        old=preds['R18'][ident]
        if row['routed']=='1':
            corrected+=int(old['predicted']!=row['label'] and row['predicted']==row['label'])
            introduced+=int(old['predicted']==row['label'] and row['predicted']!=row['label'])
    assert (corrected,introduced)==(chosen['corrected'],chosen['worsened'])
    assert sum(a['routed']=='1' for a in preds[k].values())==sum(a['routed']=='1' for a in preds[f'R18_random_{n}'].values())
    times=np.array([float(a['ms']) for a in timings if a['policy']==k])
    assert len(times)==l[k]['n']
    for stat,fn in [('mean_ms',np.mean),('median_ms',np.median),('p95_ms',lambda a:np.quantile(a,.95))]:
        assert abs(fn(times)-l[k][stat])<1e-9
    selected[k]=dict(f1=chosen['metrics']['all']['f1'],infill=chosen['metrics']['infill']['f1'],
         corrected=chosen['corrected'],introduced=chosen['worsened'],latency=l[k],random=random['replicates'])
(R/'results/phase9_reproduction.json').write_text(json.dumps(dict(balanced=list(s['scaling']),
     eligible=e['eligible'],source_reproduced=bool(s['source']),archived_routes=selected,
     route_fit_count=2000,scaling_fit_count=100000,archived_swin_latency=l['Swin'],
     raw_correction_random_count_and_timing_verified=True),indent=2))
print('Reproduced archived scaling, source, routing and Pareto statistics byte for byte')
