"""Verify outputs and assemble the lightweight Phase 5 share ZIP."""
import csv,hashlib,json,platform,shutil,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch,torchvision
R=Path(__file__).resolve().parents[1]
D=R/'results'
M=R/'manifests'
P3=R.parent/'research_trials'; P4=R.parent/'research_phase4'; P2=R.parent/'research_pilots'
S=json.loads((D/'summary.json').read_text())
required=['MASTER_PHASE5_REPORT','REPLICATION_AND_STABILITY','GEOMETRY_SPECIFICITY_CONTROLS',
 'GEOMETRY_TARGET_VALIDATION','COMPLEMENTARY_DATA_SOURCES','DATA_EFFICIENCY','PATTERN_SPECIFIC_GEOMETRY',
 'VISIBILITY_SUPERVISION','RISK_AWARE_EVALUATION','UNCERTAINTY_CALIBRATION','INDEPENDENT_VALIDATION',
 'METHODOLOGY_DECISION','EXECUTIVE_SUMMARY_FOR_CHATGPT']
assert all((R/'reports'/f'{x}.md').is_file() for x in required)
assert S['train_runs']==211
def rows(file):
 with file.open(newline='') as f: return list(csv.DictReader(f))
previous=rows(P3/'manifests/official_development.csv')
new=rows(M/'frozen_real_risk.csv')
assert len(new)==900 and len({r['sha256'] for r in new})==900
assert not ({r['image_id'] for r in previous}&{r['image_id'] for r in new})
j=json.loads((M/'independent_synthetic.json').read_text())
assert len(j)==321 and len({r['bake_id'] for r in j})==19
assert all(r['partition']=='held_trajectory' and r['geometry_verified'] for r in j)
assert hashlib.sha256((R/'simulation/working.blend').read_bytes()).digest()==hashlib.sha256(
    (P4/'simulation/working.blend').read_bytes()).digest()
for a in ('A','B'):
    sample=rows(P2/'annotations'/f'independent_{a}.csv')
    assert len(sample)==48
report={a:dict(n=48,nonempty=sum(any(str(v).strip() for k,v in r.items() if k!='blind_id')
       for r in rows(P2/'annotations'/f'independent_{a}.csv'))) for a in ('A','B')}
(M/'review_status.json').write_text(json.dumps(report,indent=2))
for path in M.glob('sampling_*.json'):
    sha=path.stem.removeprefix('sampling_')
    assert hashlib.sha256(path.read_text().encode()).hexdigest()==sha
env=dict(python=platform.python_version(),os=platform.platform(),torch=torch.__version__,
 torchvision=torchvision.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
 disk_free=shutil.disk_usage(R).free,torch_device_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
 cumulative_pipeline_seconds=S['model_wall_seconds'],official_test_used=False)
(R/'configs/environment.json').write_text(json.dumps(env,indent=2))
demo=R/'figures/examples'
demo.mkdir(exist_ok=True)
for kind in ('straight','arc','parallel_tight','parallel_wide'):
    r=next(x for x in j if x['trajectory']==kind and x.get('visible_mask_path'))
    shutil.copyfile(R/r['image_path'],demo/f'{kind}.png')
    shutil.copyfile(R/r['visible_mask_path'],demo/f'{kind}_visible.png')
    with np.load(R/r['buffer_path']) as b:
        Image.fromarray(np.uint8(b['depth']>0)*255).save(demo/f'{kind}_projection.png')
paths=[R/'PHASE5_PROGRESS.md']
for pattern in ('configs/*.json','scripts/*.py','scripts/*.ps1','scripts/*.md','manifests/*.json',
                'manifests/*.csv','reports/*.md','results/*.json','figures/**/*','logs/*.log','logs/path_*.jsonl'):
    paths.extend(p for p in R.glob(pattern) if p.is_file())
for pattern in ('E0?_mixed_0.1_*_predictions.csv','B01_*_predictions.csv','B02_*_predictions.csv',
                'D05_*_predictions.csv','D06_*_predictions.csv','D05weighted_*_predictions.csv'):
    paths.extend(p for p in D.glob(pattern) if not any(s in p.name for s in ('_97_','smoke')))
out=R/'research_phase5_share.zip'
tmp=out.with_suffix('.assembling')
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(set(paths)):
        z.write(p,Path('research_phase5')/p.relative_to(R))
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
    assert not any('/simulation/' in name or '/checkpoints/' in name or name.endswith(('.pt','.npy','.npz','.blend','.exr'))
                   for name in z.namelist())
tmp.replace(out)
print(f'Validated {len(j)} held synthetic renders, {len(new)} reserved real rows, {S["train_runs"]} model runs. '
      f'Share ZIP {out.stat().st_size:,} bytes; {len(set(paths))} entries.')
