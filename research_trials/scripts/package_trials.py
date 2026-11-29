"""Verify Phase 3 outputs and create the share archive."""
from collections import Counter
import csv,hashlib,json,platform,shutil
from pathlib import Path
import zipfile
import numpy as np
from PIL import Image
import torch,torchvision

R=Path(__file__).resolve().parents[1]
M=R/'manifests'
D=R/'results'
workspace=R.parent
source=next((workspace/'research_audit/original_code/extracted').rglob('sim.blend'))
assert hashlib.sha256(source.read_bytes()).digest()==hashlib.sha256((R/'simulation/working.blend').read_bytes()).digest()
with (M/'official_development.csv').open() as f:
    official=list(csv.DictReader(f))
assert len(official)==7200 and len({r['sha256'] for r in official})==7200
assert Counter(r['partition'] for r in official)=={'train':6000,'development':1200}
assert sum(int(r['near_train_dhash_le3']) for r in official)==313
data=json.loads((M/'synthetic_dataset.json').read_text())
fit=[r for r in data if r['partition']=='train']
val=[r for r in data if r['partition']=='development']
assert len(data)==1257
assert len({r['geometry_id'] for r in data})==399
for field in ('bake_id','geometry_id','pixel_sha256'):
    assert not ({r[field] for r in fit}&{r[field] for r in val})
for row in data:
    assert (R/row['image_path']).is_file() and (R/row['buffer_path']).is_file()
    assert row['world_geometry_matches_base']
    assert row['projected_geometry_matches_base'] or row['appearance_id']=='camera'
for key in ('B01','B02','B03','B04'):
    for seed in (42,43,44):
        run=json.loads((D/f'{key}_{seed}.json').read_text())
        assert run['metrics']['n']==1200 and run['device']=='cuda'
assert len(list(D.glob('G_*_*.json')))==42
assert len(json.loads((D/'visibility_comparison.json').read_text()))==12
assert len(list((R/'reports').glob('*.md')))==12
examples=R/'figures'/'examples'
examples.mkdir(exist_ok=True)
for tag in ('A-fixed-3-f096-base','A-fixed-3-f096-color','A-fixed-3-f096-camera','C-fixed-3-f365-base',
            'C-fixed-3-f365-held_palette','A-step-2-4-at-48-f049-base'):
    r=next(x for x in data if x['image_id']==tag)
    shutil.copyfile(R/r['image_path'],examples/(tag+'.png'))
    with np.load(R/r['buffer_path']) as f:
        Image.fromarray(np.uint8(f['depth']>0)*255).save(examples/(tag+'-projection.png'))
runs=[json.loads(p.read_text()) for p in D.glob('[BD][0-9][0-9]_*.json') if 'failure' not in p.name]
runs+= [json.loads(p.read_text()) for p in D.glob('G_*_*.json')]
elapsed=sum(r['seconds'] for r in runs)
(R/'configs'/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),os=platform.platform(),
     torch=torch.__version__,torchvision=torchvision.__version__,cuda_runtime=torch.version.cuda,
     device=torch.cuda.get_device_name(),device_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
     disk_free_bytes=shutil.disk_usage(R).free, cumulative_model_run_seconds=elapsed,
     note="Summed measured pipeline wall time across model runs, not device utilization. Some runs overlapped."),indent=2))
paths=[R/'TRIAL_PROGRESS.md']
for pattern in ('reports/*.md','configs/*.json','scripts/*.py','scripts/*.md','scripts/*.ps1',
                'manifests/*.csv','manifests/*.json','figures/**/*','results/*.json',
                'results/*.csv','logs/events_*','logs/blender_*visibility*.log','logs/*repeats.log',
                'logs/official_first.log','logs/official_pretrained.log','logs/diagnostics.log','logs/novel_*log'):
    paths+= [p for p in R.glob(pattern) if p.is_file() and not p.name.endswith('_predictions.csv')]
paths=sorted(set(paths))
out=R/'research_trials_share.zip'
stage=out.with_suffix('.assembling')
with zipfile.ZipFile(stage,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in paths:
        z.write(p,Path('research_trials')/p.relative_to(R))
with zipfile.ZipFile(stage) as z:
    assert z.testzip() is None
    assert all('/checkpoints/' not in n and '/simulation/' not in n and not n.endswith(('.pth','.pt','.npy','.npz'))
               for n in z.namelist())
stage.replace(out)
print(f'{out.name}: {out.stat().st_size:,} bytes, {len(paths)} entries; 7,200 official-development rows, '
      f'1,257 renders, 61 measured model runs ({elapsed:.1f} cumulative seconds).')
