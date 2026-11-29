"""Validate evidence, capture environment and produce lightweight Phase 4 handoff."""
import csv,hashlib,json,platform,shutil,sys,zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import torch,torchvision
R=Path(__file__).resolve().parents[1]
P3=R.parent/'research_trials'
P2=R.parent/'research_pilots'
D=R/'results'
M=R/'manifests'
A=json.loads((D/'aggregate.json').read_text())
required={'MASTER_PHASE4_REPORT','IMPLEMENTATION_AUDIT','STRONG_BASELINES','DATA_SOURCE_ABLATION',
          'TRAJECTORY_DIVERSITY','GEOMETRY_SUPERVISION','COUNTERFACTUAL_FAILURE_ANALYSIS',
          'ORDINAL_PATTERN_COMPARISON','MATCHED_TRANSFORMER_COMPARISON','UPDATED_RESEARCH_TRIAL_MATRIX',
          'EXECUTIVE_SUMMARY_FOR_CHATGPT'}
assert required<={f.stem for f in (R/'reports').glob('*.md')}
assert A['baseline_runs']==12 and A['replication_runs']==16 and A['controlled_runs']>=126
for seed in (42,43,44):
    ref=json.loads((P3/'results'/f'B02_{seed}.json').read_text())
    actual=json.loads((D/f'B01_{seed}.json').read_text())
    assert actual['metrics']==ref['metrics'],seed
vis=json.loads((M/'visibility_checks.json').read_text())
assert len(vis)==24 and all(r['accepted'] for r in vis)
data=json.loads((M/'trajectory_dataset.json').read_text())
assert len(data)==340 and len({r['bake_id'] for r in data})==24
for key in ('bake_id','pixel_hash','geometry_id'):
    fit={r[key] for r in data if r['partition']=='train'}
    assert not fit & {r[key] for r in data if r['partition']!='train'}
assert hashlib.sha256((P3/'simulation/working.blend').read_bytes()).digest()==hashlib.sha256(
    (R/'simulation/working.blend').read_bytes()).digest()
review={}
for annotator in ('A','B'):
    with (P2/'annotations'/f'independent_{annotator}.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    review[annotator]=dict(rows=len(rows),nonempty=sum(any(v.strip() for k,v in r.items() if k!='blind_id') for r in rows))
(M/'reviewer_status.json').write_text(json.dumps(review,indent=2))
env=dict(python=platform.python_version(),os=platform.platform(),torch=torch.__version__,
         torchvision=torchvision.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
         gpu_memory=torch.cuda.get_device_properties(0).total_memory,disk_free=shutil.disk_usage(R).free,
         official_manifest_sha256=hashlib.sha256((P3/'manifests/official_development.csv').read_bytes()).hexdigest(),
         summed_training_pipeline_seconds=A['cumulative_seconds'],max_gpu_hours=24,official_test_used=False)
(R/'configs'/'environment.json').write_text(json.dumps(env,indent=2))
demo=R/'figures'/'examples'
demo.mkdir(exist_ok=True)
for path in ('straight','arc','parallel_tight','parallel_wide'):
    query=[r for r in data if r['trajectory']==path and r['appearance_id']=='base' and
           r.get('visible_mask_path') and 'fixed-3' in r['bake_id']]
    row=query[0]
    img=R/row['image_path']
    shutil.copyfile(img,demo/(path+'.png'))
    with np.load(R/row['buffer_path']) as b:
        Image.fromarray(np.uint8(b['depth']>0)*255).save(demo/(path+'_projection.png'))
    shutil.copyfile(R/row['visible_mask_path'],demo/(path+'_visible.png'))
files=[R/'PHASE4_PROGRESS.md']
for pattern in ('configs/*.json','scripts/*.py','scripts/*.ps1','scripts/*.md','reports/*.md',
                'manifests/*.json','manifests/path_*.jsonl','results/*.json','results/paired_deltas.csv',
                'figures/**/*','logs/*.log','logs/path_*.jsonl'):
    files.extend(p for p in R.glob(pattern) if p.is_file())
files=sorted(set(files))
output=R/'research_phase4_share.zip'
scratch=output.with_suffix('.assembling')
with zipfile.ZipFile(scratch,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
    for f in files:
        bundle.write(f,Path('research_phase4')/f.relative_to(R))
with zipfile.ZipFile(scratch) as bundle:
    assert bundle.testzip() is None
    assert not any('/checkpoints/' in x or '/simulation/' in x or x.endswith(('.pt','.npy','.npz','.blend'))
                   for x in bundle.namelist())
scratch.replace(output)
print(f'Validated 340 renders, 24 visibility targets, all 12 independent baseline fits and '
      f'{A["controlled_runs"]} controlled runs. ZIP {output.stat().st_size:,} bytes, {len(files)} files.')
