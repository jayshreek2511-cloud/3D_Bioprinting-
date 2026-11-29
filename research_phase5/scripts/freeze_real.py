"""Freeze new real calibration and evaluation pools outside all Phase 3 official rows."""
import csv,json,random
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1]
A=R.parent/'research_audit'
P3=R.parent/'research_trials'
def csvrows(path):
    with path.open(newline='',encoding='utf-8') as f: yield from csv.DictReader(f)
blocked={r['image_id'] for r in csvrows(P3/'manifests/official_development.csv')}
blocked|={r['image_id'] for r in csvrows(A/'manifests/duplicate_groups.csv')}
pools=defaultdict(list)
for r in csvrows(A/'manifests/image_manifest.csv'):
    if r['split']=='train' and r['domain']=='real' and r['status']=='readable' and r['image_id'] not in blocked:
        pools[r['pattern'],r['extrusion_class']].append({k:r[k] for k in
             ('image_id','relative_path','pattern','extrusion_class','sha256','decoded_sha256','dhash')})
rng=random.Random(13939769)
rows=[]
for key,pool in sorted(pools.items()):
    for i,r in enumerate(rng.sample(pool,150)):
        r['partition']='calibration' if i<50 else 'evaluation'
        rows.append(r)
assert len({r['sha256'] for r in rows})==900 and len({r['decoded_sha256'] for r in rows})==900
with (R/'manifests/frozen_real_risk.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
x=[]
for r in rows:
    with Image.open(A/'raw_data/extracted'/r['relative_path']) as im:
        x.append(np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)))
np.save(R/'results/real_risk_pixels.npy',np.stack(x))
print('Frozen',len(rows), 'disjoint official-train real rows')
