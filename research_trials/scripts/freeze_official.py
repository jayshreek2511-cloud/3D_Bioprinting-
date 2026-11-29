"""Freeze balanced development data from only official train and screen near overlaps."""
import csv
from collections import defaultdict,Counter
from pathlib import Path
import json
import random
import numpy as np
from PIL import Image

R=Path(__file__).resolve().parents[1]
A=R.parent/'research_audit'
M=R/'manifests'
def read(path):
    with path.open(newline='',encoding='utf-8') as f:
        yield from csv.DictReader(f)
excluded={r['image_id'] for r in read(A/'manifests/duplicate_groups.csv')}
pools=defaultdict(list)
for r in read(A/'manifests/image_manifest.csv'):
    if r['split']=='train' and r['status']=='readable' and r['image_id'] not in excluded:
        pools[tuple(r[k] for k in ('domain','pattern','extrusion_class'))].append(
            {k:r[k] for k in ('image_id','relative_path','domain','pattern','extrusion_class','sha256','decoded_sha256','dhash')})
rng=random.Random(13939763)
selected=[]
for k in sorted(pools):
    sample=rng.sample(pools[k],600)
    for i,r in enumerate(sample):
        r['partition']='train' if i<500 else 'development'
    selected.extend(sample)
neighbors=defaultdict(list)
def bands(bits):
    return [(i,(bits>>(16*i))&65535) for i in range(4)]
for r in selected:
    if r['partition']=='train':
        bits=int(r['dhash'],16)
        for key in bands(bits): neighbors[key].append(bits)
for r in selected:
    bits=int(r['dhash'],16)
    r['near_train_dhash_le3']=int(r['partition']=='development' and any(
        (bits^other).bit_count()<=3 for key in bands(bits) for other in neighbors[key]))
assert len({r['sha256'] for r in selected})==7200
assert len({r['decoded_sha256'] for r in selected})==7200
with (M/'official_development.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=selected[0].keys())
    w.writeheader()
    w.writerows(selected)
arr=np.empty((len(selected),128,128,3),dtype=np.uint8)
for i,r in enumerate(selected):
    with Image.open(A/'raw_data/extracted'/r['relative_path']) as im:
        arr[i]=np.asarray(im.convert('RGB').resize((128,128),Image.Resampling.BILINEAR))
np.save(R/'results/official_pixels.npy',arr)
stats={'counts':dict(Counter('/'.join(r[k] for k in ('partition','domain','pattern','extrusion_class')) for r in selected)),
       'exact_member_images_excluded':len(excluded),'dev_near_flags':sum(r['near_train_dhash_le3'] for r in selected),
       'official_test_access_for_learning':False}
(M/'official_development_summary.json').write_text(json.dumps(stats,indent=2))
print(stats)
