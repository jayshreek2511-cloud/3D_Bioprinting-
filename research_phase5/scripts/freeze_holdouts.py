"""Freeze held path geometry and validate new optical masks before confirmed training."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,json,os
import numpy as np
from PIL import Image,ImageDraw
import OpenEXR
R=Path(__file__).resolve().parents[1]
def lines(p):return [json.loads(x) for x in p.read_text().splitlines() if x]
prior=[]
for d,f in [('research_trials','synthetic_dataset.json'),('research_phase4','trajectory_dataset.json')]:
 prior.extend(json.loads((R.parent/d/'manifests'/f).read_text()))
known={r['geometry_id'] for r in prior}
data=[r for p in sorted((R/'manifests').glob('path_*_full.jsonl')) for r in lines(p)]
events=[r for p in sorted((R/'logs').glob('path_*_full.jsonl')) for r in lines(p)]
by=defaultdict(dict)
for r in data:
 if r['bake_id']=='p5-parallel_wide-step-4-2':continue
 by[r['bake_id'],r['frame_id']][r['appearance_id']]=r
out=[]
for items in by.values():
 if not {'base','held_palette','zoom'}<=items.keys():continue
 base=items['base']
 if base['geometry_id'] in known:continue
 origin=np.asarray(Image.open(R/base['image_path']).convert('RGB'))
 for key,r in items.items():
  assert r['geometry_id']==base['geometry_id']
  with np.load(R/r['buffer_path']) as z:
   mask=z['depth']>0
  if key!='base':
   altered=np.asarray(Image.open(R/r['image_path']).convert('RGB'))
   if np.abs(altered.astype(float)-origin).mean()<.5: continue
  r['actual_projected_pixels']=int(mask.sum())
  r['rgb_sha256']=hashlib.sha256(np.asarray(Image.open(R/r['image_path']).convert('RGB')).tobytes()).hexdigest()
  out.append(r)
base_ids={r['image_id']:r for r in out if r['appearance_id']=='base'}
vis=[]
for ev in events:
 if ev.get('status')!='cryptomatte' or ev['image_id'] not in base_ids:continue
 r=base_ids[ev['image_id']]
 f=OpenEXR.File(str(R/ev['path']),separate_channels=True)
 meta=f.header(); ch=f.channels()
 tag=next(v for k,v in meta.items() if k.startswith('cryptomatte') and k.endswith('/name'))
 raw=int(json.loads(next(v for k,v in meta.items() if k.startswith('cryptomatte') and k.endswith('/manifest')))['Liquid Domain'],16)
 if (raw>>23)&255 in (0,255):raw^=1<<23
 weights=np.zeros_like(ch[tag+'00.r'].pixels)
 for i in range(3):
  for a,b in [('r','g'),('b','a')]:
   weights+=np.where(ch[f'{tag}{i:02}.{a}'].pixels.view(np.uint32)==raw,ch[f'{tag}{i:02}.{b}'].pixels,0)
 with np.load(R/r['buffer_path']) as buf:
  projected=np.asarray(Image.fromarray(np.uint8(buf['depth']>0)).resize((128,128),Image.Resampling.NEAREST))>0
 visible=weights>.5
 iou=float((visible&projected).sum()/max(1,(visible|projected).sum()))
 if iou>=.8:
  p=R/'simulation'/'buffers'/f"{r['image_id']}-visible.png"
  Image.fromarray(np.uint8(np.clip(weights,0,1)*255)).save(p)
  r['visible_mask_path']=p.relative_to(R).as_posix()
 vis.append(dict(image_id=r['image_id'],iou=iou,accepted=iou>=.8))
(R/'manifests/independent_synthetic.json').write_text(json.dumps(out,indent=2))
(R/'manifests/new_visibility.json').write_text(json.dumps(vis,indent=2))
summary=dict(images=len(out),geometry=len({r['geometry_id'] for r in out}),bakes=len({r['bake_id'] for r in out}),
             path_families=sorted({r['trajectory'] for r in out}),styles=dict(Counter(r['appearance_id'] for r in out)),
             bake_seconds=sum(r.get('seconds',0) for r in events if r.get('bake')!='p5-parallel_wide-step-4-2'),
             visibility_checked=len(vis),visibility_accepted=sum(r['accepted'] for r in vis))
(R/'results/independent_summary.json').write_text(json.dumps(summary,indent=2))
fig=Image.new('RGB',(4*150,3*156),'white'); d=ImageDraw.Draw(fig)
for i,p in enumerate(summary['path_families']):
 rows=[r for r in out if r['trajectory']==p and r['appearance_id']=='base' and r['nominal_class']=='good']
 if not rows:continue
 row=rows[len(rows)//2]
 for j,style in enumerate(('base','held_palette','zoom')):
  a=next((r for r in out if r['geometry_id']==row['geometry_id'] and r['appearance_id']==style),None)
  if a:
   fig.paste(Image.open(R/a['image_path']).convert('RGB'),(i*150,j*156))
   d.text((i*150,j*156+130),f'{p} {style}',fill='black')
fig.save(R/'figures/independent_paths.jpg')
print(summary)
