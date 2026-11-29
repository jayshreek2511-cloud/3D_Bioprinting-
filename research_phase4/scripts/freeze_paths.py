"""Freeze Phase 4 trajectories, decode actual Cryptomatte targets and score measurement eligibility."""
import hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from PIL import Image,ImageDraw
import OpenEXR

R=Path(__file__).resolve().parents[1]
P3=R.parent/'research_trials'
M=R/'manifests'


def readlines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def projected(r):
    with np.load(R/r['buffer_path']) as x:
        return x['depth']>0


def current_width(mask,center):
    iy,ix=np.nonzero(mask)
    if len(ix)<45:
        return [None]*3,[None]*3
    coords=np.column_stack((ix,iy))
    reference=np.array([center[0]*mask.shape[1],(1-center[1])*mask.shape[0]])
    eigen,axes=np.linalg.eigh(np.cov(coords.T))
    if eigen[1]<2.4*max(1.,eigen[0]):
        return [None]*3,[None]*3
    along=axes[:,1]
    if np.dot(coords.mean(0)-reference,along)<0: along=-along
    cross=np.array([-along[1],along[0]])
    u=(coords-reference)@along
    v=(coords-reference)@cross
    widths=[]
    variability=[]
    for a,b in [(16,22),(22,28),(28,34)]:
        estimates=[]
        for station in range(a,b):
            strip=np.sort(v[(u>=station-.55)&(u<station+.55)])
            if len(strip)>=3 and np.max(np.diff(strip))<=2.3:
                estimates.append(float(strip[-1]-strip[0]+1))
        widths.append(float(np.median(estimates)) if len(estimates)>=4 else None)
        variability.append(float(np.std(estimates)) if len(estimates)>=4 else None)
    return widths,variability


def cryptomatte(path):
    file=OpenEXR.File(str(path),separate_channels=True)
    meta=file.header()
    channels=file.channels()
    manifest=json.loads(next(v for k,v in meta.items() if k.startswith('cryptomatte/') and k.endswith('/manifest')))
    raw=int(manifest['Liquid Domain'],16)
    if (raw>>23)&255 in (0,255): raw^=1<<23
    layer=next(v for k,v in meta.items() if k.startswith('cryptomatte/') and k.endswith('/name'))
    weights=np.zeros_like(channels[layer+'00.r'].pixels)
    for i in range(3):
        for a,b in [('r','g'),('b','a')]:
            ids=channels[f'{layer}{i:02}.{a}'].pixels.view(np.uint32)
            weights+=np.where(ids==raw,channels[f'{layer}{i:02}.{b}'].pixels,0)
    return weights


rows=[]
for path in sorted(M.glob('path_*.jsonl')):
    if '_smoke' not in path.stem:
        rows.extend(readlines(path))
events=[r for p in sorted((R/'logs').glob('path_*.jsonl')) for r in readlines(p)]
byid={r['image_id']:r for r in rows}
visible=[]
for event in events:
    if event.get('status')!='cryptomatte':
        continue
    r=byid.get(event['image_id'])
    if not r: continue
    mask=projected(r)
    alpha=cryptomatte(R/event['path'])
    binary=alpha>.5
    compar=np.asarray(Image.fromarray(np.uint8(mask)).resize((128,128),Image.Resampling.NEAREST))>0
    iou=float((binary&compar).sum()/max(1,(binary|compar).sum()))
    record=dict(image_id=r['image_id'],partition=r['partition'],trajectory=r['trajectory'],
                iou_vs_projected=iou,visible_pixels=int(binary.sum()),accepted=bool(iou>=.80 and binary.sum()>10))
    if record['accepted']:
        dest=R/'simulation'/'buffers'/f'{r["image_id"]}-visibility.png'
        Image.fromarray(np.uint8(np.clip(alpha,0,1)*255)).save(dest)
        r['visible_mask_path']=dest.relative_to(R).as_posix()
    visible.append(record)

byframe=defaultdict(dict)
for r in rows:
    byframe[r['bake_id'],r['frame_id']][r['appearance_id']]=r
accepted=[]
rejected=Counter()
for group in byframe.values():
    if not {'base','color'}<=group.keys():
        rejected['incomplete_pair']+=1
        continue
    base=group['base']
    a=np.asarray(Image.open(R/base['image_path']).convert('RGB'))
    mask=projected(base)
    if np.ptp(a)<12 or mask.sum()<24:
        rejected['low_contrast_or_empty']+=1
        continue
    widths,sd=current_width(mask,base['camera_nozzle_uv']) if base['pattern']=='line' else ([None]*3,[None]*3)
    for style,r in group.items():
        b=np.asarray(Image.open(R/r['image_path']).convert('RGB'))
        r['pixel_hash']=hashlib.sha256(b.tobytes()).hexdigest()
        assert r['geometry_id']==base['geometry_id'] and r['projected_geometry_matches_base']
        r.update(rgb_mae=float(np.abs(a.astype(float)-b).mean()),station_widths=widths,station_width_sd=sd,
                 width_method='eligible PCA station perpendicular span, 80 px grid')
        if style!='base' and r['rgb_mae']<.5:
            rejected['negligible_appearance']+=1
        else:
            accepted.append(r)
prior=json.loads((P3/'manifests/synthetic_dataset.json').read_text())
assert not ({r['geometry_id'] for r in accepted}&{r['geometry_id'] for r in prior})
train={r['geometry_id'] for r in accepted if r['partition']=='train'}
train_rgb={r['pixel_hash'] for r in accepted if r['partition']=='train'}
bad={(r['bake_id'],r['frame_id']) for r in accepted if r['partition']!='train' and
     (r['geometry_id'] in train or r['pixel_hash'] in train_rgb)}
accepted=[r for r in accepted if (r['bake_id'],r['frame_id']) not in bad]
assert not ({r['geometry_id'] for r in accepted if r['partition']=='held_appearance'}&
            {r['geometry_id'] for r in accepted if r['partition']=='held_trajectory'})
assert not ({r['bake_id'] for r in accepted if r['partition']=='train'}&
            {r['bake_id'] for r in accepted if r['partition']!='train'})
(M/'trajectory_dataset.json').write_text(json.dumps(accepted,indent=2))
(M/'visibility_checks.json').write_text(json.dumps(visible,indent=2))
summary=dict(images=len(accepted),bakes=len({r['bake_id'] for r in accepted}),
 states=len({(r['bake_id'],r['frame_id']) for r in accepted}),geometry=len({r['geometry_id'] for r in accepted}),
 render_counts=dict(Counter(r['partition'] for r in accepted)),
 unique_states=dict(Counter(r['partition'] for r in accepted if r['appearance_id']=='base')),
 trajectory_states=dict(Counter(r['trajectory'] for r in accepted if r['appearance_id']=='base')),
 held_class_counts=dict(Counter(r['partition']+'/'+r['nominal_class'] for r in accepted if r['appearance_id']=='base')),
 exclusions=dict(rejected),overlap_excluded_states=len(bad),blast_seconds=sum(x.get('seconds',0) for x in events),
 failure_counts=dict(Counter(r['status'] for r in events if r.get('status') not in (None,'cryptomatte'))),
 visible_targets=dict(Counter(r['partition'] for r in accepted if r.get('visible_mask_path'))),
 bbox_umax=max(abs(r['camera_nozzle_uv'][0]-.5) for r in accepted),
 bbox_vmax=max(abs(r['camera_nozzle_uv'][1]-.5) for r in accepted))
(M/'trajectory_summary.json').write_text(json.dumps(summary,indent=2))
fig=Image.new('RGB',(4*156,2*154),'white')
draw=ImageDraw.Draw(fig)
for i,kind in enumerate(('straight','arc','parallel_tight','parallel_wide')):
    group=[r for r in accepted if r['trajectory']==kind and r['appearance_id']=='base' and r['nominal_class']=='good']
    r=group[len(group)//2]
    fig.paste(Image.open(R/r['image_path']).convert('RGB'),(i*156,0))
    fig.paste(Image.fromarray(np.uint8(projected(r))*255).resize((128,128)),(i*156,154))
    draw.text((i*156,130),kind,fill='black')
    draw.text((i*156,284),'Projected liquid mask',fill='black')
fig.save(R/'figures/trajectory_preview.jpg')
print(json.dumps(summary,indent=2))
