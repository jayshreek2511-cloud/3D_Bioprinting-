"""Validate and freeze render records, quantify simulation outcomes and create previews."""
from collections import Counter,defaultdict
import csv,hashlib,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R=Path(__file__).resolve().parents[1]
M=R/'manifests'


def jsonlines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


data=[]
extra=[]
for p in sorted(M.glob('sim_*.jsonl')):
    source=jsonlines(p)
    if 'visibility' in p.stem:
        continue
    data.extend(source)
for p in sorted(M.glob('measure_*.jsonl')):
    if 'visibility' not in p.stem:
        extra.extend(jsonlines(p))
byframe=defaultdict(dict)
for row in data:
    byframe[(row['bake_id'],row['frame_id'])][row['appearance_id']]=row
counter=Counter()
valid=[]
base_rows=[]
all_base=[]
for key, group in sorted(byframe.items()):
    if not {'base','color'}<=group.keys():
        counter['missing_base_or_color']+=1
        continue
    base=group['base']
    all_base.append(base)
    original=np.asarray(Image.open(R/base['image_path']).convert('RGB'))
    if np.ptp(original)<15 or not base['mesh_vertices']>8:
        counter['invalid_render']+=1
        continue
    with np.load(R/base['buffer_path']) as buffer:
        assert int((buffer['depth']>0).sum())==base['projected_area']
        assert int(buffer['visible_proxy'].sum())==base['visibility_proxy_area']
    for name,row in group.items():
        if not row['world_geometry_matches_base'] or (name!='camera' and not row['projected_geometry_matches_base']):
            counter['invalid_pair']+=1
            continue
        rgb=np.asarray(Image.open(R/row['image_path']).convert('RGB'))
        row['rgb_mae_from_base']=float(np.abs(rgb.astype(float)-original).mean())
        if name!='base' and row['rgb_mae_from_base']<.5:
            counter['negligible_rgb']+=1
            continue
        row['pixel_sha256']=hashlib.sha256(rgb.tobytes()).hexdigest()
        valid.append(row)
    base_rows.append(base)

train_pixels={r['pixel_sha256'] for r in valid if r['partition']=='train'}
train_geometry={r['geometry_id'] for r in valid if r['partition']=='train'}
train_bakes={r['bake_id'] for r in valid if r['partition']=='train'}
overlap={(r['bake_id'],r['frame_id']) for r in valid if r['partition']=='development' and
         (r['pixel_sha256'] in train_pixels or r['geometry_id'] in train_geometry or r['bake_id'] in train_bakes)}
valid=[r for r in valid if (r['bake_id'],r['frame_id']) not in overlap]
assert not ({r['geometry_id'] for r in valid if r['partition']=='train'} &
            {r['geometry_id'] for r in valid if r['partition']=='development'})
assert not ({r['pixel_sha256'] for r in valid if r['partition']=='train'} &
            {r['pixel_sha256'] for r in valid if r['partition']=='development'})
# Matched learning variants require a visible color intervention.
verified=defaultdict(set)
for r in valid:
    verified[(r['bake_id'],r['frame_id'])].add(r['appearance_id'])
summary=dict(raw_render_rows=len(data),validated_images=len(valid),
             states=len({(r['bake_id'],r['frame_id']) for r in valid}),
             unique_geometry_hashes=len({r['geometry_id'] for r in valid}),
             removed_cross_split_states=len(overlap),rejections=dict(counter),
             image_counts=dict(Counter('/'.join((r['partition'],r['pattern'],r['nominal_class'])) for r in valid)),
             bakes=dict(Counter(r['partition'] for r in {r['bake_id']:r for r in valid}.values())),
             partition_states=dict(Counter(r['partition'] for r in {
                 (r['bake_id'],r['frame_id']):r for r in valid}.values())),
             matched_states=sum({'base','color'}<=x for x in verified.values()),
             appearance_counts=dict(Counter(r['partition']+'/'+r['appearance_id'] for r in valid)))
(M/'synthetic_dataset.json').write_text(json.dumps(valid,indent=2))
(M/'synthetic_summary.json').write_text(json.dumps(summary,indent=2))

def dump(path,records):
    fields=sorted({k for r in records for k in r})
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(records)

dump(M/'geometry_measurements.csv',all_base+extra)
# Include matched-frame scale summaries per config and pattern, with no frame-as-run inference.
fixed=[r for r in all_base if '-fixed-' in r['bake_id']]
checks=[]
for config in ('A','B','C'):
    for pat in ('line','infill'):
        group=defaultdict(list)
        for r in fixed:
            if r['configuration']==config and r['pattern']==pat:
                group[r['frame_id']].append(r)
        for f,rows in sorted(group.items()):
            rows.sort(key=lambda r:r['emitter_scale'])
            area=[r['projected_area'] for r in rows]
            w=[r['station_widths'][1] for r in rows if r['station_widths'][1] is not None]
            checks.append(dict(configuration=config,pattern=pat,frame_id=f,n=len(rows),
                               area_non_decreasing=all(a<=b for a,b in zip(area,area[1:])),
                               width_non_decreasing=(all(a<=b for a,b in zip(w,w[1:])) if len(w)>=3 else None),
                               width_count=len(w),area_values=area))
dump(R/'results/monotonicity.csv',checks)
fig,ax=plt.subplots(2,3,figsize=(12,6),layout='constrained')
for i,pat in enumerate(('line','infill')):
    for j,c in enumerate(('A','B','C')):
        for r in checks:
            if r['configuration']==c and r['pattern']==pat and r['n']==7:
                ax[i,j].plot([1.5,2,2.5,3,3.5,4,5],r['area_values'],'.-',alpha=.55)
        ax[i,j].set_title(f'{c} | {pat}')
        ax[i,j].set_xlabel('Emitter scale')
        ax[i,j].set_ylabel('Projected area (px²)')
fig.savefig(R/'figures/scale_sweep.png',dpi=120)
plt.close(fig)
steps=[r for r in all_base+extra if '-step-' in r['bake_id']]
controls=[r for r in extra if r['transition_status']=='steady_control']
control_index={(r['configuration'],r['emitter_scale'],r['frame_id']):r for r in controls}
paired=[]
for r in steps:
    parts=r['bake_id'].split('-')
    start,end,anchor=float(parts[2]),float(parts[3]),int(parts[-1])
    if r['frame_id']<anchor:
        continue
    low=control_index.get((r['configuration'],start,r['frame_id']))
    high=control_index.get((r['configuration'],end,r['frame_id']))
    if low and high:
        paired.append(dict(configuration=r['configuration'],bake_id=r['bake_id'],anchor=anchor,
                           from_scale=start,to_scale=end,offset=r['frame_id']-anchor,
                           step_area=r['projected_area'],step_local=r['local_area'],step_widths=r['station_widths'],
                           control_start_area=low['projected_area'],control_start_local=low['local_area'],
                           control_start_widths=low['station_widths'],control_end_area=high['projected_area'],
                           control_end_local=high['local_area'],control_end_widths=high['station_widths']))
dump(R/'results/transition_matched.csv',paired)
fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,layout='constrained')
for i,(start,end) in enumerate(((2,4),(4,2))):
    for j,anchor in enumerate((48,160,334)):
        group=sorted([r for r in paired if r['configuration']=='A' and r['anchor']==anchor and
                      r['from_scale']==start and r['to_scale']==end],key=lambda r:r['offset'])
        for name,k in [('Step','step_area'),('Start control','control_start_area'),('End control','control_end_area')]:
            axes[i,j].plot([r['offset'] for r in group],[r[k] for r in group],'.-',label=name)
        axes[i,j].set_title(f'{start} → {end} at {anchor}')
        axes[i,j].set_xlabel('Frames after step')
        axes[i,j].set_ylabel('Projected area (px²)')
        axes[i,j].legend(fontsize=7)
fig.savefig(R/'figures/transition_controls.png',dpi=120)
plt.close(fig)
# Match a post-step row with a fixed row at the same command and frame on each side.
# Input is a single-frame *oracle* liquid mask summary, independent of labels at inference.
def feature(r):
    return [r['projected_area'],r['local_area'],r['boundary_length_4connected'],
            r['visibility_proxy_area'], *[0 if x is None else x for x in r['station_widths']]]
screen=defaultdict(list)
for r in steps:
    if r['transition_status']=='post_step':
        control=control_index.get((r['configuration'],r['emitter_scale'],r['frame_id']))
        if control:
            screen[r['configuration']].extend([(feature(r),1),(feature(control),0)])
if screen['A'] and screen['C']:
    fitx,fity=zip(*screen['A'])
    devx,devy=zip(*screen['C'])
    model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500)).fit(fitx,fity)
    result=dict(train_rows=len(fity),held_configuration_rows=len(devy),
                balanced_accuracy=float(balanced_accuracy_score(devy,model.predict(devx))),
                interpretation='mask-derived oracle features; same source path, held numerical FLIP configuration')
    (R/'results/transition_oracle.json').write_text(json.dumps(result,indent=2))
# Visual comparison samples and reproducible sensor postprocessing.
state=next(g for g in byframe.values() if g['base']['frame_id']==96 and '-fixed-3' in g['base']['bake_id']
           and g['base']['configuration']=='A')
tiles=[]
for appearance,row in state.items():
    pic=Image.open(R/row['image_path']).convert('RGB')
    tiles.append((pic,appearance))
rng=np.random.default_rng(13939763)
base=tiles[0][0]
tiles.append((base.filter(ImageFilter.GaussianBlur(1.7)),'pixel blur'))
noise=np.clip(np.asarray(base).astype(float)+rng.normal(0,5,(128,128,3)),0,255).astype('uint8')
tiles.append((Image.fromarray(noise),'pixel noise'))
with np.load(R/state['base']['buffer_path']) as b:
    tiles.extend([(Image.fromarray(np.uint8(b['depth']>0)*255),'projected mask'),
                  (Image.fromarray(b['visible_proxy']*255),'opaque proxy')])
canvas=Image.new('RGB',(4*154,((len(tiles)+3)//4)*156),'white')
draw=ImageDraw.Draw(canvas)
for idx,(tile,title) in enumerate(tiles):
    x,y=idx%4*154,idx//4*156
    canvas.paste(tile.resize((128,128)),(x,y))
    draw.text((x,y+129),title,fill='black')
canvas.save(R/'figures/synthetic_preview.jpg')
print(json.dumps(summary,indent=2))
