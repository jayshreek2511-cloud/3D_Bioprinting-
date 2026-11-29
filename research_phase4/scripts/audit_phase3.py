"""Replay original objective terms on a fixed Phase 3 mini-batch at its saved checkpoints."""
import json,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
R=Path(__file__).resolve().parents[1]
P3=R.parent/'research_trials'
sys.dont_write_bytecode=True
sys.path.insert(0,str(P3/'scripts'))
from train_novel import Shared,loss_class
from train_official import LABELS,DEVICE
raw=json.loads((P3/'manifests/synthetic_dataset.json').read_text())
byid={r['image_id']:r for r in raw}
matched=json.loads((P3/'manifests/learning_matched.json').read_text())
pool=[byid[i] for i in matched['fit_base_image_ids']]
rows=pool[16:48]
x=torch.tensor(np.stack([np.asarray(Image.open(P3/r['image_path']).convert('RGB')) for r in rows]),
               device=DEVICE).permute(0,3,1,2).float()/255.
label=torch.tensor([LABELS.index(r['nominal_class']) for r in rows],device=DEVICE)
pattern=torch.tensor([int(r['pattern']=='infill') for r in rows],device=DEVICE)
width=torch.tensor([next((v for v in (r['station_widths'][1],r['station_widths'][0],r['station_widths'][2])
                          if v is not None),0.) for r in rows],device=DEVICE)
cov=torch.tensor([r['local_coverage'] for r in rows],device=DEVICE)
mask=[]
for r in rows:
    with np.load(P3/r['buffer_path']) as a:
        mask.append(np.float32(a['depth']>0))
mask=F.interpolate(torch.tensor(np.stack(mask),device=DEVICE)[:,None],size=(16,16),mode='area')
alt=torch.tensor(np.stack([np.asarray(Image.open(P3/byid[r['image_id'].removesuffix('-base')+'-color']['image_path']).convert('RGB'))
                           for r in rows]),device=DEVICE).permute(0,3,1,2).float()/255.
measured={}
for task in ('base','width','pattern_geometry','mask','ordinal','controlled','pair_consistency'):
    model=Shared().to(DEVICE).eval()
    saved=torch.load(P3/'checkpoints'/f'G_{task}_42.pt',map_location=DEVICE,weights_only=True)
    model.load_state_dict(saved['model'])
    inp=torch.cat([x,alt]) if task in ('controlled','pair_consistency') else x
    lab=label.repeat(2) if len(inp)==2*len(x) else label
    pat=pattern.repeat(2) if len(inp)==2*len(x) else pattern
    out,z,spatial=model(inp,pat,task)
    raw={'class':(loss_class(out,lab,task),1.)}
    if task in ('width','pattern_geometry'):
        raw['width']=(F.smooth_l1_loss(model.width(z).squeeze(1)[width>0],width[width>0]/30),.5)
    if task=='pattern_geometry':
        raw['coverage']=(F.smooth_l1_loss(model.coverage(z).squeeze(1)[pattern==1],cov[pattern==1]),.5)
    if task=='mask':
        raw['mask']=(F.binary_cross_entropy_with_logits(model.mask(spatial),mask),.35)
    if task=='pair_consistency':
        raw['pair']=(1-F.cosine_similarity(z[:len(x)],z[len(x):]).mean(),.75)
    measured[task]={}
    for name,(loss,weight) in raw.items():
        if not torch.isfinite(loss): continue
        grads=torch.autograd.grad(loss*weight,model.body[2][0].weight,retain_graph=True)[0]
        measured[task][name]=dict(raw_loss=float(loss.detach()),weight=weight,weighted_gradient_l2=float(grads.norm()))
notes={k:dict(Counter((k2,r[k2]) for r in pool for k2 in ())) for k in ()}
report=dict(probe='seed 42 saved best checkpoint, 32 fixed images and declared alternates, FP32 eval mode; not historical gradients',
            fit_labels=dict(Counter(r['nominal_class'] for r in pool)),
            fit_pattern=dict(Counter(r['pattern'] for r in pool)),
            fit_eligible_width=sum(any(v is not None for v in r['station_widths']) for r in pool),
            dev_labels=dict(Counter(byid[i]['nominal_class'] for i in matched['dev_base_image_ids'])),
            gradient_replay=measured)
(R/'results/phase3_audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
