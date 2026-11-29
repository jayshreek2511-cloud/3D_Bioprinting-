"""Score optical mask prediction on new held paths and compare with projected targets."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from controls import ROOT,load,Model,normal_batch,DEVICE
d=load()
is_held=json.loads((ROOT/'manifests/independent_synthetic.json').read_text())
rows=[r for r in is_held if r.get('visible_mask_path')]
idx={r['id']:i for i,r in enumerate(d.rows)}
targets=[]
projs=[]
for row in rows:
 targets.append(np.asarray(Image.open(ROOT/row['visible_mask_path']).resize((16,16),Image.Resampling.BOX))>127)
 with np.load(ROOT/row['buffer_path']) as buf:
  projs.append(np.asarray(Image.fromarray(np.uint8(buf['depth']>0)*255).resize((16,16),Image.Resampling.BOX))>127)
prepared=[torch.tensor(np.stack(x),device=DEVICE)[:,None] for x in (projs,targets)]
res={}
def iou(a,b):
 return float(((a&b).sum((1,2,3))/(a|b).sum((1,2,3)).clamp_min(1)).mean())
for seed in (42,45,47):
 for code in ('G02','G03','G04'):
  key=f'{code}_192_13939763_{seed}'
  p=ROOT/'checkpoints'/f'{key}.pt'
  if not p.is_file():continue
  net=Model().to(DEVICE).eval()
  net.load_state_dict(torch.load(p,map_location=DEVICE,weights_only=True)['model'])
  ids=[idx[r['image_id']] for r in rows]
  with torch.inference_mode():
   _,_,z=net.inference(normal_batch(d.x[ids]),d.p[ids],False)
   pred=F.interpolate(net.material(z),(16,16),mode='bilinear',align_corners=False)>0
  res[key]=dict(n=len(rows),iou_projected=iou(pred,prepared[0]),iou_visible=iou(pred,prepared[1]),
                foreground=float(pred.float().mean()))
(ROOT/'results/new_mask_evaluation.json').write_text(json.dumps(res,indent=2))
print('Independent optical checks complete:',len(res),'models')
