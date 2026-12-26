from pathlib import Path
import sys, json, csv, gzip, hashlib
sys.dont_write_bytecode=True
import numpy as np
R=Path(__file__).resolve().parents[1]; W=R.parent
LABELS=['good','under','over']
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
 with (gzip.open(p,'rt',encoding='utf-8-sig',newline='') if p.suffix=='.gz' else p.open(encoding='utf-8-sig',newline='')) as f:return list(csv.DictReader(f))
def write(p,rows):
 rows=list(rows)
 if not rows:return
 with (gzip.open(p,'wt',encoding='utf-8',newline='') if p.suffix=='.gz' else p.open('w',encoding='utf-8',newline='')) as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def metric(y,p):
 c=np.bincount(3*y+p,minlength=9).reshape(3,3);d=c.diagonal();a=c.sum(1);b=c.sum(0)
 div=lambda x,y:np.divide(x,y,out=np.zeros(3,float),where=y!=0)
 return dict(accuracy=float(d.sum()/c.sum()),macro_f1=float(div(2*d,a+b).mean()),balanced_accuracy=float(div(d,a).mean()),precision=div(d,b).tolist(),recall=div(d,a).tolist(),confusion=c.tolist())
def probs(z):
 z=np.asarray(z);v=np.exp(z-z.max(-1,keepdims=True));return v/v.sum(-1,keepdims=True)
def build(key,device):
 import torch
 from torchvision.models import swin_t,mobilenet_v3_large,resnet18
 from torch import nn
 lock=load(W/'research_phase11/FINAL_TEST_LOCK.json')['models'][key]
 path=W/lock['source'];assert sha(path)==lock['sha256'],key
 name=key.split('_')[0]
 if name=='Swin':m=swin_t(num_classes=3)
 elif name=='Mobile':
  m=mobilenet_v3_large();m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,3)
 else:m=resnet18(num_classes=3)
 state=torch.load(path,map_location='cpu',weights_only=True)['state']
 if name=='R18':
  mapping={'stem.0.':'conv1.','stem.1.':'bn1.','stem.4.':'layer1.','stem.5.':'layer2.','stem.6.':'layer3.','deep.':'layer4.','head.':'fc.'}
  state={next((v+k[len(a):] for a,v in mapping.items() if k.startswith(a)),k):v0 for k,v0 in state.items()}
 m.load_state_dict(state,strict=True)
 return m.to(device).eval()
def tensor(images,device):
 import torch
 x=torch.from_numpy(np.stack([np.asarray(i.convert('RGB')).copy() for i in images])).permute(0,3,1,2).float().to(device)/255
 return (x-torch.tensor([.485,.456,.406],device=device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
