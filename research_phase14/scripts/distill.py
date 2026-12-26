from common import *
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import swin_t,mobilenet_v3_large
from PIL import Image
out=R/'limitation5'
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
e=lock['models']['Swin_51']; assert sha(W/e['source'])==e['sha256']
torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
teacher=swin_t(num_classes=3)
teacher.load_state_dict(torch.load(W/e['source'],map_location='cpu',weights_only=True)['state'])
teacher=teacher.to(device).eval()
fit=list(rows(W/lock['training']['manifest']))
val=list(rows(W/'research_phase10/manifests/validation.csv'))
dev=list(rows(W/'research_phase10/manifests/evaluation.csv'))
assert len({r['image_id'] for r in fit}&{r['image_id'] for r in val+dev})==0
assert not {r['image_id'] for r in val}&{r['image_id'] for r in dev}
rng=np.random.default_rng(1404)
fit=[fit[i] for i in rng.choice(len(fit),512,replace=False)]
val=[val[i] for i in rng.choice(len(val),128,replace=False)]
dev=[dev[i] for i in rng.choice(len(dev),120,replace=False)]
labels=['good','under','over'];root=W/'research_audit/raw_data/extracted'
def load(rs):
    a=[]
    for r in rs:
        with Image.open(root/r['relative_path']) as im:a.append(np.asarray(im.convert('RGB')).copy())
    x=torch.from_numpy(np.stack(a)).float().permute(0,3,1,2).to(device)/255
    x=(x-torch.tensor([.485,.456,.406],device=device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    return x,torch.tensor([labels.index(r['extrusion_class']) for r in rs],device=device)
x,y=load(fit);v,vy=load(val);q,qy=load(dev)
with torch.inference_mode():
    targets=torch.cat([teacher(a) for a in x.split(16)]).detach().clone()
results=[]
for seed in [141,142]:
    for method in ['supervised','distilled']:
        torch.manual_seed(seed)
        m=mobilenet_v3_large(weights=None)
        from pathlib import Path
        config=json.loads((W/'research_phase8c/configs/inputs.json').read_text(encoding='utf-8-sig'))['weights']['Mobile'] if False else None
        # Initialize from the same frozen ImageNet pretrained weights for both arms.
        conf=json.loads((W/'research_phase8c/configs/inputs.json').read_text(encoding='utf-8-sig'))
        path=W/'research_phase8c/weights/mobile.pth'
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,3)
        m=m.to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=0.0001)
        order=np.random.default_rng(seed).integers(0,len(y),size=(50,16))
        m.train()
        for ix in order:
            opt.zero_grad(set_to_none=True)
            z=m(x[ix])
            loss=F.cross_entropy(z,y[ix])
            if method=='distilled':
                temp=2.
                loss=.5*loss+.5*temp**2*F.kl_div(F.log_softmax(z/temp,1),F.softmax(targets[ix].clone()/temp,1),reduction='batchmean')
            loss.backward();opt.step()
        m.eval()
        with torch.inference_mode():
            for split,xx,yy in [('validation',v,vy),('development',q,qy)]:
                pred=torch.cat([m(t) for t in xx.split(16)]).argmax(1).cpu().numpy()
                met=metrics(yy.cpu().numpy(),pred)
                results.append(dict(seed=seed,method=method,split=split,n=met['n'],accuracy=met['accuracy'],macro_f1=met['macro_f1'],updates=50,batch=16,temperature=2,distillation_weight=.5 if method=='distilled' else 0))
        table(out/'distillation_pilot.csv',results)
        print(seed,method,flush=True)
dump(out/'distillation_protocol.json',dict(seeds=[141,142],fit=512,validation=128,development=120,updates=50,batch=16,optimizer='AdamW lr 1e-4',teacher='Frozen Swin seed 51; teacher targets fit images only',student='ImageNet initialized MobileNetV3-Large',selection='Fixed pilot settings, no official test',limitations='Small pilot, no checkpoint retained; rerun script for reproducibility.'))
