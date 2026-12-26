from common import *
import torch,time
from torch import nn
from torch.nn import functional as F
from collections import defaultdict
torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
names=['real_fit','synthetic_fit','synthetic_dev','validation','calibration','evaluation']
data={n:rows(R/f'{n}_roster.csv') for n in names}
features={n:torch.from_numpy(np.array(np.load(R/f'cache/{n}.npy',mmap_mode='r'))).to(device) for n in names}
labels={n:torch.tensor([LABELS.index(r['extrusion_class']) for r in data[n]],device=device) for n in names}
# Select equal numbers per class/pattern from the real pool for the fixed-real comparison.
rng=np.random.default_rng(1503)
groups=defaultdict(list)
for i,r in enumerate(data['real_fit']):groups[r['pattern'],r['extrusion_class']].append(i)
ix=np.concatenate([rng.choice(g,1000//6+(i<1000%6),replace=False) for i,g in enumerate(groups.values())])
assert len(ix)==1000
ix=torch.tensor(ix,device=device)
def pooled(x):return x.float().mean((2,3))
pool={n:torch.cat([pooled(a) for a in features[n].split(64)]) for n in names}
from models import Reverse, DomainModel, Mixer
def evaluate(model,kind,split,spatial=False):
    model.eval();pred=[];dom=[]
    with torch.inference_mode():
        for x in (features[split] if spatial else pool[split]).split(64):
            if spatial:z=model(x)
            else:
                z,d=model(x,'eval',0);dom.extend(d.argmax(1).cpu().tolist())
            pred.extend(z.argmax(1).cpu().tolist())
    y=labels[split].cpu().numpy();pred=np.array(pred)
    masks={'all':np.ones(len(y),bool)}
    for domain in ['real','synthetic']:
        for pattern in ['line','infill']:
            masks[domain+'_'+pattern]=np.array([r['domain']==domain and r['pattern']==pattern for r in data[split]])
    for group,mask in masks.items():
        if not mask.any():continue
        m=metrics(y[mask],pred[mask])
        domainacc=None if spatial else float(np.mean(np.array(dom)[mask]==np.array([r['domain']=='synthetic' for r in data[split]])[mask]))
        yield dict(group=group,n=m['n'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy'],domain_accuracy=domainacc if kind in ('dann','auxiliary') else None,precision=m['precision'],recall=m['recall'],confusion=m['confusion'])
records=[];logs=[]
start=time.perf_counter()
for seed in [151,152,153]:
    for kind,grid in [('pooled',0),('static',4),('attention',4),('static',7),('attention',7)]:
        torch.manual_seed(seed)
        model=(nn.Sequential(nn.LayerNorm(960),nn.Linear(960,3)) if kind=='pooled' else Mixer(grid,kind)).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        order=np.random.default_rng(seed).integers(0,2000,size=(100,32))
        for step,indices in enumerate(order):
            opt.zero_grad(set_to_none=True)
            x=pool['real_fit'][indices] if kind=='pooled' else features['real_fit'][indices].float()
            z=model(x);loss=F.cross_entropy(z,labels['real_fit'][indices]);loss.backward();opt.step()
            logs.append(dict(experiment='fusion',seed=seed,method=kind,grid=grid,step=step+1,loss=float(loss.detach())))
        # Wrap pooled head in the same interface used by spatial models.
        model.eval()
        with torch.inference_mode():
            xx=pool['evaluation'] if kind=='pooled' else features['evaluation']
            pred=torch.cat([model(a.float()) for a in xx.split(64)]).argmax(1).cpu().numpy()
        m=metrics(labels['evaluation'].cpu().numpy(),pred)
        for key in ['all','line','infill']:
            mask=np.ones(len(pred),bool) if key=='all' else np.array([r['pattern']==key for r in data['evaluation']])
            v=metrics(labels['evaluation'].cpu().numpy()[mask],pred[mask])
            records.append(dict(experiment='fusion',seed=seed,method=kind,grid=grid,split='evaluation',group=key,n=v['n'],accuracy=v['accuracy'],macro_f1=v['macro_f1'],balanced_accuracy=v['balanced_accuracy'],domain_accuracy=None,precision=v['precision'],recall=v['recall'],confusion=v['confusion'],parameters=sum(p.numel() for p in model.parameters()),updates=100))
        print('fusion',seed,kind,grid,flush=True)
    for method in ['real_full','real_fixed','mixed','dann','auxiliary']:
        torch.manual_seed(seed)
        model=DomainModel().to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        gen=np.random.default_rng(seed)
        realpool=pool['real_fit'][ix];realy=labels['real_fit'][ix]
        mixed=method in ['mixed','dann','auxiliary']
        for step in range(100):
            opt.zero_grad(set_to_none=True)
            if mixed:
                ri=gen.integers(0,1000,16);si=gen.integers(0,1000,16)
                x=torch.cat([realpool[ri],pool['synthetic_fit'][si]])
                y=torch.cat([realy[ri],labels['synthetic_fit'][si]])
                dy=torch.tensor([0]*16+[1]*16,device=device)
            else:
                n=2000 if method=='real_full' else 1000
                ri=gen.integers(0,n,32)
                x=pool['real_fit'][ri] if method=='real_full' else realpool[ri]
                y=labels['real_fit'][ri] if method=='real_full' else realy[ri]
                dy=torch.zeros(32,dtype=torch.long,device=device)
            z,d=model(x,method,.1)
            loss=F.cross_entropy(z,y)
            if method in ['dann','auxiliary']:loss=loss+F.cross_entropy(d,dy)
            loss.backward();opt.step()
            logs.append(dict(experiment='domain',seed=seed,method=method,grid=0,step=step+1,loss=float(loss.detach())))
        for split in ['validation','evaluation','synthetic_dev']:
            for v in evaluate(model,method,split):
                records.append(dict(experiment='domain',seed=seed,method=method,grid=0,split=split,**v,parameters=sum(p.numel() for p in model.parameters()),updates=100))
        print('domain',seed,method,flush=True)
for folder,exp in [('limitation1','fusion'),('limitation2','domain')]:
    out=R/folder
    rs=[r for r in records if r['experiment']==exp]
    dump(out/'results.json',rs)
    table(out/'training_log.csv',[r for r in logs if r['experiment']==exp])
    flat=[{k:v for k,v in r.items() if k not in ['precision','recall','confusion']} for r in rs]
    table(out/'results.csv',flat)
dump(R/'training_runtime.json',dict(seconds=time.perf_counter()-start,device=device,torch=torch.__version__,seeds=[151,152,153],updates=100,batch=32,optimizer='AdamW lr .001',backbone='Frozen ImageNet MobileNetV3-Large features',domain_weight=.1,selection='Fixed settings, no official test selection'))
