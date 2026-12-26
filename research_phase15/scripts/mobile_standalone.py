from common import *
import torch,time
from torch import nn
from torch.nn import functional as F
from torchvision.models import mobilenet_v3_large
torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
weight=W/'research_phase8c/weights/mobile.pth'
assert sha(weight)=='8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04'
fit=rows(R/'real_fit_roster.csv');ev=rows(R/'evaluation_roster.csv')
def features(n):
    x=torch.from_numpy(np.array(np.load(R/f'cache/{n}.npy',mmap_mode='r'))).to(device)
    return torch.cat([v.float().mean((2,3)) for v in x.split(64)])
x=features('real_fit');q=features('evaluation')
y=torch.tensor([LABELS.index(r['extrusion_class']) for r in fit],device=device)
qy=np.array([LABELS.index(r['extrusion_class']) for r in ev])
records=[];logs=[];start=time.perf_counter()
for seed in [151,152,153]:
    torch.manual_seed(seed)
    base=mobilenet_v3_large();base.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
    base.classifier[-1]=nn.Linear(1280,3)
    head=base.classifier.to(device)
    opt=torch.optim.AdamW(head.parameters(),lr=.001)
    head.train()
    for step,ix in enumerate(np.random.default_rng(seed).integers(0,2000,size=(100,32))):
        opt.zero_grad(set_to_none=True);loss=F.cross_entropy(head(x[ix]),y[ix]);loss.backward();opt.step()
        logs.append(dict(seed=seed,step=step+1,loss=float(loss.detach())))
    head.eval()
    with torch.inference_mode():pred=torch.cat([head(v) for v in q.split(64)]).argmax(1).cpu().numpy()
    for group in ['all','line','infill']:
        mask=np.ones(len(ev),bool) if group=='all' else np.array([r['pattern']==group for r in ev])
        records.append(dict(seed=seed,method='mobilenet_standalone_frozen_features',group=group,**metrics(qy[mask],pred[mask]),trainable_parameters=sum(p.numel() for p in head.parameters()),total_parameters=sum(p.numel() for p in base.parameters()),updates=100))
    print('standalone',seed,flush=True)
dump(R/'limitation1/mobile_standalone.json',records)
table(R/'limitation1/mobile_standalone.csv',[{k:v for k,v in r.items() if k not in ['precision','recall','confusion']} for r in records])
table(R/'limitation1/mobile_standalone_training.csv',logs)
dump(R/'limitation1/mobile_standalone_protocol.json',dict(seeds=[151,152,153],updates=100,batch=32,lr=.001,seconds=time.perf_counter()-start,backbone='frozen ImageNet MobileNetV3-Large features; pretrained classifier first layer, replaced final layer; classifier trained',exposure=3200))
