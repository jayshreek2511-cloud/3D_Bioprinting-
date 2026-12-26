from common import *
from models import Mixer
import torch,time
from torchvision.models import mobilenet_v3_large
from PIL import Image
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
rng=np.random.default_rng(1504)
fit=rows(R/'real_fit_roster.csv');dev=rows(R/'evaluation_roster.csv')
fit=[fit[i] for i in rng.choice(len(fit),500,replace=False)]
dev=[dev[i] for i in rng.choice(len(dev),120,replace=False)]
root=W/'research_audit/raw_data/extracted'
def load(rs):
    imgs=[]
    for r in rs:
        with Image.open(root/r['relative_path']) as im:imgs.append(np.asarray(im.convert('RGB')).copy())
    x=torch.from_numpy(np.stack(imgs)).float().permute(0,3,1,2).to(device)/255
    x=(x-torch.tensor([.485,.456,.406],device=device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    return x,torch.tensor([LABELS.index(r['extrusion_class']) for r in rs],device=device)
x,y=load(fit);q,qy=load(dev)
weight=W/'research_phase8c/weights/mobile.pth'
assert sha(weight)=='8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04'
class Hybrid(nn.Module):
    def __init__(self,trainable):
        super().__init__()
        base=mobilenet_v3_large();base.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
        self.features=base.features
        self.features.requires_grad_(trainable)
        self.trainable=trainable
        self.mix=Mixer(4,'attention')
    def forward(self,x):
        return self.mix(self.features(x))
results=[];start=time.perf_counter()
for seed in [151,152,153]:
    for trainable in [False,True]:
        torch.manual_seed(seed);m=Hybrid(trainable).to(device)
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
        order=np.random.default_rng(seed).integers(0,len(y),size=(50,16))
        for indices in order:
            m.train()
            if not trainable:m.features.eval()
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x[indices]),y[indices]);loss.backward();opt.step()
        m.eval()
        with torch.inference_mode():
            pred=torch.cat([m(v) for v in q.split(16)]).argmax(1).cpu().numpy()
            for _ in range(10):m(q[:1])
            if device=='cuda':torch.cuda.synchronize()
            times=[]
            for _ in range(30):
                if device=='cuda':torch.cuda.synchronize()
                t=time.perf_counter();m(q[:1])
                if device=='cuda':torch.cuda.synchronize()
                times.append((time.perf_counter()-t)*1000)
        v=metrics(qy.cpu().numpy(),pred)
        results.append(dict(seed=seed,backbone_trainable=trainable,n=v['n'],accuracy=v['accuracy'],macro_f1=v['macro_f1'],parameters=sum(p.numel() for p in m.parameters()),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),mean_ms=float(np.mean(times)),p95_ms=float(np.quantile(times,.95)),updates=50))
        table(R/'limitation1/backbone_ablation.csv',results)
        print(seed,trainable,flush=True)
dump(R/'limitation1/backbone_protocol.json',dict(seed=1504,training=500,development=120,optimization_seeds=[151,152,153],updates=50,batch=16,lr=.001,latency='resident inputs, synchronized batch 1, 10 warmups and 30 repetitions',seconds=time.perf_counter()-start))
