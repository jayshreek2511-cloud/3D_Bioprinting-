from common import *
from models import DomainModel
import torch,time
from torch.nn import functional as F
from collections import defaultdict
torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
names=['real_fit','synthetic_fit','validation','evaluation']
data={n:rows(R/f'{n}_roster.csv') for n in names}
x={n:torch.from_numpy(np.array(np.load(R/f'cache/{n}.npy',mmap_mode='r'))).to(device).float().mean((2,3)) for n in names}
y={n:torch.tensor([LABELS.index(r['extrusion_class']) for r in rs],device=device) for n,rs in data.items()}
groups=defaultdict(list)
for i,r in enumerate(data['real_fit']):groups[r['pattern'],r['extrusion_class']].append(i)
rng=np.random.default_rng(1503)
ix=torch.tensor(np.concatenate([rng.choice(g,1000//6+(i<1000%6),replace=False) for i,g in enumerate(groups.values())]),device=device)
records=[];logs=[];start=time.perf_counter()
for weight in [.01,1.]:
    for seed in [151,152,153]:
        torch.manual_seed(seed);m=DomainModel().to(device)
        opt=torch.optim.AdamW(m.parameters(),lr=.001);rng=np.random.default_rng(seed)
        for step in range(100):
            a=rng.integers(0,1000,16);b=rng.integers(0,1000,16)
            xx=torch.cat([x['real_fit'][ix[a]],x['synthetic_fit'][b]])
            yy=torch.cat([y['real_fit'][ix[a]],y['synthetic_fit'][b]])
            dd=torch.tensor([0]*16+[1]*16,device=device)
            opt.zero_grad(set_to_none=True);z,d=m(xx,'dann',weight)
            loss=F.cross_entropy(z,yy)+F.cross_entropy(d,dd);loss.backward();opt.step()
            logs.append(dict(weight=weight,seed=seed,step=step+1,loss=float(loss.detach())))
        m.eval()
        with torch.inference_mode():
            for split in ['validation','evaluation']:
                z,d=m(x[split],'eval',0)
                pred=z.argmax(1).cpu().numpy();truth=y[split].cpu().numpy()
                for group in ['all','line','infill']:
                    mask=np.ones(len(truth),bool) if group=='all' else np.array([r['pattern']==group for r in data[split]])
                    records.append(dict(weight=weight,seed=seed,split=split,group=group,**metrics(truth[mask],pred[mask])))
dump(R/'limitation2/weight_ablation.json',records)
table(R/'limitation2/weight_training.csv',logs)
dump(R/'limitation2/weight_runtime.json',dict(seconds=time.perf_counter()-start,weights=[.01,1.],reference_weight=.1,seeds=[151,152,153],updates=100))
print('Domain weight ablation complete')
