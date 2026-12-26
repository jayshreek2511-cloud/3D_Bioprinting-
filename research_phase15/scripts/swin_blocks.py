from common import *
import torch,time
from torch import nn
from torch.nn import functional as F
from torchvision.models import swin_t
torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
weight=W/'research_phase8c/weights/swin.pth'
assert sha(weight)=='704ceda373461b0a224fcdddd75cd2a5e9f8064512ed47adbddef7f343fd147b'
features={n:torch.from_numpy(np.array(np.load(R/f'cache/{n}.npy',mmap_mode='r'))).to(device) for n in ['real_fit','evaluation','validation']}
data={n:rows(R/f'{n}_roster.csv') for n in features}
ys={n:torch.tensor([LABELS.index(r['extrusion_class']) for r in rs],device=device) for n,rs in data.items()}
class SwinFusion(nn.Module):
    def __init__(self,pretrained):
        super().__init__()
        base=swin_t()
        if pretrained:base.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
        self.blocks=base.features[1]
        self.project=nn.Linear(960,96)
        self.norm=nn.LayerNorm(96)
        self.head=nn.Linear(96,3)
    def forward(self,x):
        x=self.project(x.float().permute(0,2,3,1))
        x=self.blocks(x)
        return self.head(self.norm(x).mean((1,2)))
records=[];logs=[];start=time.perf_counter()
for seed in [151,152,153]:
    for pretrained in [False,True]:
        torch.manual_seed(seed)
        model=SwinFusion(pretrained).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.001)
        order=np.random.default_rng(seed).integers(0,2000,size=(100,32))
        model.train()
        for step,ix in enumerate(order):
            opt.zero_grad(set_to_none=True)
            z=model(features['real_fit'][ix]);loss=F.cross_entropy(z,ys['real_fit'][ix]);loss.backward()
            if step==0:
                assert model.project.weight.grad is not None and model.blocks[0].attn.qkv.weight.grad is not None
                print('shape',tuple(z.shape),'gradient verified',flush=True)
            opt.step()
            logs.append(dict(seed=seed,pretrained=pretrained,step=step+1,loss=float(loss.detach())))
        model.eval()
        for split in ['validation','evaluation']:
            with torch.inference_mode():
                p=torch.cat([model(x) for x in features[split].split(64)]).argmax(1).cpu().numpy()
            y=ys[split].cpu().numpy()
            for group in ['all','line','infill']:
                mask=np.ones(len(y),bool) if group=='all' else np.array([r['pattern']==group for r in data[split]])
                if not mask.any():continue
                v=metrics(y[mask],p[mask])
                records.append(dict(seed=seed,pretrained=pretrained,split=split,group=group,**v,parameters=sum(p.numel() for p in model.parameters()),updates=100))
        table(R/'limitation1/swin_block_training.csv',logs)
        dump(R/'limitation1/swin_block_results.json',records)
        print(seed,pretrained,flush=True)
dump(R/'limitation1/swin_block_protocol.json',dict(grid=[7,7],projection=[960,96],blocks='TorchVision Swin-T first stage, unshifted and shifted window blocks',pretrained_sha256=sha(weight),seeds=[151,152,153],updates=100,batch=32,lr=.001,backbone='Frozen MobileNetV3-Large',seconds=time.perf_counter()-start))
