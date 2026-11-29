"""Train small, fixed-manifest PyTorch classification screens."""
import argparse
from collections import Counter
import csv,json,random,sys,time,hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

R=Path(__file__).resolve().parents[1]
CFG=json.loads((R/'configs/trials.json').read_text())
LABELS=['good','under','over']
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def read(path):
    with path.open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def block(inp,out):
    return nn.Sequential(nn.Conv2d(inp,out,3,padding=1),nn.ReLU(),nn.MaxPool2d(2))


class Hybrid(nn.Module):
    def __init__(self):
        super().__init__()
        self.features=nn.Sequential(block(3,32),block(32,48),block(48,64),nn.AvgPool2d(2))
        self.position=nn.Parameter(torch.zeros(1,64,64))
        self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(64,4,128,batch_first=True,
                                              norm_first=True, dropout=.1),2,enable_nested_tensor=False)
        self.head=nn.Linear(64,3)

    def forward(self,x):
        tokens=self.features(x).flatten(2).transpose(1,2)
        return self.head(self.encoder(tokens+self.position).mean(1))


def model(name):
    if name=='B01':
        return nn.Sequential(block(3,32),block(32,64),block(64,128),nn.Flatten(),
                             nn.Linear(32768,128),nn.ReLU(),nn.Dropout(.5),nn.Linear(128,3))
    if name=='B02':
        weights=R/'checkpoints/resnet18-f37072fd.pth'
        if not hashlib.sha256(weights.read_bytes()).hexdigest().startswith('f37072fd'):
            raise ValueError('Unexpected official ResNet18 checkpoint hash')
        net=resnet18()
        net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
        net.fc=nn.Linear(512,3)
        return net
    if name=='B03':
        return nn.Linear(384,3)
    if name=='B04':
        return Hybrid()
    return nn.Sequential(block(3,24),block(24,48),block(48,64),nn.AdaptiveAvgPool2d((4,4)),
                         nn.Flatten(),nn.Linear(1024,3))


def metrics(act,pred):
    matrix=np.bincount(3*act+pred,minlength=9).reshape(3,3)
    diagonal=np.diag(matrix)
    precision=diagonal/np.maximum(1,matrix.sum(0))
    recall=diagonal/np.maximum(1,matrix.sum(1))
    f1=2*diagonal/np.maximum(1,matrix.sum(0)+matrix.sum(1))
    return dict(n=len(act),accuracy=float(diagonal.sum()/max(1,len(act))),macro_f1=float(f1.mean()),
                balanced_accuracy=float(recall.mean()),precision=precision.tolist(),recall=recall.tolist(),
                good_to_over=float(matrix[0,2]/max(1,matrix[0].sum())),
                defective_to_good=float(matrix[1:,0].sum()/max(1,matrix[1:].sum())),confusion=matrix.tolist())


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.set_num_threads(4)


def dinos(pixels):
    cache=R/'results/dino_features.npy'
    if cache.exists():
        return torch.as_tensor(np.load(cache),device=DEVICE)
    source=R/'checkpoints/dinov2_source'
    if not source.is_dir():
        raise FileNotFoundError('Official DINOv2 source checkout missing')
    sys.path.insert(0,str(source))
    from dinov2.models.vision_transformer import vit_small
    enc=vit_small(patch_size=14,init_values=1.,img_size=518,block_chunks=0)
    state=torch.load(R/'checkpoints/dinov2_vits14_pretrain.pth',map_location='cpu',weights_only=True)
    enc.load_state_dict(state)
    enc.to(DEVICE).eval()
    feature=[]
    with torch.inference_mode():
        for batch in pixels.split(64):
            x=F.interpolate(batch.float()/255,(126,126),mode='bilinear',align_corners=False)
            feature.append(enc(normalize(x)).cpu().numpy())
    features=np.concatenate(feature)
    np.save(cache,features)
    return torch.as_tensor(features,device=DEVICE)


def normalize(x):
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+')
    p.add_argument('--epochs',type=int,default=CFG['initial_epoch_cap'])
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    rows=read(R/'manifests/official_development.csv')
    pixels=torch.as_tensor(np.load(R/'results/official_pixels.npy'),device=DEVICE).permute(0,3,1,2)
    y=torch.tensor([LABELS.index(r['extrusion_class']) for r in rows],device=DEVICE)
    fit=torch.tensor([i for i,r in enumerate(rows) if r['partition']=='train'],device=DEVICE)
    dev=torch.tensor([i for i,r in enumerate(rows) if r['partition']=='development'],device=DEVICE)
    for name in a.models:
        start=time.perf_counter()
        seed_all(a.seed)
        try:
            net=model(name).to(DEVICE)
            if name=='B03':
                data=dinos(pixels)
            elif name in ('D02','D03','D04','D05','D06'):
                data=torch.as_tensor(np.load(R/f'results/{name}_pixels.npy'),device=DEVICE).permute(0,3,1,2)
            else:
                data=pixels
            opt=torch.optim.Adam(net.parameters(),lr=.0003 if name=='B02' else .001)
            scaler=torch.amp.GradScaler('cuda',enabled=DEVICE.type=='cuda')
            best=-1.
            history=[]
            fitset=fit
            if name=='D07':
                strata=np.array([(r['domain'],r['pattern'],r['extrusion_class']) for r in rows])
                count=Counter()
                for r in read(R.parent/'research_audit/manifests/dataset_counts.csv'):
                    if r['split']=='train':
                        count[(r['domain'],r['pattern'],r['class'])]+=int(r['count'])
                w=torch.tensor([count[tuple(strata[i])] for i in fit.tolist()],device=DEVICE,dtype=torch.float32)
                fitset=fit[torch.multinomial(w,len(fit),replacement=True)]
            actual=y[dev].cpu().numpy()
            selection=dev.cpu().numpy()
            def prepare(b):
                x=data[b].float()
                if name!='B03':
                    x=x/255.
                return normalize(x) if name=='B02' else x
            for epoch in range(a.epochs):
                net.train()
                total=0.
                if name=='D07':
                    fitset=fit[torch.multinomial(w,len(fit),replacement=True)]
                for b in fitset[torch.randperm(len(fitset),device=DEVICE)].split(CFG['batch_size']):
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=DEVICE.type,enabled=DEVICE.type=='cuda',dtype=torch.float16):
                        loss=F.cross_entropy(net(prepare(b)),y[b])
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    total+=loss.detach().item()*len(b)
                net.eval()
                with torch.no_grad(), torch.autocast(device_type=DEVICE.type,enabled=DEVICE.type=='cuda',dtype=torch.float16):
                    pred=torch.cat([net(prepare(b)).argmax(1) for b in dev.split(128)]).cpu().numpy()
                score=metrics(actual,pred)
                history.append(dict(epoch=epoch+1,loss=total/len(fit),**score))
                print(name,a.seed,epoch+1,round(score['macro_f1'],4),flush=True)
                key=f'{name}_{a.seed}'
                if score['macro_f1']>best:
                    best=score['macro_f1']
                    best_epoch=epoch
                    subset={}
                    for field,value in [('domain','real'),('domain','synthetic'),('pattern','line'),('pattern','infill')]:
                        mask=np.array([rows[i][field]==value for i in selection])
                        subset[value]=metrics(actual[mask],pred[mask])
                    mask=np.array([rows[i]['near_train_dhash_le3']=='0' for i in selection])
                    subset['dhash_excluded']=metrics(actual[mask],pred[mask])
                    best_report=dict(best_epoch=epoch+1, metrics=score,subgroup=subset)
                    torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'amp_scaler':scaler.state_dict(),
                                'epoch':epoch+1,'seed':a.seed,'cpu_rng':torch.get_rng_state()},R/f'checkpoints/{key}.pt')
                    with (R/f'results/{key}_predictions.csv').open('w',newline='') as stream:
                        writer=csv.writer(stream)
                        writer.writerow(['image_id','actual','predicted'])
                        writer.writerows((rows[i]['image_id'],LABELS[j],LABELS[k]) for i,j,k in zip(selection,actual,pred))
                result=dict(name=name,seed=a.seed,parameters=sum(p.numel() for p in net.parameters()),
                            seconds=time.perf_counter()-start,device=str(DEVICE),fit_images=len(fitset),
                            fit_last_epoch_unique=int(fitset.unique().numel()),history=history,**best_report)
                (R/f'results/{key}.json').write_text(json.dumps(result,indent=2))
                if epoch-best_epoch>=CFG['early_stopping_patience']:
                    break
        except Exception as error:
            (R/f'results/{name}_{a.seed}_failure.json').write_text(json.dumps(dict(error=repr(error),seconds=time.perf_counter()-start)))
            print(f'{name} failed: {error!r}',flush=True)


if __name__=='__main__':
    main()
