"""Train reproducible ResNet18 baseline replications using the immutable Phase 3 assignment."""
import argparse,csv,hashlib,json,time,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import resnet18
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
P3=ROOT.parent/'research_trials'
sys.dont_write_bytecode=True
sys.path.insert(0,str(P3/'scripts'))
from train_official import metrics,seed_all,normalize
CLASSES=['good','under','over']
CFG=json.loads((ROOT/'configs/main.json').read_text())
DEVICE=torch.device('cuda')
def verified_backbone(scratch=False):
    model=resnet18()
    if not scratch:
        weights=P3/'checkpoints/resnet18-f37072fd.pth'
        if hashlib.sha256(weights.read_bytes()).hexdigest()!='f37072fd47e89c5e827621c5baffa7500819f7896bbacac160b1a16c560e07ec'.replace('cc','cc'):
            digest=hashlib.sha256(weights.read_bytes()).hexdigest()
        if digest!='f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec':
            raise ValueError('ResNet18 weights failed source hash')
        model.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    return model


def official():
    with (P3/'manifests/official_development.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    pixels=torch.as_tensor(np.load(P3/'results/official_pixels.npy'),device=DEVICE).permute(0,3,1,2)
    labels=torch.tensor([CLASSES.index(r['extrusion_class']) for r in rows],device=DEVICE)
    return rows,pixels,labels


def normal_batch(x):
    return normalize(x.float()/255.)


def subgroup(rows,selection,actual,pred):
    scores={}
    for key,field in [('real','domain'),('synthetic','domain'),('line','pattern'),('infill','pattern')]:
        mask=np.array([rows[i][field]==key for i in selection])
        if mask.any():
            scores[key]=metrics(actual[mask],pred[mask])
    flag=np.array([rows[i].get('near_train_dhash_le3')=='0' for i in selection])
    if flag.any():
        scores['dhash_excluded']=metrics(actual[flag],pred[flag])
    return scores


def run(mode,seed,cap,rows,x,y,tag=None):
    seed_all(seed)
    lr=.001 if mode=='B03' else .0003
    net=verified_backbone(mode=='B03')
    net.fc=nn.Linear(512,3)
    frozen=[]
    if mode in ('B04','B05'):
        names=['conv1','bn1','layer1','layer2','layer3']+(['layer4'] if mode=='B04' else [])
        frozen=[getattr(net,n) for n in names]
        for module in frozen:
            module.requires_grad_(False)
    net=net.to(DEVICE)
    trainable=[p for p in net.parameters() if p.requires_grad]
    opt=torch.optim.Adam(trainable,lr=lr)
    scaler=torch.amp.GradScaler('cuda')
    fit=torch.tensor([i for i,r in enumerate(rows) if r['partition']=='train'],device=DEVICE)
    dev=torch.tensor([i for i,r in enumerate(rows) if r['partition']=='development'],device=DEVICE)
    ydev=y[dev].cpu().numpy()
    selected=dev.tolist()
    tag=tag or f'{mode}_{seed}'
    best=-1
    best6=-1
    history=[]
    updates=0
    start=time.perf_counter()
    for epoch in range(cap):
        net.train()
        for f in frozen:
            f.eval()
        loss_total=0.
        for idx in fit[torch.randperm(len(fit),device=DEVICE)].split(128):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=F.cross_entropy(net(normal_batch(x[idx])),y[idx])
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_total+=loss.item()*len(idx)
            updates+=1
        net.eval()
        tic=time.perf_counter()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
            pred=torch.cat([net(normal_batch(x[idx])).argmax(1) for idx in dev.split(128)]).cpu().numpy()
        inf=time.perf_counter()-tic
        s=metrics(ydev,pred)
        now=dict(epoch=epoch+1,loss=loss_total/len(fit),seconds=time.perf_counter()-start,**s)
        history.append(now)
        snapshot=dict(best_epoch=epoch+1,metrics=s,subgroups=subgroup(rows,selected,ydev,pred),inference_seconds=inf)
        if epoch<6 and s['macro_f1']>best6:
            best6=s['macro_f1']
            first6=snapshot
        if s['macro_f1']>best:
            best=s['macro_f1']
            selected_epoch=epoch
            best_result=snapshot
            torch.save({'model':net.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,
                        'seed':seed,'scaler':scaler.state_dict()},ROOT/'checkpoints'/f'{tag}.pt')
            with (ROOT/'results'/f'{tag}_pred.csv').open('w',newline='') as stream:
                w=csv.writer(stream)
                w.writerow(['image_id','actual','predicted'])
                w.writerows((rows[i]['image_id'],CLASSES[a],CLASSES[b]) for i,a,b in zip(selected,ydev,pred))
        if epoch+1==6 and mode=='B06':
            short=dict(mode='B01',seed=seed,history=history.copy(),fit_images=len(fit),updates=updates,
                       seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in net.parameters()),
                       trainable=sum(p.numel() for p in trainable),**first6)
            (ROOT/'results'/f'B01_{seed}.json').write_text(json.dumps(short,indent=2))
        if (epoch+1)%3==0:
            print(tag,epoch+1,round(s['macro_f1'],4),flush=True)
        if epoch>=5 and epoch-selected_epoch>=CFG['early_stop_patience']:
            break
    result=dict(mode=mode,seed=seed,history=history,fit_images=len(fit),updates=updates,
                seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in net.parameters()),
                trainable=sum(p.numel() for p in trainable),**best_result)
    (ROOT/'results'/f'{tag}.json').write_text(json.dumps(result,indent=2))
    print(tag,best_result['best_epoch'],round(best_result['metrics']['macro_f1'],4),result['seconds'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--seed',type=int)
    p.add_argument('modes',nargs='*',default=['B06','B03','B04','B05'])
    args=p.parse_args()
    rows,x,y=official()
    for mode in args.modes:
        for seed in ([args.seed] if args.seed else ([42] if args.smoke else [42,43,44])):
            run(mode,seed,1 if args.smoke else 30,rows,x,y,f'smoke_{mode}_{seed}' if args.smoke else None)

