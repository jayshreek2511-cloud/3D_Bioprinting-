"""Matched learning trials on the newly rendered synthetic manifest."""
import csv,json,time,argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import sys
SOURCE=Path(__file__).resolve().parents[2]/'research_trials'
sys.dont_write_bytecode=True
sys.path.insert(0,str(SOURCE/'scripts'))
from train_official import metrics,seed_all,block,read,LABELS,DEVICE


R=Path(__file__).resolve().parents[1]

class Shared(nn.Module):
    def __init__(self):
        super().__init__()
        self.body=nn.Sequential(block(3,24),block(24,48),block(48,64))
        self.project=nn.Sequential(nn.AdaptiveAvgPool2d((4,4)),nn.Flatten(),nn.Linear(1024,96),nn.ReLU())
        self.cls=nn.Linear(96,3)
        self.pattern_embedding=nn.Embedding(2,96)
        self.specialists=nn.ModuleList([nn.Linear(96,3),nn.Linear(96,3)])
        self.width=nn.Linear(96,1)
        self.coverage=nn.Linear(96,1)
        self.mask=nn.Conv2d(64,1,1)
        self.ordinal=nn.Linear(96,2)

    def forward(self,x,pattern,task):
        spatial=self.body(x)
        vec=self.project(spatial)
        if task=='conditioned':
            logits=self.cls(vec+self.pattern_embedding(pattern))
        elif task=='specialists':
            logits=torch.stack([layer(vec) for layer in self.specialists],1)[torch.arange(len(x),device=x.device),pattern]
        elif task=='ordinal':
            raw=self.ordinal(vec)
            logits=torch.stack([raw[:,0],raw[:,0]-F.softplus(raw[:,1])],1)
        else:
            logits=self.cls(vec)
        return logits,vec,spatial


def predict(val,task):
    if task!='ordinal':
        return val.argmax(1)
    p=val.sigmoid()
    return torch.stack([p[:,0]-p[:,1],1-p[:,0],p[:,1]],1).argmax(1)


def loss_class(logits,actual,task):
    if task!='ordinal':
        return F.cross_entropy(logits,actual)
    ranks=torch.tensor([1,0,2],device=actual.device)[actual]
    target=torch.stack([ranks>=1,ranks>=2],1).float()
    return F.binary_cross_entropy_with_logits(logits,target)


def mean_distance(vec,a,b):
    if len(a)==0:
        return None
    return float((1-F.cosine_similarity(vec[a],vec[b])).mean())


def ridge(train, ln, dev, dn):
    if len(ln)<3 or len(dn)==0:
        return None
    x=np.pad(train,((0,0),(0,1)),constant_values=1.)
    y=np.pad(dev,((0,0),(0,1)),constant_values=1.)
    coef=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@ln)
    return float(np.abs(y@coef-dn).mean())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--class-balanced',action='store_true')
    parser.add_argument('tasks',nargs='*')
    args=parser.parse_args()
    specs=['base','width','pattern_geometry','mask','ordinary_aug','controlled','pair_consistency',
           'ordinal','conditioned','specialists']
    rows=json.loads((SOURCE/'manifests/synthetic_dataset.json').read_text())
    states=defaultdict(dict)
    for i,r in enumerate(rows):
        states[(r['bake_id'],r['frame_id'])][r['appearance_id']]=i
    seen=set()
    matched=[]
    for r in states.values():
        if not {'base','color'}<=r.keys():
            continue
        base=rows[r['base']]
        key=(base['partition'],base['geometry_id'])
        if key not in seen:
            seen.add(key)
            matched.append(r)
    fit=[p for p in matched if rows[p['base']]['partition']=='train']
    dev=[p for p in matched if rows[p['base']]['partition']=='development']
    if not fit or not dev:
        raise RuntimeError('No validated matched disjoint geometry sets')
    X=np.stack([np.asarray(Image.open(SOURCE/r['image_path']).convert('RGB')) for r in rows])
    array=torch.as_tensor(X,device=DEVICE).permute(0,3,1,2)
    classes=torch.tensor([LABELS.index(r['nominal_class']) for r in rows],device=DEVICE)
    pattern=torch.tensor([int(r['pattern']=='infill') for r in rows],device=DEVICE)
    widths=torch.tensor([next((x for x in (r['station_widths'][1],r['station_widths'][0],
                                          r['station_widths'][2]) if x is not None),0)
                         for r in rows],device=DEVICE)
    covers=torch.tensor([r['local_coverage'] for r in rows],device=DEVICE)
    masks={}
    for r in rows:
        path=r['buffer_path']
        if path not in masks:
            with np.load(SOURCE/path) as b:
                masks[path]=(b['depth']>0).astype(np.float32)
    mask=torch.as_tensor(np.stack([masks[r['buffer_path']] for r in rows]),device=DEVICE)[:,None]
    mask=F.interpolate(mask,size=(16,16),mode='area')
    unofficial=read(SOURCE/'manifests/official_development.csv')
    real_ids=[i for i,r in enumerate(unofficial) if r['partition']=='development' and r['domain']=='real']
    real_np=np.load(SOURCE/'results/official_pixels.npy',mmap_mode='r')[real_ids]
    real=torch.as_tensor(real_np,device=DEVICE).permute(0,3,1,2).float()/255.
    real_pat=torch.tensor([int(unofficial[i]['pattern']=='infill') for i in real_ids],device=DEVICE)
    real_y=np.array([LABELS.index(unofficial[i]['extrusion_class']) for i in real_ids])
    fit_base=[p['base'] for p in fit]
    dev_base=[p['base'] for p in dev]
    color_a=[p['base'] for p in dev]
    color_b=[p['color'] for p in dev]
    held=[p['held_palette'] for p in dev if 'held_palette' in p]
    fixed=defaultdict(list)
    for i in dev_base:
        r=rows[i]
        if r['transition_status']=='steady':
            fixed[r['frame_id']].append(i)
    geom_a,geom_b=[],[]
    for items in fixed.values():
        items.sort(key=lambda i:rows[i]['emitter_scale'])
        if len(items)>2:
            geom_a.append(items[0])
            geom_b.append(items[-1])
    data_manifest=dict(fit_base_image_ids=[rows[i]['image_id'] for i in fit_base],
                       dev_base_image_ids=[rows[i]['image_id'] for i in dev_base],
                       provisional_real_image_ids=[unofficial[i]['image_id'] for i in real_ids])
    (R/'manifests/learning_matched.json').write_text(json.dumps(data_manifest,indent=2))
    for task in args.tasks or specs:
        if task not in specs:
            raise ValueError(task)
        job=task+'_balanced' if args.class_balanced else task
        if args.epochs!=12: job+=f'_ep{args.epochs}'
        start=time.perf_counter()
        seed_all(args.seed)
        net=Shared().to(DEVICE)
        opt=torch.optim.Adam(net.parameters(),lr=.001)
        scaler=torch.amp.GradScaler('cuda',enabled=DEVICE.type=='cuda')
        best=-1
        history=[]
        updates=0
        for epoch in range(args.epochs):
            net.train()
            loss_sum=0.
            batches=0
            if args.class_balanced:
                group_labels=[LABELS.index(rows[p["base"]]["nominal_class"]) for p in fit]
                pools=[torch.tensor([i for i,c in enumerate(group_labels) if c==j]) for j in range(3)]
                counts=[len(fit)//3+(j<len(fit)%3) for j in range(3)]
                sequence=torch.cat([p[torch.randint(len(p),(count,))] for p,count in zip(pools,counts)])
                sequence=sequence[torch.randperm(len(sequence))]
            else:
                sequence=torch.randperm(len(fit))
            for block_ids in sequence.split(32):
                group=[fit[i] for i in block_ids.tolist()]
                a=[p['base'] for p in group]
                b=[p['color'] if task in ('controlled','pair_consistency') else p['base'] for p in group]
                idx=a+b
                X=array[idx].float()/255.
                if task=='ordinary_aug':
                    X[len(a):]=torch.clamp(X[len(a):].flip(-1)*torch.rand(len(a),3,1,1,device=DEVICE).mul(.6).add(.7),0,1)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type,enabled=DEVICE.type=='cuda',dtype=torch.float16):
                    out,emb,spatial=net(X,pattern[idx],task)
                    l=loss_class(out,classes[idx],task)
                    eligible=widths[idx]>0
                    if task in ('width','pattern_geometry') and eligible.any():
                        l=l+.5*F.smooth_l1_loss(net.width(emb).squeeze(1)[eligible],widths[idx][eligible]/30)
                    if task=='pattern_geometry' and (infill:=pattern[idx]==1).any():
                        l=l+.5*F.smooth_l1_loss(net.coverage(emb).squeeze(1)[infill],covers[idx][infill])
                    if task=='mask':
                        l=l+.35*F.binary_cross_entropy_with_logits(net.mask(spatial),mask[idx])
                    if task=='pair_consistency':
                        l=l+.75*(1-F.cosine_similarity(emb[:len(a)],emb[len(a):])).mean()
                scaler.scale(l).backward()
                scaler.step(opt)
                scaler.update()
                loss_sum+=l.item()
                batches+=1
                updates+=1
            net.eval()
            with torch.inference_mode():
                dev_logits=torch.cat([net(array[s].float()/255.,pattern[s],task)[0] for s in
                                      np.array_split(dev_base,max(1,(len(dev_base)+63)//64))])
                score=metrics(classes[dev_base].cpu().numpy(),predict(dev_logits,task).cpu().numpy())
            history.append(dict(epoch=epoch+1,loss=loss_sum/batches,**score))
            if score['macro_f1']>best:
                best=score['macro_f1']
                best_epoch=epoch+1
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                torch.save({'model':state,'optimizer':opt.state_dict(),'amp_scaler':scaler.state_dict(),
                            'epoch':best_epoch,'seed':args.seed},R/f'checkpoints/G_{job}_{args.seed}.pt')
        net.load_state_dict(state)
        net.eval()
        with torch.inference_mode():
            logits,features=[],[]
            for ids in torch.arange(len(rows),device=DEVICE).split(96):
                o,v,_=net(array[ids].float()/255.,pattern[ids],task)
                logits.append(predict(o,task))
                features.append(v)
            pred=torch.cat(logits).cpu().numpy()
            vec=torch.cat(features)
            real_pred=torch.cat([predict(net(x,p,task)[0],task) for x,p in
                                 zip(real.split(64),real_pat.split(64))]).cpu().numpy()
        y=classes.cpu().numpy()
        features=vec.cpu().numpy()
        tw=[i for i in fit_base if widths[i].item()>0]
        dw=[i for i in dev_base if widths[i].item()>0]
        tc=[i for i in fit_base if rows[i]['pattern']=='infill']
        dc=[i for i in dev_base if rows[i]['pattern']=='infill']
        steady=[i for i in dev_base if rows[i]['transition_status']=='steady']
        post=[i for i in dev_base if rows[i]['transition_status']=='post_step']
        singular=np.linalg.svd(features[dev_base]-features[dev_base].mean(0),compute_uv=False)
        mass=singular[singular>0]
        normalized=mass/mass.sum() if mass.size else mass
        effective_rank=float(np.exp(-(normalized*np.log(normalized)).sum())) if mass.size else 0.
        inp=dict(task=job, fit_policy="class-balanced draws" if args.class_balanced else "one draw per geometry",seed=args.seed,seconds=time.perf_counter()-start,history=history,
                 best_epoch=best_epoch,parameters=sum(p.numel() for p in net.parameters()),updates=updates,
                 fit_geometry_states=len(fit),images_per_epoch=2*len(fit),dev_geometry_states=len(dev),device=str(DEVICE),
                 synthetic_dev=metrics(y[dev_base],pred[dev_base]),
                 held_appearance=metrics(y[held],pred[held]) if held else None,
                 real_dev=metrics(real_y,real_pred),steady_dev=metrics(y[steady],pred[steady]),
                 post_step_dev=metrics(y[post],pred[post]),
                 same_geometry_cosine_distance=mean_distance(vec,color_a,color_b),
                 extremal_scale_cosine_distance=mean_distance(vec,geom_a,geom_b),
                 embedding_effective_rank=effective_rank,
                 embedding_dimension_std=float(vec[dev_base].std(dim=0).mean()),
                 width_probe_mae_px=ridge(features[tw],widths[tw].cpu().numpy(),features[dw],widths[dw].cpu().numpy()),
                 infill_local_coverage_probe_mae=ridge(features[tc],covers[tc].cpu().numpy(),features[dc],covers[dc].cpu().numpy()))
        if task=='mask':
            with torch.inference_mode():
                hits=[]
                for ids in np.array_split(dev_base,max(1,(len(dev_base)+31)//32)):
                    _,_,spatial=net(array[ids].float()/255.,pattern[ids],task)
                    p=net.mask(spatial)>0
                    b=mask[ids]>.5
                    hits.extend(((p&b).sum((1,2,3))/(p|b).sum((1,2,3)).clamp_min(1)).cpu().tolist())
                inp['projected_mask_iou_16_grid']=float(np.mean(hits))
        (R/f'results/G_{job}_{args.seed}.json').write_text(json.dumps(inp,indent=2))
        print(job,args.seed,round(inp['synthetic_dev']['macro_f1'],3),round(inp['real_dev']['macro_f1'],3),flush=True)


if __name__=='__main__':
    main()



