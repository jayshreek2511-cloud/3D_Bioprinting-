"""Shared ResNet18 implementation for matched source, geometry and head comparisons."""
import csv,json,math,random,time,argparse,hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image
import sys
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'research_phase4'/'scripts'))
from baselines import ROOT as P4,P3,DEVICE,CLASSES,verified_backbone,official,normal_batch,metrics,seed_all

ROOT=Path(__file__).resolve().parents[1]
M=ROOT/'manifests'
D=ROOT/'results'
SOURCES=('real','official_synthetic','generated')


def read(path):
    with path.open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


class Data:
    def __init__(self,include_paths=False):
        rows,pixels,labels=official()
        self.rows=[]
        for r in rows:
            self.rows.append(dict(id=r['image_id'],kind='real' if r['domain']=='real' else 'official_synthetic',
                                  pattern=r['pattern'],label=r['extrusion_class'],split=r['partition'],
                                  regime='unavailable',style='base',geometry=None,width=None,coverage=None,area=None))
        raw=json.loads((P3/'manifests/synthetic_dataset.json').read_text())
        lookup={r['image_id']:r for r in raw}
        source=json.loads((P3/'manifests/learning_matched.json').read_text())
        keys={(lookup[i]['bake_id'],lookup[i]['frame_id']) for k in ('fit_base_image_ids','dev_base_image_ids') for i in source[k]}
        selected=[(P3,r,'generated',r['partition']) for r in raw if
                  (r['bake_id'],r['frame_id']) in keys and r['appearance_id'] in ('base','color','held_palette')]
        if include_paths:
            result=json.loads((P4/'manifests/trajectory_dataset.json').read_text())
            selected.extend((P4,r,'new_trajectory',r['partition']) for r in result)
        extra=[]
        projected=[]
        visible=[]
        for root,r,kind,split in selected:
            extra.append(np.asarray(Image.open(root/r['image_path']).convert('RGB')))
            with np.load(root/r['buffer_path']) as b:
                mask=np.uint8(b['depth']>0)*255
            projected.append(np.asarray(Image.fromarray(mask).resize((16,16),Image.Resampling.BOX)).copy())
            vis=None
            if r.get('visible_mask_path'):
                vis=np.asarray(Image.open(root/r['visible_mask_path']).convert('L').resize((16,16),Image.Resampling.BOX))
            visible.append(vis)
            self.rows.append(dict(id=r['image_id'],kind=kind,pattern=r['pattern'],label=r['nominal_class'],split=split,
                                  regime=r['transition_status'],style=r['appearance_id'],geometry=r['geometry_id'],
                                  width=next((r['station_widths'][j] for j in (1,0,2) if r['station_widths'][j] is not None),None),
                                  coverage=r['local_coverage'],area=r['projected_area']))
        self.x=torch.cat([pixels,torch.tensor(np.stack(extra),device=DEVICE).permute(0,3,1,2)])
        self.y=torch.tensor([CLASSES.index(r['label']) for r in self.rows],device=DEVICE)
        self.p=torch.tensor([int(r['pattern']=='infill') for r in self.rows],device=DEVICE)
        self.w=torch.tensor([r['width'] or 0. for r in self.rows],device=DEVICE)/30.
        self.c=torch.tensor([-1. if r['coverage'] is None else r['coverage'] for r in self.rows],device=DEVICE)
        self.area=torch.tensor([-1. if r['area'] is None else r['area']/6400 for r in self.rows],device=DEVICE)
        offset=len(rows)
        self.mask=torch.zeros(len(self.rows),1,16,16,device=DEVICE)
        self.mask[offset:,0]=torch.tensor(np.stack(projected),device=DEVICE).float()/255.
        self.has_visible=torch.zeros(len(self.rows),dtype=torch.bool,device=DEVICE)
        self.visible=torch.zeros_like(self.mask)
        for i,vis in enumerate(visible,offset):
            if vis is not None:
                self.has_visible[i]=True
                self.visible[i,0]=torch.tensor(vis,device=DEVICE).float()/255.
        self.groups=defaultdict(dict)
        for i,r in enumerate(self.rows):
            if r['geometry']:
                self.groups[(r['kind'],r['geometry'],r['split'])].setdefault(r['style'],i)
        self.all_real=[i for i,r in enumerate(self.rows) if r['split']=='development' and r['kind']=='real']
        self.eval={
           'real':self.all_real,
           'real_line':[i for i in self.all_real if self.rows[i]['pattern']=='line'],
           'real_infill':[i for i in self.all_real if self.rows[i]['pattern']=='infill'],
           'official_synthetic':[i for i,r in enumerate(self.rows) if r['split']=='development' and r['kind']=='official_synthetic']}
        for kind,split,name in [('generated','development','p3'),('new_trajectory','held_trajectory','trajectory'),
                                ('new_trajectory','held_appearance','palette')]:
            for style in ('base','held_palette'):
                indices=[p[style] for (k,g,s),p in self.groups.items() if (k,s)==(kind,split) and style in p]
                self.eval[name+'_'+style]=indices
            for regime in ('steady','post_step'):
                self.eval[name+'_'+regime]=[i for i in self.eval[name+'_base'] if self.rows[i]['regime']==regime]
            for pattern in ('line','infill'):
                self.eval[name+'_'+pattern]=[i for i in self.eval[name+'_base'] if self.rows[i]['pattern']==pattern]
        self.primary=self.eval['trajectory_base'] or self.eval['p3_base']
        rng=random.Random(13939763)
        pools=defaultdict(list)
        for i,r in enumerate(self.rows):
            if r['split']=='train' and r['style']=='base' and r['kind'] in SOURCES:
                pools[r['kind'],r['pattern'],r['label']].append(i)
        self.per_cell=min(32,min(map(len,pools.values())))
        self.c_sets={}
        for kind in SOURCES:
            self.c_sets[kind]=[i for k in sorted(pools) if k[0]==kind
                               for i in rng.sample(pools[k],self.per_cell)]
        self.pairs={p['base']:p['color'] for (k,g,s),p in self.groups.items() if s=='train' and
                    {'base','color'}<=p.keys()}
        self.synthetic_fit=list(self.pairs)
        assert len({self.rows[i]['geometry'] for i in self.synthetic_fit})==len(self.synthetic_fit)
        self.draw_real=self.c_sets['real']
        if include_paths:
            path= M/'novel_evaluation_sets.json'
        else:
            path=M/'domain_sets.json'
        path.write_text(json.dumps(dict(per_source_per_cell=self.per_cell,
             sources={k:[self.rows[i]['id'] for i in v] for k,v in self.c_sets.items()},
             fit_geometry_ids=[self.rows[i]['id'] for i in self.synthetic_fit],
             evaluations={k:[self.rows[i]['id'] for i in v] for k,v in self.eval.items()}),indent=2))


class Network(nn.Module):
    def __init__(self,task):
        super().__init__()
        self.backbone=verified_backbone()
        self.backbone.fc=nn.Identity()
        self.task=task
        self.classify=nn.Linear(512,3)
        self.ordinal=nn.Linear(512,2)
        self.width=nn.Linear(512,1)
        self.cover=nn.Linear(512,1)
        self.area=nn.Linear(512,1)
        self.material=nn.Conv2d(256,1,1)
        self.proj=nn.Sequential(nn.Linear(512,128),nn.ReLU(),nn.Linear(128,64))
        self.pattern=nn.Embedding(2,512)
        self.special=nn.ModuleList([nn.Linear(512,3),nn.Linear(512,3)])
        if task=='H02':
            self.attention=nn.TransformerEncoderLayer(128,4,256,dropout=.1,batch_first=True,norm_first=True)
            self.tokens=nn.Linear(512,128)
            self.pos=nn.Parameter(torch.zeros(1,16,128))
            self.hhead=nn.Linear(128,3)
        if task=='H03':
            self.tokens=nn.Linear(512,128)
            self.mix=nn.Sequential(nn.Linear(128,512),nn.GELU(),nn.Linear(512,128))
            self.hhead=nn.Linear(128,3)

    def forward(self,x,p):
        m=self.backbone
        q=m.maxpool(m.relu(m.bn1(m.conv1(x))))
        q=m.layer2(m.layer1(q))
        level=m.layer3(q)
        last=m.layer4(level)
        z=last.mean((2,3))
        if self.task in ('G04',):
            cls=self.classify(z+self.pattern(p))
        elif self.task in ('E07','G05'):
            cls=torch.stack([head(z) for head in self.special],1)[torch.arange(len(p),device=p.device),p]
        elif self.task=='H02':
            cls=self.hhead(self.attention(self.tokens(last.flatten(2).transpose(1,2))+self.pos).mean(1))
        elif self.task=='H03':
            t=self.tokens(z)
            cls=self.hhead(t+self.mix(t))
        else:
            cls=self.classify(z)
        raw=self.ordinal(z)
        return cls,z,level,torch.stack([raw[:,0],raw[:,0]-F.softplus(raw[:,1])],1)


def decode(cls,ordinal,task):
    if task!='G02':
        return cls.argmax(1)
    a,b=ordinal.sigmoid().unbind(1)
    return torch.stack([a-b,1-a,b],1).argmax(1)


def loss_terms(net,cls,z,level,ordinal,data,idx,task,weight,paired,balanced_steady=False):
    raw={}
    weighted={}
    count=len(idx)
    ce=F.cross_entropy(cls,data.y[idx])
    raw['classification']=ce
    weighted['classification']=ce
    if task in ('G02','G03','G03steady'):
        rank=torch.tensor([1,0,2],device=DEVICE)[data.y[idx]]
        target=torch.stack([rank>=1,rank>=2],1).float()
        use=torch.tensor([data.rows[j]['regime']=='steady' for j in idx.tolist()],device=DEVICE)
        if task=='G03steady' and not use.any():
            use=None
        if task!='G03steady':
            use=torch.ones_like(use)
        if use is not None:
            ordloss=F.binary_cross_entropy_with_logits(ordinal[use],target[use])
            raw['ordinal']=ordloss
            if task=='G02':
                weighted={'ordinal':ordloss}
            else:
                weighted['ordinal']=weight*ordloss
    targets=data.w[idx]
    is_width=targets>0
    if task in ('E02','E06','G06') and is_width.any():
        value=F.smooth_l1_loss(net.width(z).squeeze(1)[is_width],targets[is_width])
        raw['width']=value
        weighted['width']=weight*value
    coverage=data.c[idx]
    use=(coverage>=0)&((data.p[idx]==1) if task in ('E06','G06') else torch.ones_like(coverage,dtype=torch.bool))
    if task in ('E03','E06','G06') and use.any():
        value=F.smooth_l1_loss(net.cover(z).squeeze(1)[use],coverage[use])
        raw['coverage']=value
        weighted['coverage']=weight*value
    which=data.has_visible[idx] if task=='E05' else (coverage>=0)
    if task in ('E04','E05','E04D') and which.any():
        logit=F.interpolate(net.material(level[which]),size=(16,16),mode='bilinear',align_corners=False)
        target=(data.visible if task=='E05' else data.mask)[idx[which]]
        value=F.binary_cross_entropy_with_logits(logit,target)
        if task=='E04D':
            probability=logit.sigmoid().float()
            pp=probability.flatten(1)
            tt=target.float().flatten(1)
            dice=1-((2*(pp*tt).sum(1)+1)/(pp.sum(1)+tt.sum(1)+1)).mean()
            value=.5*(value+dice)
        raw['mask']=value
        weighted['mask']=weight*value
    if task in ('F04','F05','F06','F07','F08') and paired:
        a,b=paired
        rep=z if task=='F04' else net.proj(z)
        val=(1-F.cosine_similarity(rep[a],rep[b])).mean()
        raw['appearance']=val
        weighted['appearance']=weight*val
        if task in ('F06','F08'):
            use=data.area[idx]>=0
            g=F.smooth_l1_loss(net.area(z).squeeze(1)[use],data.area[idx][use])
            raw['geometry']=g
            weighted['geometry']=.1*g
        if task=='F07':
            pos_area=data.area[idx[a]]
            negatives=[]
            for i in range(len(a)):
                candidates=(pos_area-pos_area[i]).abs()
                candidates[i]=0
                j=int(candidates.argmax())
                if candidates[j]>.03 and data.rows[idx[a[i]].item()]['geometry']!=data.rows[idx[a[j]].item()]['geometry']:
                    negatives.append((i,j))
            if negatives:
                first,second=zip(*negatives)
                dist=1-F.cosine_similarity(rep[a[list(first)]],rep[a[list(second)]])
                rank=F.relu(.25-dist).mean()
                raw['geometry_margin']=rank
                weighted['geometry_margin']=.1*rank
        if task=='F08':
            regular=F.relu(.10-(rep.float().var(dim=0,unbiased=False)+1e-4).sqrt()).mean()
            raw['variance']=regular
            weighted['variance']=.1*regular
    return raw,weighted


def evaluate(net,data,task,indices,features=False):
    if not indices:
        return None
    ids=torch.tensor(indices,device=DEVICE)
    preds,embeds=[],[]
    width,cover,areas,miou=[],[],[],[]
    with torch.inference_mode():
        begin=time.perf_counter()
        for ii in ids.split(128):
            with torch.autocast('cuda',dtype=torch.float16):
                cls,z,lev,ordinal=net(normal_batch(data.x[ii]),data.p[ii])
            preds.append(decode(cls,ordinal,task).cpu().numpy())
            if features:
                embeds.append(z.float().cpu().numpy())
            ok=data.w[ii]>0
            if ok.any():
                width.extend(((net.width(z.float()).squeeze(1)[ok]-data.w[ii][ok]).abs()*30).cpu().tolist())
            ok=data.c[ii]>=0
            if ok.any():
                cover.extend((net.cover(z.float()).squeeze(1)[ok]-data.c[ii][ok]).abs().cpu().tolist())
                areas.extend((net.area(z.float()).squeeze(1)[ok]-data.area[ii][ok]).abs().cpu().tolist())
            ok=data.has_visible[ii] if task=='E05' else data.c[ii]>=0
            if task in ('E04','E05','E04D') and ok.any():
                pred=F.interpolate(net.material(lev.float()[ok]),size=(16,16),mode='bilinear',align_corners=False)>0
                target=(data.visible if task=='E05' else data.mask)[ii[ok]]>.5
                miou.extend(((pred&target).sum((1,2,3))/(pred|target).sum((1,2,3)).clamp_min(1)).cpu().tolist())
        s=metrics(data.y[ids].cpu().numpy(),np.concatenate(preds))
        s.update(inference_seconds=time.perf_counter()-begin)
        if task in ('E02','E06','G06') and width: s['width_mae_mask_px']=float(np.mean(width))
        if task in ('E03','E06','G06') and cover: s['coverage_mae_fraction']=float(np.mean(cover))
        if task in ('F06','F08') and areas: s['area_mae_fraction']=float(np.mean(areas))
        if miou: s.update(mask_iou=float(np.mean(miou)),mask_n=len(miou))
    return (s,np.concatenate(embeds)) if features else s


def embeddings(net,data,task):
    measured=[p for (k,g,s),p in data.groups.items() if s in ('held_trajectory','development')
              and 'base' in p and 'color' in p and data.rows[p['base']]['kind']!='official_synthetic']
    # Prefer the authored held trajectories when available.
    held=[p for p in measured if data.rows[p['base']]['kind']=='new_trajectory'] or measured
    if not held:
        return {}
    aa=[q['base'] for q in held]
    bb=[q['color'] for q in held]
    _,z=evaluate(net,data,task,aa+bb,True)
    u,v=np.split(z,2)
    def cosine(a,b):
        return 1-(a*b).sum(1)/np.maximum(1e-8,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    good=[]
    other=[]
    for i,ind in enumerate(aa):
        r=data.rows[ind]
        scores=[abs(r['area']-data.rows[x]['area']) if x!=ind and data.rows[x]['pattern']==r['pattern']
                else -1 for x in aa]
        j=int(np.argmax(scores))
        if scores[j]>300 and r['geometry']!=data.rows[aa[j]]['geometry']:
            good.append(i)
            other.append(j)
    sv=np.linalg.svd(u-u.mean(0),compute_uv=False)
    distribution=sv[sv>0]/max(sv.sum(),1e-8)
    labels=np.array([data.rows[i]['label'] for i in aa])
    ranked=[]
    for i,j in zip(good,other):
        ranked.append(float(cosine(u[i:i+1],u[j:j+1])[0]>cosine(u[i:i+1],v[i:i+1])[0]))
    means=np.array([u[labels==tag].mean(0) for tag in CLASSES if (labels==tag).any()])
    separation=float(np.linalg.norm(means-means.mean(0),axis=1).mean()/max(1e-8,np.linalg.norm(u-u.mean(0),axis=1).mean()))
    return dict(appearance_distance=float(cosine(u,v).mean()),geometry_distance=float(cosine(u[good],u[other]).mean()) if good else None,
                geometry_rank_fraction=float(np.mean(ranked)) if ranked else None,mean_dimension_std=float(u.std(0).mean()),
                per_dimension_std=u.std(0).tolist(),effective_rank=float(np.exp(-(distribution*np.log(distribution)).sum())),
                class_center_separation_ratio=separation,eval_groups=len(held),geometry_comparisons=len(good))


def indices_for_source(data, code):
    a,b,c=(data.c_sets[k] for k in SOURCES)
    mapping={'C01':(a,None),'C02':(b,None),'C03':(c,None),'C04':(a+b,None),'C05':(a+c,None),
             'C06':(b,a),'C07':(c,a),'C08':(a+b+c,None)}
    return mapping[code]


def run(data,code,seed,steps=150,weight=.1,mix='synthetic',qualifier='',policy='full'):
    seed_all(seed)
    task=code
    net=Network(task).to(DEVICE)
    parts=()
    if policy=='partial':
        parts=(net.backbone.conv1,net.backbone.bn1,net.backbone.layer1,net.backbone.layer2,net.backbone.layer3)
    if policy=='frozen':
        parts=(net.backbone,)
    for part in parts:
        part.requires_grad_(False)
    opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.0003)
    scaler=torch.amp.GradScaler('cuda')
    source_phase=None
    if code.startswith('C'):
        fit,source_phase=indices_for_source(data,code)
        primary=data.all_real
    elif code.startswith('H'):
        fit=[i for i,r in enumerate(data.rows) if r['split']=='train' and r['kind'] in ('real','official_synthetic')]
        primary=data.eval['real']
    else:
        fit=data.synthetic_fit+(data.draw_real if mix=='mixed' else [])
        primary=data.primary
    if qualifier=='equal_total':
        slots=defaultdict(list)
        for i in fit:
            r=data.rows[i]
            slots[(r['pattern'],r['label'],r['kind'])].append(i)
        count=len({k[2] for k in slots})
        available=sorted({k[2] for k in slots})
        fit=[i for (pattern,label,kind),ids in sorted(slots.items())
             for i in ids[:data.per_cell//count+(available.index(kind)<data.per_cell%count)]]
    first_fit=fit
    eval_history=[]
    gradient=[]
    exposures=Counter()
    sampler_hash=hashlib.sha256()
    actual_auxiliary=Counter()
    seen=set()
    start=time.perf_counter()
    sample_ids=[]
    paired_mode=code.startswith('F')
    if paired_mode:
        strata={j:[i for i in fit if CLASSES[j]==data.rows[i]['label']] for j in range(3)}
        if not all(strata.values()):
            raise ValueError('Missing class for paired sampling')
    rng=random.Random(seed)
    def sample(pool,n):
        return rng.sample(pool,n) if len(pool)>=n else rng.choices(pool,k=n)
    start_hash=hashlib.sha256(b"".join(t.detach().cpu().numpy().tobytes() for t in net.state_dict().values())).hexdigest()
    best=-1
    best_step=0
    key=f'{code}_{mix}_{weight:g}_{seed}'+(f'_{qualifier}' if qualifier else '')
    for step in range(1,steps+1):
        if source_phase and step==steps//2+1:
            fit=source_phase
            opt=torch.optim.Adam((p for p in net.parameters() if p.requires_grad),lr=.0003)
        net.train()
        for part in parts: part.eval()
        pair=None
        if paired_mode:
            base=[i for j in range(3) for i in sample(strata[j],5+(j==0))]
            rng.shuffle(base)
            alternate=[data.pairs[i] if code in ('F03','F04','F05','F06','F07','F08') else i for i in base]
            chosen=base+alternate
            pair=(torch.arange(16,device=DEVICE),torch.arange(16,32,device=DEVICE))
        else:
            chosen=sample(fit,64 if code.startswith('H') else 32)
        sample_ids.append([data.rows[i]["id"] for i in chosen])
        seen.update(chosen)
        exposures.update(data.rows[i]['kind'] for i in chosen)
        sampler_hash.update(('|'.join(data.rows[i]['id'] for i in chosen)+'\n').encode())
        if code in ('E02','E06','G06'):
            actual_auxiliary['width']+=sum(data.rows[i]['width'] is not None for i in chosen)
        if code in ('E03','E06','G06'):
            actual_auxiliary['coverage']+=sum(data.rows[i]['coverage'] is not None and
                (code=='E03' or data.rows[i]['pattern']=='infill') for i in chosen)
        if code in ('E04','E04D'):
            actual_auxiliary['projected_mask']+=sum(data.rows[i]['geometry'] is not None for i in chosen)
        if code=='E05':
            actual_auxiliary['visibility_mask']+=int(data.has_visible[chosen].sum().item())
        idx=torch.tensor(chosen,device=DEVICE)
        x=normal_batch(data.x[idx])
        if code=='F02':
            x[16:]=x[16:].flip(-1)*torch.rand(16,3,1,1,device=DEVICE).mul(.5).add(.75)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            cls,z,lev,ordinal=net(x,data.p[idx])
            raw,weighted=loss_terms(net,cls,z,lev,ordinal,data,idx,task,weight,pair)
            loss=sum(weighted.values())
        if step in (1,steps//2,steps):
            probe=net.backbone.layer3[-1].conv2.weight
            if not probe.requires_grad: probe=net.classify.weight
            stats={}
            for name,v in weighted.items():
                g=torch.autograd.grad(v,probe,retain_graph=True,allow_unused=True)[0]
                stats[name]=dict(raw=float(raw[name].detach()),weighted=float(v.detach()),
                                 shared_gradient_l2=float(g.detach().float().norm()) if g is not None else None)
            gradient.append(dict(updates=step,shared_layer='layer3[-1].conv2' if parts!=(net.backbone,) else 'classifier',terms=stats))
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step%30==0 or step==steps:
            net.eval()
            current=evaluate(net,data,task,primary)
            eval_history.append(dict(step=step,loss=float(loss.detach()),metrics=current))
            if current['macro_f1']>best and (not source_phase or step>steps//2):
                best=current['macro_f1']
                best_step=step
                state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                torch.save(dict(state=state,step=step,seed=seed,optimizer=opt.state_dict(),
                           scaler=scaler.state_dict()),ROOT/'checkpoints'/f'{key}.pt')
    (M/f"{key}_sampling.json").write_text(json.dumps(sample_ids))
    net.load_state_dict(state)
    net.eval()
    scores={k:evaluate(net,data,task,v) for k,v in data.eval.items() if v}
    official_rows=read(P3/'manifests/official_development.csv')
    with (D/f'{key}_predictions.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['cohort','image_id','label','pattern','near','good','under','over'])
        for cohort in ('real','trajectory_base','palette_held_palette'):
            values=data.eval[cohort]
            if not values: continue
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
                for startidx in range(0,len(values),128):
                    ids=values[startidx:startidx+128]
                    z=net(normal_batch(data.x[ids]),data.p[ids])[0].float().cpu().numpy()
                    for i,l in zip(ids,z):
                        r=data.rows[i]
                        writer.writerow([cohort,r['id'],r['label'],r['pattern'],
                          official_rows[i]['near_train_dhash_le3'] if cohort=='real' else '',*map(float,l)])
    sample_near=[i for i in data.all_real if official_rows[i]['near_train_dhash_le3']=='0']
    scores['real_dhash_excluded']=evaluate(net,data,task,sample_near)
    # An oracle linear readout separates representation quality from a random auxiliary head.
    fit_width=[i for i in data.synthetic_fit if data.rows[i]['width'] is not None]
    val_width=[i for i in primary if data.rows[i]['width'] is not None]
    if fit_width and val_width and not code.startswith(('C','H')):
        _,zt=evaluate(net,data,task,fit_width,True)
        _,zv=evaluate(net,data,task,val_width,True)
        zt=np.pad(zt,((0,0),(0,1)),constant_values=1.)
        zv=np.pad(zv,((0,0),(0,1)),constant_values=1.)
        y=np.array([data.rows[i]['width'] for i in fit_width])
        val_w=np.array([data.rows[i]['width'] for i in val_width])
        coef=np.linalg.solve(zt.T@zt+np.eye(zt.shape[1])*2,zt.T@y)
        probe=float(np.abs(zv@coef-val_w).mean())
    else:
        probe=None
    active_head=(sum(p.numel() for p in net.attention.parameters())+sum(p.numel() for p in net.tokens.parameters())
                 +net.pos.numel()+sum(p.numel() for p in net.hhead.parameters()) if code=='H02' else
                 sum(p.numel() for part in (net.tokens,net.mix,net.hhead) for p in part.parameters()) if code=='H03' else
                 sum(p.numel() for p in net.classify.parameters()))
    result=dict(initial_state_sha256=start_hash, code=code,seed=seed,weight=weight,mix=mix,tag=key,policy=policy,seconds=time.perf_counter()-start,
                optimizer_updates=steps,best_step=best_step,exposures=dict(exposures),unique_seen=len(seen),
                eligible_first=len(first_fit),eligible_second=len(source_phase or []),history=eval_history,
                gradient=gradient,scores=scores,embedding=embeddings(net,data,task) if paired_mode else {},
                sampler_sha256=sampler_hash.hexdigest(),auxiliary_exposures=dict(actual_auxiliary),
                held_width_probe_mae_px=probe,backbone_parameters=sum(p.numel() for p in net.backbone.parameters()),
                primary_head_parameters=active_head)
    (D/f'{key}.json').write_text(json.dumps(result,indent=2))
    print(key,best_step,round(scores['real']['macro_f1'],4),round(scores.get('trajectory_base',scores['p3_base'])['macro_f1'],4),
          round(time.perf_counter()-start,2),flush=True)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('codes',nargs='+')
    p.add_argument('--paths',action='store_true')
    p.add_argument('--seed',type=int,nargs='+',default=[42])
    p.add_argument('--steps',type=int,default=150)
    p.add_argument('--mix',default='synthetic')
    p.add_argument('--weight',type=float,default=.1)
    p.add_argument('--qualifier',default='')
    p.add_argument('--policy',default='full',choices=('full','partial','frozen'))
    opt=p.parse_args()
    dataset=Data(opt.paths)
    for tag in opt.codes:
        for seed in opt.seed:
            try:
                run(dataset,tag,seed,opt.steps,opt.weight,opt.mix,opt.qualifier,opt.policy)
            except Exception as e:
                (D/f'{tag}_{seed}_{opt.qualifier}_failure.json').write_text(json.dumps(dict(error=repr(e))))
                print(tag,seed,'FAILED',repr(e),flush=True)


