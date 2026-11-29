"""Frozen, paired ResNet18 comparisons with train-only geometry controls."""
import argparse,csv,hashlib,json,math,random,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from exact_replay import ROOT,P3,P4,M,D,Data,Network,DEVICE,CLASSES,normal_batch,metrics,seed_all,read

CFG=json.loads((ROOT/'configs/protocol.json').read_text())


def station(mask):
    yy,xx=np.nonzero(mask)
    if len(xx)<45:return None
    coords=np.column_stack((xx,yy))
    center=np.array([mask.shape[1]/2,mask.shape[0]/2])
    e,v=np.linalg.eigh(np.cov(coords.T))
    if e[1]<2.4*max(1.,e[0]):return None
    axis=v[:,1]
    if np.dot(coords.mean(0)-center,axis)<0:axis=-axis
    u=(coords-center)@axis
    c=(coords-center)@np.array([-axis[1],axis[0]])
    widths=[]
    all_w=[]
    for start in (16,22,28):
        est=[]
        for p in range(start,start+6):
            strip=np.sort(c[(u>=p-.55)&(u<p+.55)])
            if len(strip)>=3 and np.max(np.diff(strip))<=2.3:
                est.append(float(strip[-1]-strip[0]+1))
        widths.append(float(np.median(est)) if len(est)>=4 else None)
        if len(est)>=4: all_w.extend(est)
    return dict(stations=widths,median=float(np.median(all_w)),sd=float(np.std(all_w))) if all_w else None


def load():
    d=Data(True)
    p3=json.loads((P3/'manifests/synthetic_dataset.json').read_text())
    p4=json.loads((P4/'manifests/trajectory_dataset.json').read_text())
    lookup={r['image_id']:(p,r) for p, rows in ((P3,p3),(P4,p4)) for r in rows}
    d.evaluation={'provisional_real':d.eval['real'],'phase4_trajectory':d.eval['trajectory_base'],
                  'phase4_palette':d.eval['palette_held_palette']}
    d.elig={i for i in d.synthetic_fit if d.rows[i]['width'] is not None}
    bore_file=M/'bore_projection.json'
    bore=json.loads(bore_file.read_text()) if bore_file.exists() else {}
    d.bore=bore
    widths={}
    for i,r in enumerate(d.rows):
        if r['geometry'] is None or r['pattern']!='line':continue
        root,source=lookup[r['id']]
        with np.load(root/source['buffer_path']) as buf:
            value=station(buf['depth']>0)
        if value:
            vis=source.get('visible_mask_path')
            value['visible_median']=None
            if vis:
                mask=np.asarray(Image.open(root/vis).convert('L').resize((80,80),Image.Resampling.BOX))>127
                projected=station(mask)
                if projected: value['visible_median']=projected['median']
            widths[i]=value
    d.harmonized=widths
    d.lookup=lookup
    frozen=read(M/'frozen_real_risk.csv')
    risk=torch.tensor(np.load(D/'real_risk_pixels.npy'),device=DEVICE).permute(0,3,1,2)
    new=ROOT/'manifests/independent_synthetic.json'
    if new.exists():
        held=json.loads(new.read_text())
        staged=[]
        for r in held:
            staged.append(np.asarray(Image.open(ROOT/r['image_path']).convert('RGB')))
        start=len(d.rows)+len(frozen)
        for i,r in enumerate(held,start):
            d.evaluation.setdefault('new_'+r['appearance_id'],[]).append(i)
        d.x=torch.cat([d.x,risk,torch.tensor(np.stack(staged),device=DEVICE).permute(0,3,1,2)])
    else:
        held=[]
        d.x=torch.cat([d.x,risk])
    for i,r in enumerate(frozen,len(d.rows)):
        d.evaluation.setdefault(r['partition'],[]).append(i)
    extra=[dict(id=r['image_id'],pattern=r['pattern'],label=r['extrusion_class'],kind='real',
                split=r['partition'],regime='unavailable') for r in frozen]
    extra += [dict(id=r['image_id'],pattern=r['pattern'],label=r['nominal_class'],kind='simulation',
                   split='independent_geometry',regime=r['transition_status']) for r in held]
    d.rows.extend(extra)
    d.y=torch.cat([d.y,torch.tensor([CLASSES.index(r['label']) for r in extra],device=DEVICE)])
    d.p=torch.cat([d.p,torch.tensor([int(r['pattern']=='infill') for r in extra],device=DEVICE)])
    d.official_pool=[i for i,r in enumerate(d.rows) if r['kind']=='real' and r['split']=='train']
    d.official_synthetic=d.c_sets['official_synthetic']
    d.generated=d.c_sets['generated']
    serial=[]
    for i in d.synthetic_fit+d.eval['trajectory_base']:
        w=widths.get(i)
        if w:
            serial.append(dict(id=d.rows[i]['id'],geometry=d.rows[i]['geometry'],split=d.rows[i]['split'],
                               original=d.rows[i]['width'],**w))
    (M/'harmonized_widths.json').write_text(json.dumps(serial,indent=2))
    # Inspect focal-length perturbation on identical held meshes separately from training targets.
    if held and bore:
        paired=defaultdict(dict)
        for r in held:
            if r['pattern']=='line' and r['appearance_id'] in ('base','zoom'):
                with np.load(ROOT/r['buffer_path']) as f: result=station(f['depth']>0)
                if result: paired[r['geometry_id']][r['appearance_id']]=result['median']
        report=[{'geometry':k,'base_width':w['base'],'zoom_width':w['zoom'],
                 'base_width_over_bore':w['base']/bore['base']['bore_grid_px'],
                 'zoom_width_over_bore':w['zoom']/bore['zoom']['bore_grid_px']}
                for k,w in paired.items() if {'base','zoom'}<=w.keys()]
        (D/'zoom_ratio_check.json').write_text(json.dumps(report,indent=2))
    return d


class Model(Network):
    def __init__(self):
        super().__init__('E07')
        self.measure=nn.Linear(512,4)
        self.measure_pattern=nn.ModuleList([nn.Linear(512,4),nn.Linear(512,4)])

    def inference(self,x,p,special):
        special_logits,z,level,_=self(x,p)
        return (special_logits if special else self.classify(z)),z,level


def nested(d,size,selection):
    groups=defaultdict(list)
    for i in d.official_pool:
        r=d.rows[i]
        groups[r['pattern'],r['label']].append(i)
    rng=random.Random(selection)
    ids=[]
    for k in sorted(groups):
        pool=groups[k].copy()
        rng.shuffle(pool)
        ids+=pool[:size//6]
    assert len(ids)==size
    return ids


def control_targets(d,name):
    eligible=sorted(d.elig)
    lookup={i:d.rows[i]['width']/30 for i in eligible}
    rng=random.Random(16512)
    if name=='B03':
        values=list(lookup.values());rng.shuffle(values)
        lookup=dict(zip(eligible,values))
    groups=defaultdict(list)
    for i in eligible:
        r=d.rows[i]
        groups[(r['label'],r['pattern'])].append(i)
    for members in groups.values():
        if name=='B04':
            values=[lookup[i] for i in members];rng.shuffle(values)
            lookup.update(zip(members,values))
        if name=='B05':
            val=np.mean([lookup[i] for i in members])
            lookup.update((i,float(val)) for i in members)
    if name=='B06':
        val=float(np.mean(list(lookup.values())))
        lookup={i:val for i in eligible}
    if name=='B07':
        scale={i:float(d.lookup[d.rows[i]['id']][1]['emitter_scale']) for i in eligible}
        mean=float(np.mean(list(scale.values())))
        sd=max(.0001,float(np.std(list(scale.values()))))
        original=list(lookup.values())
        lookup={i:(v-mean)/sd*float(np.std(original))+float(np.mean(original)) for i,v in scale.items()}
    return lookup


def schedule(d,arm,seed,size,subset_seed,steps):
    rng=random.Random(seed)
    select=nested(d,size,subset_seed)
    if arm=='A':raise ValueError(arm)
    if arm.startswith('D') or arm.startswith('EFF'):
        a,b,c=select,d.official_synthetic,d.generated
        choices={'D01':[(a,32)],'D02':[(a,16),(b,16)],'D03':[(a,16),(c,16)],'D04':[(a,16),(c,16)],
                 'D05':[(a,12),(b,10),(c,10)],'D06':[(a,12),(b,10),(c,10)],
                 'D07':[(b,32)],'D08':[(c,32)],'D08control':[(c,32)]}
        name=arm.replace('EFF','D')
        if name=='D05weighted':name='D05'
        first=choices[name]
    else:
        a,b=select,d.synthetic_fit
        first=[(a,16),(b,16)]
    # Rotate slot remainders over six class/pattern strata instead of drawing uneven pools.
    def buckets(pool):
        groups=defaultdict(list)
        for i in pool:
            r=d.rows[i];groups[(r['pattern'],r['label'])].append(i)
        return list(groups[k] for k in sorted(groups))
    pools=[(buckets(p),n) for p,n in first]
    real_groups=buckets(select)
    sequences=[]
    for step in range(steps):
        active=[(real_groups,32)] if arm in ('D07','D08','D08control') and step>=steps//2 else pools
        batch=[]
        for groups,n in active:
            for j in range(n):
                batch.append(rng.choice(groups[(j+step)%len(groups)]))
        rng.shuffle(batch)
        sequences.append(batch)
    return sequences


def train(d,code,seed,size,selection,steps):
    batches=schedule(d,code,seed,size,selection,steps)
    seq=[[d.rows[i]['id'] for i in b] for b in batches]
    seq_text=json.dumps(seq,separators=(',',':'))
    seq_id=hashlib.sha256(seq_text.encode()).hexdigest()
    (M/f'sampling_{seq_id}.json').write_text(seq_text)
    device=DEVICE
    seed_all(seed)
    net=Model().to(device)
    init=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in net.state_dict().values())).hexdigest()
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    scaler=torch.amp.GradScaler('cuda')
    special=code in ('F05','F06')
    targets=control_targets(d,code)
    eligible_c={i for i in d.elig if i in d.harmonized}
    harmonized_train=[d.harmonized[i]['median'] for i in eligible_c]
    wm=float(np.mean(harmonized_train)); ws=max(.0001,float(np.std(harmonized_train)))
    cval=d.bore.get('base',{}).get('bore_grid_px')
    visible={i for i in d.synthetic_fit if d.has_visible[i]}
    # Width/visible comparisons use a fixed optical-eligible set for segmentation arms.
    mask_ids=sorted(visible)
    rg=random.Random(83011)
    swaps=mask_ids.copy();rg.shuffle(swaps)
    shift=dict(zip(mask_ids,swaps))
    start=time.perf_counter()
    history=[]
    gradients=[]
    target_exposures=0
    for step,chosen in enumerate(batches,1):
        if code in ('D07','D08','D08control') and step==steps//2+1:
            opt=torch.optim.Adam(net.parameters(),lr=.0003)
        net.train()
        idx=torch.tensor(chosen,device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            cls,z,level=net.inference(normal_batch(d.x[idx]),d.p[idx],special)
            cw=cls.new_tensor([1.,1.6,1.6]).float() if code=='D05weighted' else None
            primary=F.cross_entropy(cls,d.y[idx],weight=cw)
            terms={}
            reg=[]
            paired_id=[]
            # Per-item, per-head valid gates.
            for k,i in enumerate(chosen):
                row=d.rows[i]
                if code in ('B02','B03','B04','B05','B06','B07','B08') and i in targets:
                    reg.append((k,0,targets[i]))
                elif code.startswith('C') and i in eligible_c:
                    w=d.harmonized[i]
                    if code=='C01':reg.append((k,0,row['width']/30))
                    if code=='C02':reg.append((k,0,(w['median']-wm)/ws))
                    if code=='C03' and cval:reg.append((k,0,w['median']/cval))
                    if code=='C04':
                        reg.extend((k,j,v/30) for j,v in enumerate(w['stations']) if v is not None)
                    if code=='C05':reg.extend([(k,0,w['median']/30),(k,1,w['sd']/10)])
                elif ((code in ('D04','D06','D08','EFF06','F02','F04','F06','F07') and i in d.elig) or
                      (code=='G05' and i in visible and i in d.elig)):
                    reg.append((k,0,row['width']/30))
                if code in ('F03','F04','F06','F07') and row['pattern']=='infill' and row.get('coverage') is not None:
                    reg.append((k,1,row['coverage']))
                if code in ('G02','G03','G04') and i in visible:paired_id.append((k,i))
            if reg:
                k,j,v=zip(*reg)
                rep=z.detach() if code=='B08' else z
                if code=='F07':
                    head=torch.stack([h(rep) for h in net.measure_pattern],1)[torch.arange(len(idx),device=device),d.p[idx]]
                else: head=net.measure(rep)
                terms['regression']=F.smooth_l1_loss(head[list(k),list(j)],torch.tensor(v,device=device,dtype=torch.float32))
            if paired_id:
                k,ii=zip(*paired_id)
                target=(d.mask[list(ii)] if code=='G02' else d.visible[list(ii)] if code=='G03' else d.mask[[shift[i] for i in ii]])
                out=F.interpolate(net.material(level[list(k)]),(16,16),mode='bilinear',align_corners=False)
                prob=out.float().sigmoid()
                dice=1-((2*(prob*target).sum((1,2,3))+1)/(prob.sum((1,2,3))+target.sum((1,2,3))+1)).mean()
                terms['mask']=.5*(dice+F.binary_cross_entropy_with_logits(out,target))
            target_exposures+=len(reg)+len(paired_id)
            loss=primary+CFG['weight']*sum(terms.values())
        if step in (1,steps//2,steps):
            probe=net.backbone.layer3[-1].conv2.weight
            norm={}
            for name,v in [('class',primary),*terms.items()]:
                g=torch.autograd.grad(v*(1 if name=='class' else CFG['weight']),probe,retain_graph=True,allow_unused=True)[0]
                norm[name]=dict(raw=float(v.detach()),gradient_l2=0. if g is None else float(g.detach().float().norm()))
            gradients.append(dict(step=step,terms=norm))
        scaler.scale(loss).backward();scaler.step(opt);scaler.update()
        if step%30==0 or step==steps:
            history.append(dict(step=step,loss=float(loss.detach()),classification=float(primary.detach())))
    net.eval()
    name=f'{code}_{size}_{selection}_{seed}'
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),seed=seed,updates=steps),ROOT/'checkpoints'/f'{name}.pt')
    combined={}
    with (D/f'{name}_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['cohort','image_id','label','pattern','good','under','over'])
        with torch.inference_mode():
            for key,ids in d.evaluation.items():
                if not ids:continue
                prediction=[]
                for chunk in range(0,len(ids),128):
                    ii=ids[chunk:chunk+128]
                    logits=net.inference(normal_batch(d.x[ii]),d.p[ii],special)[0].cpu().numpy()
                    prediction.extend(logits.argmax(1))
                    for i,z in zip(ii,logits):
                        r=d.rows[i]
                        w.writerow([key,r['id'],r['label'],r['pattern'],*map(float,z)])
                y=d.y[ids].cpu().numpy()
                pred=np.array(prediction)
                m=metrics(y,pred)
                m['good_to_under']=float(np.asarray(m['confusion'])[0,1]/max(1,np.sum(y==0)))
                m['good_rejection']=m['good_to_under']+m['good_to_over']
                combined[key]=m
                if key=='evaluation':
                    for pattern in ('line','infill'):
                        mask=np.array([d.rows[i]['pattern']==pattern for i in ids])
                        combined[key+'_'+pattern]=metrics(y[mask],pred[mask])
            width_ids=[i for i in d.eval['trajectory_base'] if d.rows[i]['width'] is not None]
            aux={}
            if width_ids and code in ('B02','D04','D06','EFF06','F02','F04','F06','F07','G05','C01'):
                _,z,_=net.inference(normal_batch(d.x[width_ids]),d.p[width_ids],special)
                result=(torch.stack([h(z) for h in net.measure_pattern],1)[torch.arange(len(z),device=device),d.p[width_ids]]
                        if code=='F07' else net.measure(z))
                pred=(30*result[:,0]).cpu().numpy()
                aux['legacy_width_mae_px']=float(np.abs(pred-np.array([d.rows[i]['width'] for i in width_ids])).mean())
            check=[i for i in d.eval['trajectory_base'] if d.has_visible[i]]
            if code in ('G02','G03','G04') and check:
                out=net.inference(normal_batch(d.x[check]),d.p[check],False)[2]
                est=F.interpolate(net.material(out),(16,16),mode='bilinear',align_corners=False)>0
                truth=(d.visible[check] if code=='G03' else d.mask[check])>.5
                aux['mask_iou']=float(((est&truth).sum((1,2,3))/(est|truth).sum((1,2,3)).clamp_min(1)).mean())
                aux['mask_eval_states']=len(check)
    info=dict(code=code,seed=seed,real_pool_size=size,subset_seed=selection,updates=steps,seconds=time.perf_counter()-start,
              sampling_sha256=seq_id,initial_state_sha256=init,target_exposures=target_exposures,
              exposures=dict(Counter(d.rows[i]['kind'] for b in batches for i in b)),n_unique=len({i for b in batches for i in b}),
              history=history,gradient=gradients,scores=combined,aux=aux)
    (D/f'{name}.json').write_text(json.dumps(info,indent=2))
    print(name,round(info['scores']['evaluation']['macro_f1'],4),round(info['seconds'],2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('codes',nargs='+')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--sizes',type=int,nargs='+',default=[192])
    p.add_argument('--subsets',type=int,nargs='+',default=[13939763])
    p.add_argument('--steps',type=int,default=150)
    args=p.parse_args()
    d=load()
    for size in args.sizes:
        for subset in args.subsets:
            for seed in args.seeds:
                for code in args.codes:
                    try: train(d,code,seed,size,subset,args.steps)
                    except Exception as e:
                        print(code,seed,'FAILED',repr(e),flush=True)
                        (D/f'failure_{code}_{size}_{subset}_{seed}.json').write_text(json.dumps(dict(error=repr(e))))
