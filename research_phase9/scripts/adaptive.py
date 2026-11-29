"""Compare confidence-selected cascades using archived predictions before training."""
import random,time
import numpy as np
import torch
from scipy.special import softmax
from PIL import Image
from common import *

def archived(a):
    key=f'{a}_{REC[a]}_82001_2000_51'
    tag=f"{key}_{OLD['best'][key]}"
    p=P8/'checkpoints'/f'{tag}.pt'
    assert sha(p)==OLD['files'][tag]
    return tag,p

def read_archived(a,split):
    tag,p=archived(a)
    out=P8/'results'/f'{tag}_{split}.csv'
    if not out.exists():
        out=R/'results'/f'archived_{a}_{split}.csv'
        if not out.exists():
            m=model(a,51).to('cuda',memory_format=torch.channels_last)
            m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state'])
            rr=cohort(split)
            z=prior.logits(m,prior.read_pixels(rr),batch=64)
            csv_out(out,prior.predictions(rr,z))
    rr=rows(out)
    return rr,np.array([[float(r[k]) for k in LABELS] for r in rr])

def uncertain(p, signal):
    if signal=='confidence':return 1-p.max(1)
    if signal=='entropy':return -(p*np.log(p.clip(1e-15))).sum(1)
    if signal=='margin':
        order=np.sort(p,axis=1)
        return 1-order[:,-1]+order[:,-2]
    raise ValueError(signal)

def main():
    prior.runtime()
    targets=CFG['routing_targets']
    cal=cohort('calibration'); ev=cohort('evaluation')
    yc=np.array([LABELS.index(r['extrusion_class']) for r in cal])
    ye=np.array([LABELS.index(r['extrusion_class']) for r in ev])
    ep=np.array([r['pattern'] for r in ev])
    cp=np.array([r['pattern'] for r in cal])
    p={};c={}; ts={}
    for a in MODELS:
        for split,rr in [('evaluation',ev),('calibration',cal)]:
            raw,z=read_archived(a,split)
            assert [r['image_id'] for r in raw]==[r['image_id'] for r in rr]
            if split=='evaluation':p[a]=z
            else:c[a]=z
        ts[a]=temp(c[a],yc)
        p[a]=softmax(p[a]/ts[a],axis=1)
        c[a]=softmax(c[a]/ts[a],axis=1)
    sw=p['Swin']; cx=c['Swin']
    rng=np.random.default_rng(93017)
    policies={}
    output=[]
    signals=('confidence','entropy','margin')
    def add(name,a,pc,pe,routes,kind='',target=None,cut=None,signal=None):
        pred=pe.argmax(1); base=p[a].argmax(1)
        corrected=int(((base!=ye)&(pred==ye)&routes).sum())
        worsened=int(((base==ye)&(pred!=ye)&routes).sum())
        policies[name]=dict(base=a,type=kind,target=target,threshold=cut,signal=signal,
           escalation=float(routes.mean()),corrected=corrected,worsened=worsened,
           class_escalation={k:float(routes[ye==i].mean()) for i,k in enumerate(LABELS)},
           pattern_escalation={k:float(routes[ep==k].mean()) for k in ('line','infill')},
           metrics=scores(ye,pred,ep))
        if pc is not None:
            policies[name].update(reliability=reliability(pe,ye),referral=referral(pc,pe,ye,ep))
        output.extend(dict(policy=name,image_id=r['image_id'],pattern=r['pattern'],label=r['extrusion_class'],
                           routed=int(v),predicted=LABELS[i],**dict(zip(LABELS,pp)))
             for r,v,i,pp in zip(ev,routes,pred,pe,strict=True))
    for a in MODELS:add(a,a,c[a],p[a],np.zeros(len(ev),bool),'standalone')
    for a in ('R18','Mobile'):
        add(f'{a}_ensemble',a,(c[a]+cx)/2,(p[a]+sw)/2,np.ones(len(ev),bool),'ensemble')
        for q in targets:
            target=int(q*100)
            candidates=[]
            for signal in signals:
                us=uncertain(c[a],signal)
                cut=float(np.sort(us)[-int(np.ceil(q*len(us)))])
                use=us>=cut
                pp=np.where(use[:,None],cx,c[a])
                value=scores(yc,pp.argmax(1),cp)['all']['f1']
                candidates.append((value,signal,cut))
            signal0=max(candidates,key=lambda t:(t[0],-signals.index(t[1])))[1]
            for _,signal,cut in candidates:
                route=uncertain(p[a],signal)>=cut
                cc=np.where((uncertain(c[a],signal)>=cut)[:,None],cx,c[a])
                pp=np.where(route[:,None],sw,p[a])
                kind='cascade' if signal==signal0 else 'routing_sensitivity'
                add(f'{a}_{signal}_{target}',a,cc,pp,route,kind,q,cut,signal)
            choose=policies[f'{a}_{signal0}_{target}']
            n=int(round(choose['escalation']*len(ev)))
            base=p[a].argmax(1)
            second=sw.argmax(1)
            good=(base!=ye)&(second==ye)
            bad=(base==ye)&(second!=ye)
            order=np.argsort(np.select([good,bad],[0,2],default=1),kind='stable')
            mask=np.zeros(len(ev),bool);mask[order[:n]]=True
            add(f'{a}_oracle_{target}',a,None,np.where(mask[:,None],sw,p[a]),mask,'oracle',q)
            reps=[]
            for j in range(100):
                rr=np.zeros(len(ev),bool);rr[rng.choice(len(ev),n,replace=False)]=True
                vv=scores(ye,np.where(rr,second,base),ep)
                reps.append(dict(all=vv['all']['f1'],infill=vv['infill']['f1'],defect=vv['all']['defect_accept']))
                if j==0:add(f'{a}_random_{target}',a,None,np.where(rr[:,None],sw,p[a]),rr,'random',q)
            policies[f'{a}_random_{target}']['replicates']={k:[float(u) for u in np.quantile([v[k] for v in reps],[.025,.5,.975])] for k in reps[0]}
    csv_out(R/'results'/'routing_predictions.csv.gz',output)
    dump(R/'results'/'adaptive.json',dict(temperature=ts,policies=policies))
    print('Archived routing completed before new fits',flush=True)

if __name__=='__main__':main()
