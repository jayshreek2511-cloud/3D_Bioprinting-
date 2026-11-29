"""Calibration-only routing, bounded fusion, referral and primary paired intervals."""
import csv,gzip,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from metrics10 import LABELS,scores,reliability,referral,temp,intervention

R=Path(__file__).resolve().parents[1]
MODELS=('R18','Mobile','Swin')
ROUTERS=('entropy','confidence','margin','pred_entropy','benefit')
def load(path):return json.loads((R/path).read_text(encoding='utf-8-sig'))
def rows(path):
    p=R/path; op=gzip.open if p.suffix=='.gz' else open
    with op(p,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def save(path,x):
    p=R/path; tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(x,indent=2),encoding='utf-8')
    tmp.replace(p)
def tab(path,data):
    p=R/path; op=gzip.open if p.suffix=='.gz' else open
    with op(p,'wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(data[0]));w.writeheader();w.writerows(data)
def open_logits(tag,which):
    rows0=rows(f'results/{tag}_{which}.csv')
    return rows0,np.array([[float(r[k]) for k in LABELS] for r in rows0])
def arrays(v):
    return np.array([LABELS.index(r['label']) for r in v]),np.array([r['pattern'] for r in v])
def uncertainty(p,router):
    if router in ('entropy','pred_entropy'):return -(p*np.log(p.clip(1e-15))).sum(1)
    if router=='confidence':return 1-p.max(1)
    if router=='margin':
        a=np.sort(p,axis=1)
        return 1-a[:,-1]+a[:,-2]
    raise ValueError(router)
def features(p):
    return np.column_stack([p,*[uncertainty(p,k) for k in ('confidence','entropy','margin')]])
def score_benefit(m,x):
    probs=m.predict_proba(x)
    value=np.zeros(len(x))
    for i,k in enumerate(m.classes_):value+=probs[:,i]*(int(k==1)-int(k==-1))
    return value
def learned(c,sw,p,y):
    c0=c.argmax(1);s0=sw.argmax(1)
    target=(s0==y).astype(int)-(c0==y).astype(int)
    cls,counts=np.unique(target,return_counts=True)
    if len(cls)<2 or min(counts)<2:return None
    x=features(c); ex=features(p)
    n=min(5,min(counts))
    cv=StratifiedKFold(n_splits=n,shuffle=True,random_state=10051)
    z=np.zeros(len(x))
    def fit(xx,yy):return make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500)).fit(xx,yy)
    for train,test in cv.split(x,target):
        z[test]=score_benefit(fit(x[train],target[train]),x[test])
    model=fit(x,target)
    return z,score_benefit(model,ex),dict(nfold=int(n),outcome_counts={str(k):int(v) for k,v in zip(cls,counts)},
        means=model[0].mean_.tolist(),scale=model[0].scale_.tolist(),classes=model[-1].classes_.tolist(),
        coef=model[-1].coef_.tolist(),intercept=model[-1].intercept_.tolist())
def threshold(c,q):
    return float(np.sort(c)[-int(np.ceil(q*len(c)))])
def routes(c,p,k,q,learn=None):
    if k=='benefit':
        if learn is None:return None
        a,b,parameters=learn
        cut=threshold(a,q)
        return a>=cut,b>=cut,cut,parameters
    a=uncertainty(c,k); b=uncertainty(p,k)
    if k=='pred_entropy':
        ca=c.argmax(1);pa=p.argmax(1)
        cuts=np.array([threshold(a[ca==i],q) if (ca==i).sum()>=15 else threshold(a,q) for i in range(3)])
        return a>=cuts[ca],b>=cuts[pa],cuts.tolist(),None
    cut=threshold(a,q)
    return a>=cut,b>=cut,cut,None

def macro(y,p):
    fs=[]
    for k in range(3):
        fs.append(2*((y==k)&(p==k)).sum(-1)/(((y==k).sum(-1)+(p==k).sum(-1)).clip(1)))
    return np.mean(fs,axis=0)
def paired_bound(y,p,a,b):
    rng=np.random.default_rng(10219)
    result={}
    for key,keep in [('overall',np.ones(len(y),bool)),('infill',p=='infill')]:
        ix=np.concatenate([rng.choice(part,(2000,len(part))) for pattern in ('line','infill') for cls in range(3)
                           for part in [np.flatnonzero(keep&(p==pattern)&(y==cls))] if len(part)],axis=1)
        dif=macro(y[ix],a[ix])-macro(y[ix],b[ix])
        result[key]=dict(point=float(macro(y[keep],a[keep])-macro(y[keep],b[keep])),
                         lower95=float(np.quantile(dif,.05)),interval=np.quantile(dif,[.025,.975]).tolist())
    ix=np.concatenate([rng.choice(part,(2000,len(part))) for pattern in ('line','infill') for cls in (1,2)
                           for part in [np.flatnonzero((p==pattern)&(y==cls))] if len(part)],axis=1)
    diff=(a[ix]==0).mean(1)-(b[ix]==0).mean(1)
    result['defect_accept']=dict(point=float((a[y!=0]==0).mean()-(b[y!=0]==0).mean()),
                                upper95=float(np.quantile(diff,.95)),interval=np.quantile(diff,[.025,.975]).tolist())
    return result

def analyze():
    lock=load('configs/lock.json')
    cfg=load('configs/protocol.json')
    meta=rows('manifests/evaluation.csv'); cm=rows('manifests/calibration.csv')
    eval_ids=[r['image_id'] for r in meta];cal_ids=[r['image_id'] for r in cm]
    assert len(eval_ids)==2000 and len(cal_ids)==600 and len(set(eval_ids+cal_ids))==2600
    expected_evaluation=[(r['image_id'],r['pattern'],r['extrusion_class']) for r in meta]
    expected_calibration=[(r['image_id'],r['pattern'],r['extrusion_class']) for r in cm]
    def identity(rs):return [(r['image_id'],r['pattern'],r['label']) for r in rs]
    all_scores={}; store=[];export=[]; matrices={}; high=[]
    for tag,rec in lock['entries'].items():
        rr,z=open_logits(tag,'evaluation')
        assert identity(rr)==expected_evaluation
        y,p=arrays(rr); all_scores[tag]=scores(y,z.argmax(1),p)
        for k,v in all_scores[tag].items():
            store.append(dict(checkpoint=tag,cohort=k,n=v['n'],f1=v['f1'],accuracy=v['accuracy'],
             defect_accept=v['defect_accept'],good_flag=v['good_flag'],
             **{f'{c}_{m}':v['class_f1' if m=='f1' else m][i] for i,c in enumerate(LABELS)
                for m in ('f1','precision','recall')}))
    tab('results/checkpoint_metrics.csv',store)
    policies={}
    primary=None
    rng=np.random.default_rng(10652)
    for n,tags in lock['selected'].items():
        for seed in cfg['paired_seeds']:
            c={};p={}; t0={}
            for a in MODELS:
                tag=tags[f'{a}_{seed}']
                cc,z0=open_logits(tag,'calibration'); ee,z1=open_logits(tag,'evaluation')
                assert identity(cc)==expected_calibration and identity(ee)==expected_evaluation
                cy,ct=arrays(cc); y,pat=arrays(ee)
                t0[a]=temp(z0,cy); c[a]=softmax(z0/t0[a],axis=1); p[a]=softmax(z1/t0[a],axis=1)
                matrices[n,seed,a]=p[a]
                for i in np.flatnonzero((p[a].argmax(1)!=y)&(p[a].max(1)>=.9)):
                    high.append(dict(budget=n,seed=seed,model=a,image_id=eval_ids[i],pattern=pat[i],label=LABELS[y[i]],
                            predicted=LABELS[p[a][i].argmax()],confidence=float(p[a][i].max())))
            key=f'{n}/{seed}'
            policies[key]=dict(temperature=t0,policies={})
            models=policies[key]['policies']
            def add(name,base,pc,pe,selected,**params):
                predicted=pe.argmax(1); original=p[base].argmax(1)
                changed={k:dict(n=int((selected&(y==j)).sum()),
                      corrected=int((selected&(original!=y)&(predicted==y)&(y==j)).sum()),
                      introduced=int((selected&(original==y)&(predicted!=y)&(y==j)).sum())) for j,k in enumerate(LABELS)}
                models[name]=dict(metrics=scores(y,predicted,pat),escalated=float(selected.mean()),
                     by_class=changed,by_pattern={k:float(selected[pat==k].mean()) for k in ('line','infill')},
                     corrected=sum(x['corrected'] for x in changed.values()),introduced=sum(x['introduced'] for x in changed.values()),
                     **params)
                if pc is not None:
                    rel=reliability(pe,y)
                    # Keep full curves for the prespecified, stand-alone and ensemble policies.
                    if name not in (*MODELS,'R18/entropy/20/replace','R18/entropy/30/replace','R18/ensemble','Mobile/ensemble'):
                        rel.pop('risk')
                    models[name].update(reliability=rel,referral=referral(pc,pe,y,pat),operating=workload(pc,pe,y,pat))
                if name in ('R18/entropy/20/replace','Mobile/entropy/20/replace'):
                    confidence=pe.max(1)
                    for i in np.flatnonzero((predicted!=y)&(confidence>=.9)):
                        high.append(dict(budget=n,seed=seed,model=name,image_id=eval_ids[i],pattern=pat[i],label=LABELS[y[i]],
                                         predicted=LABELS[predicted[i]],confidence=float(confidence[i])))
                if seed==51 and (name in (*MODELS,'R18/ensemble','Mobile/ensemble') or params.get('router')=='entropy'
                                 or params['kind'] in ('random','oracle')):
                    export.extend(dict(budget=n,policy=name,image_id=r,route=int(q),predicted=LABELS[h],
                            **dict(zip(LABELS,w))) for r,q,h,w in zip(eval_ids,selected,predicted,pe,strict=True))
                if n=='full' and seed==51 and name in ('R18/entropy/20/replace',*MODELS):
                    matrices[n,seed,name]=pe
            for a in MODELS:add(a,a,c[a],p[a],np.zeros(len(y),bool),kind='standalone')
            for a in ('R18','Mobile'):
                add(f'{a}/ensemble',a,(c[a]+c['Swin'])/2,(p[a]+p['Swin'])/2,np.ones(len(y),bool),kind='ensemble')
                learn=learned(c[a],c['Swin'],p[a],cy)
                for q in cfg['routing_targets']:
                    rate=int(round(q*100))
                    for method in ROUTERS:
                        result=routes(c[a],p[a],method,q,learn)
                        if result is None:continue
                        cla,ev,cut,params=result
                        def melt(w,flag,base,anchor):
                            return np.where(flag[:,None],base*(1-w)+anchor*w,base)
                        weights=(.25,.5,.75)
                        best=max(weights,key=lambda w:(macro(cy,melt(w,cla,c[a],c['Swin']).argmax(1)),-abs(w-.5)))
                        for fusion,w in [('replace',1.),('mean',.5),('weighted',best)]:
                            add(f'{a}/{method}/{rate}/{fusion}',a,melt(w,cla,c[a],c['Swin']),
                                melt(w,ev,p[a],p['Swin']),ev,kind='cascade',router=method,
                                target=q,cutoff=cut,fusion=fusion,swin_weight=w,router_model=params)
                        # Matched controls refer to ordinary entropy, not an outcome-selected target.
                        if method!='entropy':continue
                        count=int(ev.sum());base_pred=p[a].argmax(1);second=p['Swin'].argmax(1)
                        states=(second==y).astype(int)-(base_pred==y).astype(int)
                        oracle=np.zeros(len(y),bool)
                        oracle[np.argsort(-states,kind='stable')[:count]]=True
                        add(f'{a}/oracle/{rate}',a,None,melt(1.,oracle,p[a],p['Swin']),oracle,kind='oracle',target=q)
                        records=[]
                        for j in range(100):
                            rnd=np.zeros(len(y),bool);rnd[rng.choice(len(y),count,replace=False)]=True
                            pp=melt(1.,rnd,p[a],p['Swin'])
                            r=scores(y,pp.argmax(1),pat)
                            records.append([r['all']['f1'],r['infill']['f1'],r['all']['defect_accept']])
                            if j==0:add(f'{a}/random/{rate}',a,None,pp,rnd,kind='random',target=q)
                        models[f'{a}/random/{rate}']['quantiles']=dict(zip(('all','infill','defect_accept'),
                                                                           np.quantile(records,[.025,.5,.975],axis=0).T.tolist()))
    pp=matrices['full',51,'R18/entropy/20/replace']
    baseline=matrices['full',51,lock['primary_comparator']]
    primary=paired_bound(y,pat,pp.argmax(1),baseline.argmax(1))
    tab('results/routing_predictions.csv.gz',export)
    if high:tab('results/high_confidence_errors.csv',high)
    save('results/checkpoint_statistics.json',all_scores)
    save('results/policies.json',policies)
    save('results/primary_bounds.json',primary)
    return matrices,policies,y,pat

def workload(c,p,y,pat):
    pred=p.argmax(1)
    out={}
    for q in (.5,.7,.8,.9,.95,1.):
        cut=threshold(c.max(1),q) if q<1 else 0.
        active=p.max(1)>=cut
        out[str(q)]=dict(n_all=len(y),n_acted=int(active.sum()),n_referred=int((~active).sum()),
            n_defective=int((y!=0).sum()),n_good=int((y==0).sum()),
            n_defect_accepted=int((active&(y!=0)&(pred==0)).sum()),
            n_good_flagged=int((active&(y==0)&(pred!=0)).sum()),
            accuracy_acted=float((pred[active]==y[active]).mean()),
            macro_f1_acted=float(macro(y[active],pred[active])),
            macro_f1_infill_acted=float(macro(y[active&(pat=='infill')],pred[active&(pat=='infill')])),
            macro_f1_line_acted=float(macro(y[active&(pat=='line')],pred[active&(pat=='line')])),
            n_defective_referred=int((~active&(y!=0)).sum()),n_good_referred=int((~active&(y==0)).sum()))
    return out
if __name__=='__main__':analyze()
