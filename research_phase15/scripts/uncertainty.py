from common import *
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
simulation='--simulation' in sys.argv
out=R/'limitation3'
if simulation:
    out=out/'simulation'
    out.mkdir(exist_ok=True)
def get(split):
    roster=rows(W/f'research_phase10/manifests/{split}.csv')
    data=rows(W/f'research_phase10/results/Swin_full_51_s7512_{split}.csv')
    assert [r['image_id'] for r in roster]==[r['image_id'] for r in data]
    y=np.array([LABELS.index(r['label']) for r in data])
    z=np.array([[float(r[k]) for k in LABELS] for r in data])
    return roster,y,z
cal,cy,cz=get('calibration')
if simulation:
    data=rows(W/'research_phase10/results/Swin_full_51_s7512_simulation.csv')
    dev=[dict(r,domain='synthetic') for r in data]
    y=np.array([LABELS.index(r['label']) for r in dev])
    z=np.array([[float(r[k]) for k in LABELS] for r in dev])
else:
    dev,y,z=get('evaluation')
assert not {r['image_id'] for r in cal}&{r['image_id'] for r in dev}
rng=np.random.default_rng(1501)
ix=rng.permutation(len(cy));ti,ci=np.array_split(ix,2)
loss=lambda t:float(np.mean(logsumexp(cz[ti]/t,axis=1)-cz[ti,cy[ti]]/t))
opt=minimize_scalar(loss,bounds=(.05,10),method='bounded');assert opt.success
temp=float(opt.x)
def evaluate(y,p):
    conf=p.max(1);pred=p.argmax(1);correct=pred==y
    bins=np.minimum((conf*10).astype(int),9)
    records=[]
    for b in range(10):
        k=bins==b
        records.append(dict(bin=b,n=int(k.sum()),confidence=float(conf[k].mean()) if k.any() else None,accuracy=float(correct[k].mean()) if k.any() else None))
    ece=sum(r['n']*abs(r['confidence']-r['accuracy']) for r in records if r['n'])/len(y)
    return dict(ece=ece,nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),brier=float(np.square(p-np.eye(3)[y]).sum(1).mean()),accuracy=metrics(y,pred)['accuracy'],macro_f1=metrics(y,pred)['macro_f1']),records
p=softmax(z/temp,axis=1);pc=softmax(cz[ci]/temp,axis=1);yc=cy[ci]
groups={'all':np.ones(len(y),bool)}
for domain in ['real','synthetic']:
    for pattern in ['line','infill']:
        groups[domain+'_'+pattern]=np.array([r['domain']==domain and r['pattern']==pattern for r in dev])
    groups[domain]=np.array([r['domain']==domain for r in dev])
for pattern in ['line','infill']:groups[pattern]=np.array([r['pattern']==pattern for r in dev])
groups={k:v for k,v in groups.items() if v.any()}
calibration=[];binrows=[]
for name,mask in groups.items():
    for mode,probs in [('raw',softmax(z[mask],axis=1)),('scaled',p[mask])]:
        m,b=evaluate(y[mask],probs)
        calibration.append(dict(group=name,mode=mode,n=int(mask.sum()),**m))
        binrows.extend(dict(group=name,mode=mode,**v) for v in b)
table(out/'calibration.csv',calibration);table(out/'reliability_bins.csv',binrows)
assert np.array_equal(p.argmax(1),z.argmax(1))
def score(p,method):
    if method=='confidence':return p.max(1)
    if method=='entropy':return (p*np.log(np.maximum(p,1e-300))).sum(1)
    q=np.sort(p,axis=1);return q[:,-1]-q[:,-2]
select=[];curves=[];detect=[]
for method in ['confidence','entropy','margin']:
    cs=score(pc,method);s=score(p,method)
    for target in [.5,.7,.8,.9,.95]:
        cutoff=float(np.quantile(cs,1-target,method='higher'));accepted=s>=cutoff
        for group,mask in groups.items():
            a=accepted&mask;n=int(a.sum());m=metrics(y[a],p[a].argmax(1)) if n else None
            select.append(dict(method=method,target=target,group=group,threshold=cutoff,n=int(mask.sum()),accepted=n,coverage=n/int(mask.sum()),selective_accuracy=m['accuracy'] if m else None,risk=1-m['accuracy'] if m else None,macro_f1=m['macro_f1'] if m else None,incorrect_accepted=int(((p.argmax(1)!=y)&a).sum())))
    err=p.argmax(1)!=y
    detect.append(dict(method=method,auroc=float(roc_auc_score(err,-s)) if len(np.unique(err))>1 else None,average_precision=float(average_precision_score(err,-s)) if err.any() else None))
    order=np.argsort(-s,kind='stable');correct=~err
    for end in np.unique(np.r_[np.arange(1,len(y)+1,max(1,len(y)//100)),len(y)]):
        cutoff=s[order[end-1]];a=s>=cutoff
        curves.append(dict(method=method,coverage=float(a.mean()),risk=float(err[a].mean())))
table(out/'selective.csv',select);table(out/'risk_coverage.csv',curves);table(out/'error_detection.csv',detect)
conformal=[]
for alpha in [.1,.05]:
    for method in ['marginal','class_conditional']:
        def quant(scores):
            n=len(scores);rank=int(np.ceil((n+1)*(1-alpha)))
            return float(np.sort(scores)[rank-1]) if rank<=n else 1.
        scores=1-pc[np.arange(len(yc)),yc]
        qs=np.array([quant(scores[yc==k]) for k in range(3)]) if method=='class_conditional' else np.repeat(quant(scores),3)
        sets=(1-p)<=qs[None,:];sizes=sets.sum(1)
        covered=sets[np.arange(len(y)),y]
        for group,mask in {**groups,**{f'class_{k}':y==i for i,k in enumerate(LABELS)}}.items():
            if not mask.any():continue
            conformal.append(dict(method=method,nominal=1-alpha,group=group,n=int(mask.sum()),coverage=float(covered[mask].mean()),mean_size=float(sizes[mask].mean()),singleton=float((sizes[mask]==1).mean()),empty=float((sizes[mask]==0).mean())))
table(out/'conformal.csv',conformal)
dump(out/'protocol.json',dict(seed=1501,temperature=temp,calibration_n=len(cy),temperature_n=len(ti),threshold_conformal_n=len(ci),development_n=len(y),ece='10 equal-width top-label bins',conformal='1 minus true-class probability, finite-sample higher order statistic',threshold='calibration quantile higher; inclusive ties',class_order=LABELS,source='Phase 10 simulated panel logits' if simulation else 'Phase 10 frozen seed-51 logits',assumptions='Exchangeability required for finite-sample marginal coverage; class conditional requires within-class exchangeability. Development distribution shift can break guarantees.'))
fig,ax=plt.subplots()
for method in ['confidence','entropy','margin']:
    a=[r for r in curves if r['method']==method];ax.plot([r['coverage'] for r in a],[r['risk'] for r in a],label=method)
ax.set(xlabel='Coverage',ylabel='Selective risk');ax.legend();fig.tight_layout();fig.savefig(out/'risk_coverage.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots()
for mode in ['raw','scaled']:
    a=[r for r in binrows if r['group']=='all' and r['mode']==mode and r['n']]
    ax.plot([r['confidence'] for r in a],[r['accuracy'] for r in a],marker='o',label=mode)
ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Mean confidence',ylabel='Accuracy');ax.legend();fig.tight_layout();fig.savefig(out/'reliability.png',dpi=150);plt.close(fig)
print('Temperature',temp,'calibration',calibration[:2], 'selective',len(select),'conformal',len(conformal))
