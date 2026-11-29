"""Risk calibration on reserved official-train images and evaluation on a separate frozen pool."""
from pathlib import Path
import csv,json
from collections import defaultdict
import numpy as np
from sklearn.metrics import roc_curve,precision_recall_curve,roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
D=R/'results'
methods=('B01','B02','B03','B04','B05','B08','D01','D02','D03','D04','D05','D06','D05weighted')
stored=[]
representatives={}
def labels(rows):
    ls=np.array([r['label']=='good' for r in rows])
    lg=np.array([[float(r[x]) for x in ('good','under','over')] for r in rows])
    exp=np.exp(lg-lg.max(1,keepdims=True))
    return ls,(exp/exp.sum(1,keepdims=True))[:,0]
def errors(y,p,t):
    return dict(false_acceptance=float((p[~y]>=t).mean()),false_rejection=float((p[y]<t).mean()))
for code in methods:
 for seed in (42,43,44,45,46):
    file=D/f'{code}_192_13939763_{seed}_predictions.csv'
    if not file.is_file():continue
    with file.open() as f:
        rows=list(csv.DictReader(f))
    cal=[r for r in rows if r['cohort']=='calibration']
    val=[r for r in rows if r['cohort']=='evaluation']
    y,p=labels(cal); vy,vp=labels(val)
    assert len(y)==300 and len(vy)==600 and not ({r['image_id'] for r in cal}&{r['image_id'] for r in val})
    test=dict(code=code,seed=seed,auc=float(roc_auc_score(~vy,1-vp)),
              ap=float(average_precision_score(~vy,1-vp)),fr_targets=[],recall_targets=[],cost=[])
    for q in (.05,.10,.20):
        threshold=float(np.quantile(p[y],q,method='lower'))
        test['fr_targets'].append(dict(target=q,threshold=threshold,calibration=errors(y,p,threshold),
                                       evaluation=errors(vy,vp,threshold)))
    for recall in (.80,.90,.95):
        threshold=float(np.nextafter(np.quantile(p[~y],recall,method='higher'),np.inf))
        test['recall_targets'].append(dict(target=recall,threshold=threshold,calibration=errors(y,p,threshold),
                                           evaluation=errors(vy,vp,threshold)))
    for cost in (1,2,5,10):
        # Equal weighting of the rates followed by the prespecified relative false-acceptance cost.
        candidates=np.unique(np.r_[0.,np.nextafter(p,np.inf),1.])
        t=min(candidates,key=lambda x:cost*errors(y,p,x)['false_acceptance']+errors(y,p,x)['false_rejection'])
        test['cost'].append(dict(fa_cost=cost,threshold=float(t),calibration=errors(y,p,t),evaluation=errors(vy,vp,t)))
    stored.append(test)
    if seed==42 and code in ('B01','B02','D05','D06','D05weighted'):
        representatives[code]=(vy,vp,test)
(D/'risk_results.json').write_text(json.dumps(stored,indent=2))
fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
for code,(y,p,r) in representatives.items():
    fpr,tpr,_=roc_curve(~y,1-p)
    precision,recall,_=precision_recall_curve(~y,1-p)
    axs[0,0].plot(fpr,tpr,label=code)
    axs[0,1].plot(recall,precision,label=code)
    a=[t['evaluation']['false_rejection'] for t in r['fr_targets']]
    b=[t['evaluation']['false_acceptance'] for t in r['fr_targets']]
    axs[1,0].plot(a,b,'.-',label=code)
    axs[1,1].plot([t['target'] for t in r['fr_targets']],a,'.-',label=code)
for ax,x,y in zip(axs.flat,('False rejection','Defect recall','Achieved false rejection','Calibration target false rejection'),
                ('Defect recall','Defect precision','Achieved false acceptance','Achieved evaluation false rejection')):
    ax.set_xlabel(x);ax.set_ylabel(y);ax.legend(fontsize=8)
axs[1,1].plot([0,.25],[0,.25],'--',color='gray')
fig.savefig(R/'figures/risk_operating_curves.png',dpi=140)
fig,ax=plt.subplots(figsize=(8,4.8),layout='constrained')
for code in ('B01','B02','D05','D06','D05weighted'):
 rows=[r for r in stored if r['code']==code]
 if not rows:continue
 y=[np.mean([r['cost'][i]['evaluation']['false_acceptance']*q+r['cost'][i]['evaluation']['false_rejection'] for r in rows])
    for i,q in enumerate((1,2,5,10))]
 ax.plot((1,2,5,10),y,'.-',label=code)
ax.set_xlabel('Relative false-acceptance cost');ax.set_ylabel('Evaluation cost-weighted error');ax.legend()
fig.savefig(R/'figures/cost_operating_curves.png',dpi=130)
print('Calibrated decision thresholds for',len(stored),'model runs')
