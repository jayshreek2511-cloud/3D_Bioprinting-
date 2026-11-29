from common import *
import numpy as np
from scipy.special import softmax,log_softmax
from sklearn.metrics import roc_auc_score,average_precision_score

def confusion(y,p):
    return np.bincount(3*y+p,minlength=9).reshape(3,3)
def divide(a,b):
    return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
def metrics(c):
    d=np.diagonal(c,axis1=-2,axis2=-1)
    actual=c.sum(-1); pred=c.sum(-2); n=actual.sum(-1)
    pp=divide(d,pred); rr=divide(d,actual); f=divide(2*d,actual+pred)
    acc=divide(d.sum(-1),n); macro=f.mean(-1)
    return dict(n=n,accuracy=acc,macro_precision=pp.mean(-1),macro_recall=rr.mean(-1),macro_f1=macro,
      weighted_f1=divide((f*actual).sum(-1),n),balanced_accuracy=rr.mean(-1),precision=pp,recall=rr,f1=f,
      defective=c[...,1:,:].sum((-1,-2)),good=actual[...,0],under=actual[...,1],over=actual[...,2],
      defect_to_good=c[...,1:,0].sum(-1),good_to_defect=c[...,0,1:].sum(-1),under_to_over=c[...,1,2],over_to_under=c[...,2,1],
      true_class_counts=actual,predicted_class_counts=pred,confusion=c)
def serialize(value):
    if isinstance(value,dict):return {k:serialize(v) for k,v in value.items()}
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    return value
def band(a,alpha=.05):return np.quantile(a,[alpha/2,1-alpha/2]).tolist()
def paired(y,a,b,s,rng):
    c1=np.zeros((2000,3,3),int);c2=c1.copy()
    for cell in np.unique(s):
        k=s==cell; truth=int(y[k][0]); n=int(k.sum())
        joint=np.bincount(3*a[k]+b[k],minlength=9)
        z=rng.multinomial(n,joint/n,size=2000).reshape(2000,3,3)
        c1[:,truth,:]+=z.sum(2);c2[:,truth,:]+=z.sum(1)
    return metrics(c1),metrics(c2)
def reliability(y,z,entry):
    logp=log_softmax(z/entry['temperature'],axis=1); p=np.exp(logp); pred=p.argmax(1); conf=p.max(1)
    err=pred!=y; n=len(y); rank=np.argsort(-conf,kind='stable')
    # Compute risk at the end of each confidence tie. Coverage counts image IDs.
    endpoints=np.r_[np.flatnonzero(np.diff(conf[rank])!=0),n-1]
    cover=(endpoints+1)/n; risk=np.cumsum(err[rank])[endpoints]/(endpoints+1)
    bins=[]
    for i in range(10):
        k=(conf>=i/10)&((conf<(i+1)/10) if i<9 else (conf<=1))
        bins.append(dict(lo=i/10,hi=(i+1)/10,n=int(k.sum()),
            confidence=float(conf[k].mean()) if k.any() else None,accuracy=float((~err[k]).mean()) if k.any() else None))
    points={}
    for name,cut in {'1.0':0.,**entry['referral_cutoffs']}.items():
        a=conf>=cut; c=confusion(y[a],pred[a])
        points[name]=dict(cutoff=cut,n_all=n,n_acted=int(a.sum()),n_referred=int((~a).sum()),
            true_defective=int((y!=0).sum()),true_good=int((y==0).sum()),
            defective_acted=int((a&(y!=0)).sum()),good_acted=int((a&(y==0)).sum()),
            defective_referred=int((~a&(y!=0)).sum()),good_referred=int((~a&(y==0)).sum()),acted=serialize(metrics(c)))
    positions=np.unique(np.linspace(0,len(endpoints)-1,min(250,len(endpoints)),dtype=int))
    return dict(n=n,nll=float(-logp[np.arange(n),y].mean()),brier=float(np.square(p-np.eye(3)[y]).sum(1).mean()),
      ece=sum(x['n']*abs(x['confidence']-x['accuracy']) for x in bins if x['n'])/n,bins=bins,
      error_detection_auroc=float(roc_auc_score(err,1-conf)) if 0<err.sum()<n else None,
      error_detection_ap=float(average_precision_score(err,1-conf)) if err.any() else None,
      error_prevalence=float(err.mean()),aurc=float(np.sum(np.diff(np.r_[0,cover])*risk)),
      high_confidence_error_count=int((err&(conf>=.9)).sum()),
      coverage=cover[positions].tolist(),risk=risk[positions].tolist(),referral=points), p
def main():
    lock=locked()
    roster_file=R/'manifests/official_test.csv.gz'
    assert sha(roster_file)==load(R/'results/integrity.json')['manifest_sha256']
    rows=[r for r in read(roster_file) if r['status']=='readable']
    metadata=[r['image_id'] for r in rows]
    y=np.array([LABELS.index(r['label']) for r in rows])
    domain=np.array([r['domain'] for r in rows]); pattern=np.array([r['pattern'] for r in rows])
    real=domain=='real'; line=pattern=='line'
    s=(~real)*6+(~line)*3+y
    d={r['image_id']:int(r['distance']) for r in read(R/'manifests/perceptual_masks.csv.gz')}
    exact=np.array([r['leakage_filtered']=='1' for r in rows])
    distance=np.array([d.get(r['image_id'],-1) for r in rows])
    assert np.all(distance[exact]>=0)
    benchmarks={'released':np.ones(len(rows),bool),'exact_filtered':exact,**{f'dhash_gt_{k}':exact&(distance>k) for k in (3,4,6)}}
    groups={'all':np.ones(len(rows),bool),'real':real,'synthetic':~real,'line':line,'infill':~line,
        'real_line':real&line,'real_infill':real&~line,'synthetic_line':~real&line,'synthetic_infill':~real&~line}
    scores={}; reli={}; predictions={}; all_errors=[]
    for key,entry in lock['models'].items():
        data=list(read(R/'results'/f'predictions_{key}.csv.gz'))
        assert [r['image_id'] for r in data]==metadata
        z=np.array([[float(r[l]) for l in LABELS] for r in data])
        a=z.argmax(1); predictions[key]=a; scores[key]={};reli[key]={}
        for name,mask in benchmarks.items():
            scores[key][name]={k:serialize(metrics(confusion(y[g&mask],a[g&mask]))) for k,g in groups.items() if (g&mask).any()}
            masses=np.bincount(s[mask],minlength=12)
            if np.all(masses):
                c=np.zeros((3,3))
                for j in range(12):
                    m=mask&(s==j); c+=confusion(y[m],a[m])/masses[j]/12
                scores[key][name]['balanced_12_strata']=serialize(metrics(c))
                # Exact N is the number of images underlying the equal-strata estimate.
                scores[key][name]['balanced_12_strata']['underlying_n']=int(mask.sum())
            if name not in ('released','exact_filtered'):continue
            reli[key][name]={}
            for g,check in groups.items():
                k=check&mask
                reli[key][name][g],pr=reliability(y[k],z[k],entry)
                if name=='released' and g=='all':
                    for i in np.flatnonzero((a!=y)&(pr.max(1)>=.9)):
                        all_errors.append(dict(model=key,image_id=metadata[i],domain=domain[i],pattern=pattern[i],label=LABELS[y[i]],
                                               predicted=LABELS[a[i]],confidence=float(pr[i,a[i]])))
    comparison={}
    rng=np.random.default_rng(lock['evaluation']['seed']); ref=lock['primary']
    for name,m in benchmarks.items():
        comparison[name]={}
        for group,g in groups.items():
            k=m&g
            if not k.any():continue
            p=predictions[ref][k]; yy=y[k]; group_scores=scores[ref][name][group]
            base,_=paired(yy,p,p,s[k],rng)
            result={'n':int(k.sum()),'primary_intervals':{endpoint:band(base[endpoint]) for endpoint in ('accuracy','macro_f1')},'paired':{}}
            for opponent in lock['comparators']:
                u=predictions[opponent][k]
                x,b=paired(yy,p,u,s[k],rng)
                result['paired'][opponent]={endpoint:dict(point=group_scores[endpoint]-scores[opponent][name][group][endpoint],
                     ci95=band(x[endpoint]-b[endpoint]),ci97_5=band(x[endpoint]-b[endpoint],.025))
                     for endpoint in ('macro_f1','accuracy')}
            comparison[name][group]=result
    save(R/'results/classification.json',scores); save(R/'results/reliability.json',reli)
    save(R/'results/statistics.json',comparison)
    if all_errors:write(R/'results/high_confidence_errors.csv.gz',all_errors)
    print('Reproduced frozen classification, paired bootstrap and calibrated reliability on',len(rows),'images',flush=True)
if __name__=='__main__':main()
