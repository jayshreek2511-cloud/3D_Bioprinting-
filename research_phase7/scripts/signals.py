"""Compute transparent familiarity and stability signals on the frozen cohorts."""
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors

R=Path(__file__).resolve().parents[1]
SEEDS=(42,43,44)

def kl(p,q):
    return (p*(np.log(p.clip(1e-15))-np.log(q.clip(1e-15)))).sum(-1)

def js(p,q):
    mid=(p+q)/2
    return (kl(p,mid)+kl(q,mid))/2

def features(train, test, answer):
    scale=np.maximum(train.std(0),1e-4)
    mean=train.mean(0)
    a=(train-mean)/scale
    b=(test-mean)/scale
    centroids=np.stack([a[answer==k].mean(0) for k in range(3)])
    residual=a-centroids[answer]
    fit=LedoitWolf().fit(residual)
    delta=b[:,None,:]-centroids[None,:,:]
    mah=np.einsum('nci,ij,ncj->nc',delta,fit.precision_,delta,optimize=True).min(1)**.5
    var=(residual**2).mean(0)
    diagonal=np.sqrt(np.min((delta**2/(.8*var+.2)).sum(2),axis=1))
    distance=NearestNeighbors(n_neighbors=5,algorithm='brute',n_jobs=2).fit(a).kneighbors(b)[0].mean(1)
    return dict(mahalanobis=mah,regularized_diagonal=diagonal,knn5=distance),float(fit.shrinkage_)

def signals(z, p, feature_members):
    member=softmax(z,axis=2)
    o=dict(msp=1-p.max(1),entropy=-(p*np.log(p.clip(1e-15))).sum(1),
           energy=-logsumexp(z,axis=2).mean(0),ensemble_disagreement=kl(member,p[None,:,:]).mean(0))
    o.update({name:np.mean([r[name] for r in feature_members],axis=0) for name in feature_members[0]})
    return o

def reference_scores(answer):
    logits=[]
    views=[]
    members=[]
    shrinkage=[]
    for seed in SEEDS:
        with np.load(R/'results'/f'extracted_{seed}.npz') as f:
            logits.append(f['logits'].astype('float64'))
            views.append(f['real_views'].astype('float64'))
            stats,shrink=features(f['train'].astype('float64'),f['features'].astype('float64'),answer)
            members.append(stats)
            shrinkage.append(shrink)
    z=np.stack(logits)
    per_net=softmax(z,axis=2)
    pv=softmax(np.stack(views),axis=3)
    out={}
    for mode,subset in [('seed42',slice(0,1)),('ensemble',slice(None))]:
        p=per_net[subset].mean(0)
        real_views=pv[subset].mean(0)
        m=signals(z[subset],p,members[subset])
        if mode=='seed42':
            m['ensemble_disagreement']=kl(per_net,per_net.mean(0)).mean(0)
        m['synthetic_test_confidence']=p.max(1)
        out[mode]=dict(p=p,scores=m,real_views=real_views)
    (R/'configs/feature_fit_diagnostics.json').write_text(json.dumps(dict(shrinkage=shrinkage),indent=2))
    return out,pv
