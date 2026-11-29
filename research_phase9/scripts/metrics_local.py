"""Numerical metrics shared by portable Phase 8C result analysis."""
from pathlib import Path
import csv,json
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax,rel_entr
from scipy.stats import t

R=Path(__file__).resolve().parents[1]
LABELS=('good','under','over')

def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))

def tab(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def parts(rows):
    return np.array([LABELS.index(r['label']) for r in rows]),np.array([r['pattern'] for r in rows])

def read(tag,cohort='evaluation'):
    rows=tab(R/'results'/f'{tag}_{cohort}.csv')
    return rows,np.array([[float(r[k]) for k in LABELS] for r in rows])

def scores(y,p,pattern):
    out={}
    for k in ('all','line','infill'):
        split=np.ones(len(y),bool) if k=='all' else pattern==k
        a=y[split]
        b=p[split]
        mat=np.bincount(3*a+b,minlength=9).reshape(3,3)
        tp=mat.diagonal()
        c=2*tp/(mat.sum(0)+mat.sum(1)).clip(1)
        out[k]=dict(n=len(a),accuracy=float((a==b).mean()),f1=float(c.mean()),class_f1=c.tolist(),
                    precision=(tp/mat.sum(0).clip(1)).tolist(),recall=(tp/mat.sum(1).clip(1)).tolist(),
                    confusion=mat.tolist(),defect_accept=float(mat[1:,0].sum()/mat[1:].sum()),
                    good_flag=float(mat[0,1:].sum()/mat[0].sum()),good_over=float(mat[0,2]/mat[0].sum()))
    return out

def paired(values):
    a=np.asarray(values)
    m=float(a.mean())
    half=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return dict(mean=m,deltas=a.tolist(),interval=[m-half,m+half])

def temp(z,y):
    fit=minimize_scalar(lambda v:-np.log(softmax(z/np.exp(v),axis=1)[np.arange(len(y)),y].clip(1e-15)).mean(),
                       bounds=(-3,3),method='bounded')
    assert fit.success
    return float(np.exp(fit.x))

def reliability(p,y):
    conf=p.max(1)
    error=p.argmax(1)!=y
    group=np.minimum((conf*10).astype(int),9)
    bins=[dict(n=int((group==i).sum()),score=float(conf[group==i].mean()),observed=float((~error[group==i]).mean()))
          for i in range(10) if (group==i).any()]
    risk=np.cumsum(error[np.argsort(-conf,kind='stable')])/np.arange(1,len(y)+1)
    return dict(nll=float(-np.log(p[np.arange(len(y)),y].clip(1e-15)).mean()),
                brier=float(((p-np.eye(3)[y])**2).sum(1).mean()),
                ece=sum(r['n']*abs(r['score']-r['observed']) for r in bins)/len(y),
                aurc=float(risk.mean()),risk=risk.tolist(),bins=bins)

def referral(pc,p,y,pat):
    score=pc.max(1); conf=p.max(1); pred=p.argmax(1)
    out={}
    for q in (.5,.7,.8,.9,.95,1.):
        cut=float(np.sort(score)[-int(np.ceil(q*len(score)))]) if q<1 else 0.
        k=conf>=cut
        out[str(q)]=dict(cutoff=cut,coverage=float(k.mean()),acted_error=float((pred[k]!=y[k]).mean()),
            defect_accept=float((k[y!=0]&(pred[y!=0]==0)).mean()),
            good_flag=float((k[y==0]&(pred[y==0]!=0)).mean()),
            referral_class={name:float((~k[y==i]).mean()) for i,name in enumerate(LABELS)},
            referral_pattern={g:float((~k[pat==g]).mean()) for g in ('line','infill')})
    return out

def intervention(a,b,y):
    middle=(a+b)/2
    return dict(flip=int(a.argmax()!=b.argmax()),js=float((rel_entr(a,middle).sum()+rel_entr(b,middle).sum())/2),
                conf_delta=float(b.max()-a.max()),base_agreement=int(a.argmax()==y),agreement=int(b.argmax()==y))
