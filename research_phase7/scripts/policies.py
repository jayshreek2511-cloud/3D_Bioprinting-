"""Fit reliability policies only on calibration and report frozen exploratory evaluation."""
from collections import defaultdict
import json
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from score import R, CLASSES, table, write

SIGNALS=('msp','entropy','energy','mahalanobis','regularized_diagonal','knn5','ensemble_disagreement','stability')
TARGETS=(.5,.7,.8,.9,.95)
COSTS=(1,2,5,10)
CANDIDATES={
  'distribution':('mahalanobis','regularized_diagonal','knn5'),
  'confidence_distribution':('msp','mahalanobis'),
  'confidence_stability':('msp','stability'),
  'confidence_distribution_stability':('msp','mahalanobis','stability'),
  'confidence_distribution_stability_disagreement':('msp','mahalanobis','stability','ensemble_disagreement'),
}

def curve(y,s):
    order=np.argsort(s,kind='stable')
    n=np.arange(1,len(y)+1)
    return np.cumsum(y[order])/n

def measure(y,s):
    return dict(auroc=float(roc_auc_score(y,s)),ap=float(average_precision_score(y,s)),
                aurc=float(curve(y,s).mean()))

def reliability(y,s):
    bucket=np.minimum((s*10).astype(int),9)
    return [dict(bin=i,n=int((bucket==i).sum()),score=float(s[bucket==i].mean()),
                 error=float(y[bucket==i].mean())) for i in range(10) if np.any(bucket==i)]

def arr(rows,k):
    return np.array([float(r[k]) for r in rows])

def cutoff(s, q):
    return float(np.sort(s)[int(np.ceil(q*len(s)))-1])

def strength(y, pred, a, pat):
    acted=a>=0
    defect=y!=0
    return dict(coverage=float(acted.mean()),referral=float((~acted).mean()),
                binary_risk=float((a[acted]!=defect[acted]).mean()),
                subclass_risk=float((pred[acted]!=y[acted]).mean()),
                fa=float((a[defect]==0).mean()),good_flag=float((a[~defect]==1).mean()),
                good_not_accepted=float((a[~defect]!=0).mean()),
                class_coverage={k:float(acted[y==i].mean()) for i,k in enumerate(CLASSES)},
                by_pattern={k:dict(coverage=float(acted[pat==k].mean()),risk=float((a[acted & (pat==k)]!=defect[acted & (pat==k)]).mean()) if (acted & (pat==k)).any() else None)
                            for k in ('line','infill') if (pat==k).any()})

def asym(y,p,target,cost):
    boundaries=np.unique(np.r_[0.,p,1.])
    good=p>=boundaries[:,None]
    defect=p<=boundaries[:,None]
    counts=good.sum(1)[:,None]+defect.sum(1)
    weights=cost*(good[:,y!=0].sum(1)/(y!=0).sum())[:,None]+defect[:,y==0].sum(1)/(y==0).sum()
    valid=(boundaries[:,None]>boundaries)&(counts>=np.ceil(target*len(y)))
    valid &= counts==counts[valid].min()
    i,j=np.unravel_index(np.argmin(np.where(valid,weights,np.inf)),valid.shape)
    return float(boundaries[i]),float(boundaries[j])

def combinations(rows,mask,y,error):
    patterns=np.array([r['pattern'] for r in rows])
    strata=np.char.add(patterns[mask],y[mask].astype(str))
    folds=list(StratifiedKFold(5,shuffle=True,random_state=711).split(np.zeros(mask.sum()),strata))
    out={}
    scores={}
    for name,cols in CANDIDATES.items():
        x=np.column_stack([arr(rows,k) for k in cols])
        mdl=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500))
        oof=cross_val_predict(mdl,x[mask],error[mask],cv=folds,method='predict_proba')[:,1]
        mdl.fit(x[mask],error[mask])
        scores[name]=mdl.predict_proba(x)[:,1]
        out[name]=dict(columns=cols,oof=measure(error[mask],oof),
                       weights=mdl[-1].coef_[0].tolist(),intercept=float(mdl[-1].intercept_[0]),
                       fitted_feature_mean=mdl[0].mean_.tolist(),fitted_feature_scale=mdl[0].scale_.tolist())
    winner=min((k for k in out if k.startswith('confidence')),key=lambda k:out[k]['oof']['aurc'])
    names=('msp','mahalanobis','stability')
    x=np.column_stack([arr(rows,k) for k in names])
    oof=np.zeros(mask.sum())
    for fit,test in folds:
        scaler=StandardScaler().fit(x[mask][fit])
        oof[test]=scaler.transform(x[mask][test]).mean(1)
    scores['equal_z']=StandardScaler().fit(x[mask]).transform(x).mean(1)
    out['equal_z']=dict(columns=names,oof=measure(error[mask],oof))
    return scores,out,winner

def read_model(rows,model):
    data=[r for r in rows if r['model']==model and r['domain']=='real']
    cal=np.array([r['partition']=='calibration' for r in data])
    y=np.array([CLASSES.index(r['label']) for r in data])
    pred=np.array([CLASSES.index(r['predicted']) for r in data])
    pat=np.array([r['pattern'] for r in data])
    p=np.column_stack([arr(data,f'p_{k}') for k in CLASSES])
    error=y!=pred
    m={k:arr(data,k) for k in SIGNALS}
    return data,cal,y,pred,pat,p,error,m

def bootstrap_delta(y,pat,pred_a,s_a,pred_b,s_b):
    rng=np.random.default_rng(751)
    blocks=[np.flatnonzero((y==c)&(pat==k)) for c in range(3) for k in ('line','infill')]
    def evaluate(ix, pred, score):
        return float(curve((pred[ix]!=0)!=(y[ix]!=0),score[ix])[int(.8*len(ix))-1])
    result=[]
    for _ in range(500):
        ix=np.concatenate([rng.choice(v,len(v)) for v in blocks])
        result.append(evaluate(ix,pred_a,s_a)-evaluate(ix,pred_b,s_b))
    return np.quantile(result,[.025,.975]).tolist()

def main():
    rows=table(R/'results/per_image_scores.csv')
    out=dict(models={},interventions={},policies={},matched={},costs={},patterns={})
    models={}
    scored=[]
    for model in ('seed42','ensemble'):
        data,cal,y,pred,pat,p,error,m=read_model(rows,model)
        combos,cross,winner=combinations(data,cal,y,error)
        m.update(combos)
        model_result=dict(cv=cross,winner=winner,signal={},simulation={},domain={})
        base=[r for r in rows if r['model']==model and r['partition']=='base']
        sim=np.array([bool(int(r['error'])) for r in base])
        for k in SIGNALS:
            model_result['simulation'][k]=measure(sim,arr(base,k))
            if k!='stability':
                labels=np.r_[np.zeros((~cal).sum(),int),np.ones(len(base),int)]
                model_result['domain'][k]=measure(labels,np.r_[m[k][~cal],arr(base,k)])
        model_result['signal']={group:{k:measure(error[mask],values[mask]) for k,values in m.items()}
                 for group,mask in [('all',~cal),('line',~cal & (pat=='line')),('infill',~cal & (pat=='infill'))]}
        model_result['base_metrics']={k:dict(accuracy=float((~error[mask]).mean()),
                  f1=float(f1_score(y[mask],pred[mask],average='macro'))) for k,mask in
                  [('all',~cal),('line',~cal&(pat=='line')),('infill',~cal&(pat=='infill'))]}
        model_result['error_reliability']={k:reliability(error[~cal],m[k][~cal])
                                           for k in ('msp','distribution',winner)}
        out['models'][model]=model_result
        models[model]=(data,cal,y,pred,pat,p,error,m)
        scored.extend(dict(model=model,image_id=r['image_id'],partition=r['partition'],
                           **{k:float(s[i]) for k,s in combos.items()}) for i,r in enumerate(data))
    write(R/'results/per_image_combined.csv',scored)
    data,cal,y,pred,pat,p,error,m=models['ensemble']
    _,sc,sy,spred,spat,_,_,sm=models['seed42']
    assert np.array_equal(cal,sc) and np.array_equal(y,sy) and np.array_equal(pat,spat)
    assert [r['image_id'] for r in data]==[r['image_id'] for r in models['seed42'][0]]
    combined=out['models']['ensemble']['winner']
    policies={'confidence':(sm['msp'],spred),'ensemble_confidence':(m['msp'],pred),
              'distribution':(m['distribution'],pred),'stability':(m['stability'],pred),
              'combined':(m[combined],pred),'equal_weight':(m['equal_z'],pred)}
    out['policies']['no_referral']=strength(y[~cal],pred[~cal],(pred[~cal]!=0).astype(int),pat[~cal])
    ps=p[~cal,0]
    for q in TARGETS:
        key=str(q)
        out['policies'][key]={}
        out['matched'][key]={}
        out['patterns'][key]={}
        for name,(u,prediction) in policies.items():
            c=cutoff(u[cal],q)
            v=prediction[~cal]
            a=np.where(u[~cal]<=c,(v!=0).astype(int),-1)
            out['policies'][key][name]=dict(cutoff=c,**strength(y[~cal],v,a,pat[~cal]))
            order=np.argsort(u[~cal],kind='stable')[:int(np.ceil(q*(~cal).sum()))]
            mask=np.zeros(len(v),bool)
            mask[order]=True
            out['matched'][key][name]=strength(y[~cal],v,np.where(mask,(v!=0).astype(int),-1),pat[~cal])
            out['matched'][key][name]['within_pattern_matched']={}
            for pattern in ('line','infill'):
                local=(~cal)&(pat==pattern)
                index=np.argsort(u[local],kind='stable')[:int(np.ceil(q*local.sum()))]
                label=y[local][index]
                classification=prediction[local][index]
                out['matched'][key][name]['within_pattern_matched'][pattern]=float(
                    ((label!=0)!=(classification!=0)).mean())
            if name in ('ensemble_confidence','combined'):
                cpat={k:cutoff(u[cal & (pat==k)],q) for k in ('line','infill')}
                a=np.where(u[~cal]<=np.array([cpat[k] for k in pat[~cal]]),(v!=0).astype(int),-1)
                out['patterns'][key][name]=dict(cutoffs=cpat,**strength(y[~cal],v,a,pat[~cal]))
        out['costs'][key]={}
        for cost in COSTS:
            good,defect=asym(y[cal],p[cal,0],q,cost)
            a=np.where(ps>=good,0,np.where(ps<=defect,1,-1))
            subtype=np.where(a==0,0,p[~cal,1:].argmax(1)+1)
            entry=dict(good_cutoff=good,defect_cutoff=defect,**strength(y[~cal],subtype,a,pat[~cal]))
            out['costs'][key][str(cost)]=entry
        out['policies'][key]['asymmetric']=out['costs'][key]['5']
    out['bootstrap80_matched_combined_minus_ensemble']=bootstrap_delta(y[~cal],pat[~cal],pred[~cal],m[combined][~cal],pred[~cal],m['msp'][~cal])
    out['cost_grid']={str(cost):{q:{name:cost*x['fa']+x['good_flag'] for name,x in pp.items()}
                       for q,pp in out['policies'].items() if q!='no_referral'} for cost in COSTS}
    grouped=defaultdict(list)
    cal_ids={r['image_id'] for r in data if r['partition']=='calibration'}
    for r in table(R/'results/intervention_pairs.csv'):
        if r['image_id'] in cal_ids: continue
        grouped[r['model'],r['domain'],r['intervention']].append(r)
    for (model,domain,view),group in grouped.items():
        out['interventions'][f'{model}/{domain}/{view}']=dict(n=len(group),**{
            col:float(arr(group,col).mean()) for col in ('flip','js','confidence_delta','disagreement_delta','baseline_wrong','transformed_wrong')})
    results=R/'results/policy_metrics.json'
    results.write_text(json.dumps(out,indent=2))
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained',sharey=True)
    for ax,k in zip(axes,('all','line','infill')):
        mask=~cal if k=='all' else ~cal&(pat==k)
        for method,(score,prediction) in policies.items():
            value=(prediction[mask]!=0)!=(y[mask]!=0)
            ax.plot(np.arange(1,len(value)+1)/len(value),curve(value,score[mask]),label=method.replace('_',' '))
        ax.set(title=k.title(),xlabel='Retrospective coverage',ylabel='Acted binary risk')
    axes[0].legend(fontsize=7)
    fig.savefig(R/'figures/risk_coverage.png',dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,metric,ylabel in zip(axes,('binary_risk','fa'),('Acted binary risk','Defects accepted as Good')):
        ax.scatter(1,out['policies']['no_referral'][metric],color='black',label='No referral')
        for method in [*policies,'asymmetric']:
            vals=[out['policies'][str(q)][method] for q in TARGETS]
            ax.plot([x['coverage'] for x in vals],[x[metric] for x in vals],'o-',label=method.replace('_',' '))
        ax.set(xlabel='Achieved evaluation coverage',ylabel=ylabel)
    axes[0].legend(fontsize=7)
    fig.savefig(R/'figures/policy_operating_points.png',dpi=155)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,model in zip(axes,('seed42','ensemble')):
        ax.plot([0,1],[0,1],':',color='black')
        for name,bins in out['models'][model]['error_reliability'].items():
            points=ax.plot([x['score'] for x in bins],[x['error'] for x in bins],'.-',label=name)[0]
            ax.scatter([x['score'] for x in bins],[x['error'] for x in bins],
                       s=[10+2*np.sqrt(x['n']) for x in bins],color=points.get_color())
        ax.set(title=model,xlabel='Mean predicted error proxy',ylabel='Observed nominal error rate',xlim=(0,1),ylim=(0,1))
    axes[0].legend(fontsize=6)
    fig.savefig(R/'figures/error_reliability.png',dpi=155)
    plt.close(fig)
    print('Completed calibration-locked policy comparison')
if __name__=='__main__':
    main()
