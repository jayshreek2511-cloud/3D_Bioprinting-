"""Summarize controlled appearance and transition stress, then test geometry by bake."""
from collections import defaultdict
import json
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from infer import CLASSES, R, frozen_source, table, write
from reliability import read_logits, score

def direction(row):
    if row['transition_status']!='post_step':
        return row['transition_status']
    start,end=map(int,row['bake_id'].split('-')[-2:])
    return 'rising' if start<end else 'falling'

def grouped(rows, *fields):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return [dict(zip(fields,key),n=len(members),
                 accuracy=float(1-np.mean([r['error'] for r in members])),
                 confidence=float(np.mean([r['confidence'] for r in members])),
                 high_confidence_errors=sum(r['error'] and r['confidence']>=.9 for r in members),
                 entropy=float(np.mean([r['entropy'] for r in members])))
            for key,members in sorted(groups.items())]

def cv(x, y, groups):
    oof=np.zeros(len(y))
    for fit,test in LeaveOneGroupOut().split(x,y,groups):
        if len(np.unique(y[fit]))<2:return None
        mdl=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1))
        mdl.fit(x[fit],y[fit])
        oof[test]=mdl.predict_proba(x[test])[:,1]
    return oof

def error_scores(y, u):
    return dict(auc=float(roc_auc_score(y,u)),average_precision=float(average_precision_score(y,u)))

def geometry(rows):
    validated={r['geometry']:r['base_width_over_bore'] for r in
               json.loads(frozen_source('results/zoom_ratio_check.json').read_text())}
    sample=[r for r in rows if r['appearance']=='base' and r['geometry'] in validated]
    assert len(sample)==len(validated)==56
    y=np.array([r['error'] for r in sample])
    g=np.array([r['bake'] for r in sample])
    conf=1-np.array([r['confidence'] for r in sample])
    widths=np.array([validated[r['geometry']] for r in sample])
    # Ratio and absolute distance from the bore are geometric features, not label definitions.
    geom=lambda w:np.column_stack([w,np.abs(w-1)])
    result=dict(n=len(y),errors=int(y.sum()),bakes=len(set(g)),by_trajectory={},labels={},
                raw_confidence=error_scores(y,conf))
    for k in CLASSES:
        v=np.array([r['nominal']==k for r in sample])
        result['labels'][k]=dict(n=int(v.sum()),median_ratio=float(np.median(widths[v])),
                                 errors=int(y[v].sum()))
    outputs={}
    for name,x in [('confidence',conf[:,None]),('geometry',geom(widths)),
                   ('combined',np.column_stack([conf,geom(widths)]))]:
        outputs[name]=cv(x,y,g)
        result[name]=error_scores(y,outputs[name])
    rng=np.random.default_rng(4839)
    # Shuffle within outer train and held bake independently, preserving membership.
    shuffled=[]
    for i in range(100):
        values=np.zeros(len(y))
        for fit,test in LeaveOneGroupOut().split(widths,y,g):
            x_fit=np.column_stack([conf[fit],geom(rng.permutation(widths[fit]))])
            x_test=np.column_stack([conf[test],geom(rng.permutation(widths[test]))])
            mdl=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,C=1))
            mdl.fit(x_fit,y[fit])
            values[test]=mdl.predict_proba(x_test)[:,1]
        shuffled.append(error_scores(y,values))
    result['combined_shuffled']={m:np.quantile([a[m] for a in shuffled],[.025,.5,.975]).tolist()
                                 for m in ('auc','average_precision')}
    for trajectory in sorted({r['trajectory'] for r in sample}):
        mask=np.array([r['trajectory']==trajectory for r in sample])
        result['by_trajectory'][trajectory]=dict(n=int(mask.sum()),errors=int(y[mask].sum()),
             **({name:error_scores(y[mask],value[mask]) for name,value in outputs.items()} if len(set(y[mask]))==2 else {}))
    write(R/'results/geometry_oof.csv',[dict(image_id=r['image_id'],ratio=w,error=int(e),
         **{k:v[i] for k,v in outputs.items()}) for i,(r,w,e) in enumerate(zip(sample,widths,y))])
    return result

def main():
    meta=json.loads(frozen_source('manifests/independent_synthetic.json').read_text())
    ids=[r['image_id'] for r in meta]
    z=read_logits(R/'results/B06_42_logits.csv',ids)
    p=softmax(z,axis=1)
    rows=[dict(image_id=r['image_id'],bake=r['bake_id'],trajectory=r['trajectory'],
               appearance=r['appearance_id'],geometry=r['geometry_id'],frame=r['frame_id'],
               frames_after_step=r['frame_id']-r['step_anchor'] if r['step_anchor'] is not None else '',
               phase=direction(r),nominal=r['nominal_class'],pattern=r['pattern'],
               confidence=float(q.max()),entropy=float(score(q[None,:],'entropy')[0]),
               prediction=CLASSES[q.argmax()],error=int(CLASSES[q.argmax()]!=r['nominal_class']))
          for r,q in zip(meta,p)]
    write(R/'results/simulation_per_image.csv',rows)
    base=[r for r in rows if r['appearance']=='base']
    matched={r['geometry']:r for r in base}
    assert len(matched)==107
    paired={}
    for appearance in ('held_palette','zoom'):
        pairs=[(matched[r['geometry']],r) for r in rows if r['appearance']==appearance]
        assert all(a['nominal']==b['nominal'] for a,b in pairs)
        paired[appearance]=dict(n=len(pairs),flips=sum(a['prediction']!=b['prediction'] for a,b in pairs),
            accuracy_delta=float(np.mean([a['error']-b['error'] for a,b in pairs])),
            confidence_delta=float(np.mean([b['confidence']-a['confidence'] for a,b in pairs])),
            newly_wrong_high_confidence=sum(not a['error'] and b['error'] and b['confidence']>=.9 for a,b in pairs))
    out=dict(appearance=grouped(rows,'appearance'),phases=grouped(base,'phase'),
             trajectories=grouped(base,'trajectory'),bakes=grouped(rows,'trajectory','bake','appearance','phase'),
             paired=paired,geometry=geometry(rows))
    real_ids=[r['image_id'] for r in table(frozen_source('manifests/frozen_real_risk.csv')) if r['partition']=='evaluation']
    out['seed_sensitivity']={}
    for seed in (42,43,44):
        path=R/'results'/f'B06_{seed}_logits.csv'
        sim=softmax(read_logits(path,ids),axis=1)
        real=softmax(read_logits(path,real_ids),axis=1)
        base_index=np.array([r['appearance']=='base' for r in rows])
        base_sim=sim[base_index]
        separation=roc_auc_score(np.r_[np.zeros(len(real)),np.ones(len(base_sim))],
                                 np.r_[score(real,'max'),score(base_sim,'max')])
        actual=np.array([CLASSES.index(r['nominal']) for r in base])
        out['seed_sensitivity'][str(seed)]=dict(
            base_accuracy=float((base_sim.argmax(1)==actual).mean()),
            base_confidence=float(base_sim.max(1).mean()),
            uncertainty_sim_vs_real_auroc=float(separation))
    (R/'results/simulation.json').write_text(json.dumps(out,indent=2))
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,block,key in [(axes[0],'appearance','appearance'),(axes[1],'phases','phase')]:
        sub=out[block]
        idx=np.arange(len(sub))
        ax.bar(idx-.18,[r['accuracy'] for r in sub],width=.36,label='Agreement with nominal class')
        ax.bar(idx+.18,[r['confidence'] for r in sub],width=.36,label='Mean confidence')
        ax.set_xticks(idx,[r[key] for r in sub],rotation=17)
        ax.set_ylim(0,1)
    axes[0].legend(fontsize=8)
    fig.savefig(R/'figures/simulation_stress.png',dpi=150)
    print('Controlled simulation and grouped geometry analyses complete')

if __name__=='__main__':
    main()

