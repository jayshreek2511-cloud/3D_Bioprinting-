"""Predeclared paired endpoint statistics, sensitivities and learning curves."""
from collections import defaultdict
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train import R,CFG,ROSTER,LABELS,table,metrics,csvwrite,dump
from lock import load

CONTRASTS={
    'fine_minus_coarse_attention':{'M03':1,'M02':-1},
    'fine_minus_coarse_static':{'M05':1,'M04':-1},
    'attention_minus_static_fine':{'M03':1,'M05':-1},
    'attention_minus_static_coarse':{'M02':1,'M04':-1},
    'fine_attention_minus_pool':{'M03':1,'M01':-1},
    'fine_attention_minus_R18':{'M03':1,'R18':-1},
    'grid_by_mixer_interaction':{'M03':1,'M02':-1,'M05':-1,'M04':1},
}

def bootstrap_predictions(y,pattern,models):
    rand=np.random.default_rng(2468)
    parts=[np.flatnonzero((pattern==pat)&(y==c)) for pat in ('line','infill') for c in range(3)]
    ix=np.concatenate([rand.choice(x,(500,len(x))) for x in parts],axis=1)
    results={}
    for name,pred in models.items():
        predicted=pred[ix]
        stored={}
        for k in ('all','line','infill'):
            use=(pattern[ix[0]]==k) if k!='all' else np.ones(ix.shape[1],bool)
            a=y[ix[:,use]]
            p=predicted[:,use]
            f=[]
            for c in range(3):
                f.append(2*((a==c)&(p==c)).sum(1)/(((a==c).sum(1)+(p==c).sum(1)).clip(1)))
            stored[k]=np.mean(f,axis=0)
        stored['infill_minus_line']=stored['infill']-stored['line']
        results[name]=stored
    return results

def deltas(scores,pred,rows,contrasts=CONTRASTS):
    y=np.array([LABELS.index(x['extrusion_class']) for x in rows])
    p=np.array([x['pattern'] for x in rows])
    boot=bootstrap_predictions(y,p,pred)
    output={}
    for contrast,weights in contrasts.items():
        output[contrast]={}
        for k in ('all','line','infill','infill_minus_line','defect_accept','good_to_over'):
            def value(m):
                if k=='infill_minus_line':return m['infill']['f1']-m['line']['f1']
                if k in ('good_to_over','defect_accept'):return m['all'][k]
                return m[k]['f1']
            samples=np.array([sum(w*value(scores[a,s]) for a,w in weights.items()) for s in CFG['primary_seed']])
            m=float(samples.mean())
            h=float(t.ppf(.975,len(samples)-1)*samples.std(ddof=1)/np.sqrt(len(samples)))
            result=dict(seeds=samples.tolist(),mean=m,seed_interval=[m-h,m+h])
            if k not in ('good_to_over','defect_accept'):
                fixed=np.mean([sum(w*boot[a,s][k] for a,w in weights.items()) for s in CFG['primary_seed']],axis=0)
                result['fixed_seed_image_interval']=np.quantile(fixed,[.025,.975]).tolist()
            output[contrast][k]=result
    return output

def main():
    seal=load(R/'manifests/evaluation_lock.json')
    selection=load(R/'configs/selection.json')
    roster=table(ROSTER)
    rows=[r for r in roster if r['partition']=='evaluation']
    fit=[r for r in roster if r['training_subset_seed']=='82001' and int(r['rank'])<=2000]
    yhash=np.array([int(r['dhash'],16) for r in rows],np.uint64)
    fhash=np.array([int(r['dhash'],16) for r in fit],np.uint64)
    close=np.bitwise_count(yhash[:,None]^fhash).min(1)
    primary={}
    fusion={}
    pred={}
    complete={}
    archive=[]
    training=[]
    for tag in seal['checkpoints']:
        name,pool,budget,seed=tag.split('_')
        data=table(R/'results'/f'{tag}_evaluation.csv')
        assert [r['image_id'] for r in data]==[r['image_id'] for r in rows]
        assert all(a['label']==b['extrusion_class'] and a['pattern']==b['pattern'] for a,b in zip(data,rows,strict=True))
        z=np.array([[float(r[k]) for k in LABELS] for r in data])
        score=metrics(rows,z)
        complete[tag]=score
        p,b,s=map(int,(pool,budget,seed))
        if p==82001 and b==2000 and name in CFG['models']:
            primary[name,s]=z
            pred[name,s]=z.argmax(1)
        if name in ('F01','F02'):
            fusion[name,s]=z
        normal=load(R/'results'/f'{tag}.json')
        for hist in normal['history']:
            training.append(dict(model=name,pool=p,budget=b,seed=s,update=hist['step'],loss=hist['loss'],
                     validation_all=hist['validation']['all']['f1'],validation_infill=hist['validation']['infill']['f1'],
                     validation_line=hist['validation']['line']['f1'],run_seconds=normal['seconds'],peak_mib=normal['peak_gpu_mib']))
        archive.extend(dict(model=name,pool=p,budget=b,seed=s,cohort=k,n=v['n'],f1=v['f1'],accuracy=v['accuracy'],
            defect_accept=v['defect_accept'],good_flag=v['good_flag'],good_to_over=v['good_to_over'],
            **{f'{c}_f1':v['class_f1'][i] for i,c in enumerate(LABELS)}) for k,v in score.items())
    csvwrite(R/'results/locked_metrics.csv',archive)
    csvwrite(R/'results/training_histories.csv',training)
    views={}
    for tag,mask in [('full',close>=0),('exclude_dhash_le4',close>4),('exclude_dhash_le6',close>6)]:
        matched=[r for r,v in zip(rows,mask,strict=True) if v]
        scores={k:metrics(matched,z[mask]) for k,z in primary.items()}
        views[tag]=dict(remaining=len(matched),n_by_pattern={k:sum(r['pattern']==k for r in matched) for k in ('line','infill')},
                       by_arm={name:{k:float(np.mean([scores[name,s][k]['f1'] for s in CFG['primary_seed']]))
                                     for k in ('all','line','infill')} for name in CFG['models']},
                       paired=deltas(scores,{k:v[mask] for k,v in pred.items()},matched))
    csvwrite(R/'results/evaluation_leakage_flags.csv',[dict(image_id=r['image_id'],pattern=r['pattern'],
              label=r['extrusion_class'],nearest_primary_fit_dhash=int(h)) for r,h in zip(rows,close)])
    by_budget={}
    across={}
    sets=CFG['efficiency_subsets']
    seeds=CFG['efficiency_seeds']
    selected=selection['selected_models']
    for n in CFG['efficiency_budgets']:
        group={}
        for model in selected:
            group[model]={}
            for k in ('all','infill','line'):
                subsets=np.array([[complete[f'{model}_{p}_{n}_{s}'][k]['f1'] for s in seeds] for p in sets])
                group[model][k]=dict(mean=float(subsets.mean()),subset_means=subsets.mean(1).tolist(),
                    subset_mean_sd=float(subsets.mean(1).std(ddof=1)),optimizer_sd_mean=float(subsets.std(1,ddof=1).mean()))
        by_budget[str(n)]=group
        across[str(n)]={ctl:{k:[float(np.mean([complete[f'{selected[0]}_{p}_{n}_{s}'][k]['f1']-
                      complete[f'{ctl}_{p}_{n}_{s}'][k]['f1'] for s in seeds])) for p in sets]
                      for k in ('all','infill','line')} for ctl in selected[1:]}
    cross_budget={ctl:{k:[float(np.mean([complete[f'{selected[0]}_{p}_2000_{s}'][k]['f1']-
                       complete[f'{ctl}_{p}_4000_{s}'][k]['f1'] for s in seeds])) for p in sets]
                       for k in ('all','infill','line')} for ctl in selected[1:]}
    fusion_deltas={}
    if selection['fusion_gate']:
        fdata=fusion|{k:v for k,v in primary.items() if k[0] in ('M02','M03')}
        fusion_deltas=deltas({k:metrics(rows,v) for k,v in fdata.items()},
                             {k:v.argmax(1) for k,v in fdata.items()},rows,
                             {'fusion_attention_minus_coarse':{'F01':1,'M02':-1},
                              'fusion_attention_minus_fine':{'F01':1,'M03':-1},
                              'fusion_attention_minus_static':{'F01':1,'F02':-1},
                              'fusion_static_minus_coarse_attention':{'F02':1,'M02':-1}})
    dump(R/'results/statistics.json',dict(views=views,efficiency=by_budget,efficiency_paired=across,
        attention_2000_minus_control_4000=cross_budget,run_evaluation=complete,fusion=fusion_deltas))
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout='constrained')
    for ax,k in zip(axes,('all','line','infill')):
        for model in selected:
            v=[by_budget[str(n)][model][k] for n in CFG['efficiency_budgets']]
            ax.errorbar(CFG['efficiency_budgets'],[item['mean'] for item in v],
                        [item['subset_mean_sd'] for item in v],marker='o',label=model,capsize=3)
        ax.set(xscale='log',xlabel='Task-fit images (half real)',ylabel='Macro F1',title=k.title())
        ax.set_xticks(CFG['efficiency_budgets'],labels=CFG['efficiency_budgets'])
    axes[0].legend()
    fig.savefig(R/'figures/learning_curves.png',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for name in CFG['models']:
        values=[[i['validation_infill'] for i in training if i['model']==name and i['pool']==82001
                 and i['budget']==2000 and i['update']==step] for step in CFG['validation_updates']]
        ax.plot(CFG['validation_updates'],[np.mean(v) for v in values],'o-',label=name)
    ax.set(xlabel='Matched optimizer updates',ylabel='Validation infill macro F1')
    ax.legend(ncol=3)
    fig.savefig(R/'figures/validation_convergence.png',dpi=160)
    print('Completed locked statistics, paired intervals, and diagnostic curves')

if __name__=='__main__':
    main()
