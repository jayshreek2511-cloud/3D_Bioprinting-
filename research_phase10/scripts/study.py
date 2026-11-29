"""Consolidate primary conclusions, exposure comparisons, leakage masks and figures."""
from collections import defaultdict
from policies import *
from metrics10 import paired
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

def main():
    cfg=load('configs/protocol.json');lock=load('configs/lock.json')
    outcomes=load('results/checkpoint_statistics.json')
    rs=load('results/latency_statistics.json');pp=load('results/policies.json')
    bounds=load('results/primary_bounds.json')
    m=cfg['primary']
    gates=dict(overall=bounds['overall']['lower95']>=-m['f1_loss_margin'],
      infill=bounds['infill']['lower95']>=-m['infill_loss_margin'],
      defect_accept=bounds['defect_accept']['upper95']<=m['false_accept_harm_margin'])
    for panel,stat in rs['primary'].items():
        gates[f'{panel}_latency']=stat['mean_ratio_upper95']<=m['mean_latency_ratio']
        gates[f'{panel}_tail']=stat['p95_ratio_upper95']<=m['p95_latency_ratio']
    exposure={}
    for a in MODELS:
        def stat(tags):
            return {k:float(np.mean([outcomes[tag][k]['f1'] for tag in tags])) for k in ('all','line','infill')}
        exposure[a]={str(s):stat([f'{a}_full_{seed}_s{s}' for seed in cfg['paired_seeds']]) for s in cfg['full_updates']}
        exposure[a]['selected']=stat([lock['selected']['full'][f'{a}_{s}'] for s in cfg['paired_seeds']])
        exposure[a]['balanced_100k_2160']=stat([f'{a}_scale_100000_{s}_s2160' for s in cfg['paired_seeds']])
        exposure[a]['end_minus_balanced_100k']={k:paired([outcomes[f'{a}_full_{i}_s7512'][k]['f1']-
                     outcomes[f'{a}_scale_100000_{i}_s2160'][k]['f1'] for i in cfg['paired_seeds']])
                     for k in ('all','line','infill')}
    source={}
    fullreal={}
    for a in cfg['real_only_models']:
        source[a]={}
        fullreal[a]={}
        for x, y in ((1440,1440),(2880,2880),(5040,7512),('selected','selected')):
            real_tags=[(lock['source'][f'{a}_fullreal_{s}']['selected'] if x=='selected' else f'{a}_fullreal_{s}_s{x}')
                       for s in cfg['paired_seeds']]
            mix_tags=[(lock['selected']['full'][f'{a}_{s}'] if y=='selected' else f'{a}_full_{s}_s{y}')
                      for s in cfg['paired_seeds']]
            fullreal[a][f'{x}/{y}']={}
            for g in ('all','line','infill'):
                u=[outcomes[t][g]['f1'] for t in real_tags]
                v=[outcomes[t][g]['f1'] for t in mix_tags]
                fullreal[a][f'{x}/{y}'][g]=dict(real=u,mixed=v,difference=paired([i-j for i,j in zip(u,v,strict=True)]))
        for n,b in [('50000','scale_50000'),('100000','matchedmix_100000')]:
            arm=f'real_{n}'
            for horizon in ('matched','selected'):
                def tag(stem,seed):
                    pref=f'{a}_{stem}_{seed}'
                    if stem.startswith('scale'):
                        return f'{pref}_s2160' if horizon=='matched' else lock['selected'][n][f'{a}_{seed}']
                    return lock['source'][pref][horizon]
                tables=[[outcomes[tag(k,s)] for s in cfg['paired_seeds']] for k in (arm,b)]
                source[a][f'{n}/{horizon}']={g:dict(real=[x[g]['f1'] for x in tables[0]],mixed=[x[g]['f1'] for x in tables[1]],
                    difference=paired([x[g]['f1']-y[g]['f1'] for x,y in zip(*tables,strict=True)]))
                    for g in ('all','line','infill')}
    masks=defaultdict(list)
    for r in rows('manifests/perceptual_masks.csv'):masks[r['budget']].append(r)
    view={}
    preds=defaultdict(dict)
    for r in rows('results/routing_predictions.csv.gz'):
        if r['policy'] in (*MODELS,'R18/entropy/20/replace'):
            assert r['image_id'] not in preds[r['budget'],r['policy']]
            preds[r['budget'],r['policy']][r['image_id']]=r['predicted']
    for b,z in masks.items():
        view[b]={}
        for lim in (0,3,4,6):
            g=[r for r in z if int(r['nearest_dhash'])>lim] if lim else z
            y,p=arrays(g)
            item=dict(n=len(g),line=int((p=='line').sum()),infill=int((p=='infill').sum()))
            if all(np.sum((y==a)&(p==k))>=5 for a in range(3) for k in ('line','infill')):
                item['scores']={m:scores(y,np.array([LABELS.index(preds[b,m][r['image_id']]) for r in g]),p)
                                 for m in (*MODELS,'R18/entropy/20/replace')}
                if b=='full':
                    item['primary_bounds']=paired_bound(y,p,
                     np.array([LABELS.index(preds[b,'R18/entropy/20/replace'][r['image_id']]) for r in g]),
                     np.array([LABELS.index(preds[b,lock['primary_comparator']][r['image_id']]) for r in g]))
            view[b][str(lim)]=item
    save('results/study.json',dict(gates=gates,passed=all(gates.values()),exposure=exposure,real_vs_mix=source,
                                  full_real_vs_natural=fullreal,leakage=view))
    plots(pp,rs,exposure,lock,cfg)
    print('Completed Phase 10 synthesis')

def plots(pp,rs,exposure,lock,cfg):
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    for ax,g in zip(axes,('all','infill')):
        for a in MODELS:
            z=exposure[a]
            ax.plot(cfg['full_updates'],[z[str(i)][g] for i in cfg['full_updates']],'o-',label=a)
            ax.set(xlabel='Matched optimizer updates',ylabel='Macro F1',title='Overall' if g=='all' else 'Infill')
    axes[0].legend()
    fig.savefig(R/'figures/full_exposure.png',dpi=240);plt.close(fig)
    style={'R18':('ResNet18','#1b6ca8','o'),'Mobile':('MobileNetV3-Large','#a95d00','s'),
           'Swin':('Swin-Tiny','#664198','^'),
           'R18/entropy/20/replace':('ResNet18 → Swin, 20%','#167655','D'),
           'R18/entropy/30/replace':('ResNet18 → Swin, 30%','#167655','P'),
           'Mobile/entropy/20/replace':('MobileNetV3-Large → Swin, 20%','#a95d00','P')}
    fig,axes=plt.subplots(1,2,figsize=(12.5,4),sharey=True,layout='constrained')
    for ax,pan in zip(axes,('balanced','natural_proxy')):
        for n,v in rs['by_policy'].items():
            b,p,k=n.split('/',2)
            if b!='full' or p!=pan:continue
            f=pp['full/51']['policies'][k]['metrics']['all']['f1']
            _,color,marker=style.get(k,('Other measured policies','#7b858e','x'))
            ax.scatter(v['mean'],f,color=color,marker=marker,s=54 if k in style else 29,zorder=3 if k in style else 2)
        ax.set(xlabel='Mean measured latency (ms)',title=pan.replace('_',' ').title())
        ax.grid(axis='y',color='#dbe2e6',linewidth=.7)
    axes[0].set_ylabel('Nominal macro F1')
    handles=[Line2D([],[],label=label,color=color,marker=marker,linestyle='none')
             for label,color,marker in (*style.values(),('Other measured policies','#7b858e','x'))]
    axes[1].legend(handles=handles,fontsize=8,loc='center left',bbox_to_anchor=(1.01,.5),frameon=False)
    fig.savefig(R/'figures/full_latency_pareto.png',dpi=240);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
    q=pp['full/51']['policies']
    for k in (*MODELS,'R18/entropy/20/replace'):
        ys=q[k]['reliability']['risk']
        ax.plot(np.arange(1,len(ys)+1)/len(ys),ys,label=k)
    ax.set(xlabel='Retrospective coverage',ylabel='Nominal risk among acted images')
    ax.legend(fontsize=8)
    fig.savefig(R/'figures/full_risk_coverage.png',dpi=240)
    plt.close(fig)

if __name__=='__main__':main()
