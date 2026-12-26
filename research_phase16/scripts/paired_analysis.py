from common import *
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score,average_precision_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cfg=load(R/'config.json')
rng=np.random.default_rng(cfg['bootstrap_seed'])
B=cfg['bootstrap_replicates']
def paired(y,a,b):
 n=len(y)
 counts=np.bincount(9*y+3*a+b,minlength=27)
 samples=rng.multinomial(n,counts/n,size=B).reshape(B,3,3,3)
 ca=samples.sum(3);cb=samples.sum(2)
 def scores(c):
  d=np.diagonal(c,axis1=1,axis2=2);t=c.sum(2);p=c.sum(1)
  f=np.divide(2*d,t+p,out=np.zeros_like(d,dtype=float),where=t+p!=0).mean(1)
  rec=np.divide(d,t,out=np.zeros_like(d,dtype=float),where=t!=0)
  return f,d.sum(1)/n,rec
 fa,aa,ra=scores(ca);fb,ab,rb=scores(cb)
 ma=metric(y,a);mb=metric(y,b)
 ac=int(((a==y)&(b!=y)).sum());bc=int(((a!=y)&(b==y)).sum())
 q=lambda v:[float(x) for x in np.quantile(v,[.025,.975])]
 return dict(n=n,delta_f1=ma['macro_f1']-mb['macro_f1'],f1_ci=q(fa-fb),delta_accuracy=ma['accuracy']-mb['accuracy'],accuracy_ci=q(aa-ab),delta_recall=(np.array(ma['recall'])-mb['recall']).tolist(),recall_ci=[q((ra-rb)[:,i]) for i in range(3)],a_correct_b_wrong=ac,a_wrong_b_correct=bc,discordant_prediction=int((a!=b).sum()),mcnemar_exact_p=float(binomtest(ac,ac+bc,.5).pvalue) if ac+bc else 1.)
def extra(y,z):
 p=probs(z);pred=p.argmax(1);conf=p.max(1);err=pred!=y
 bins=np.minimum((conf*10).astype(int),9)
 ece=sum((bins==i).mean()*abs(float(conf[bins==i].mean())-float((~err)[bins==i].mean())) for i in range(10) if (bins==i).any())
 return dict(**metric(y,pred),ece=float(ece),mean_confidence=float(conf.mean()),error_auroc=float(roc_auc_score(err,1-conf)) if len(np.unique(err))==2 else None,error_ap=float(average_precision_score(err,1-conf)) if err.any() else None)
def flat(m):
 return {k:v for k,v in m.items() if not isinstance(v,list)}
allmetrics=[];details=[]
for model in cfg['models']:
 data=read(R/f'robustness/logits_{model}.csv.gz')
 clean={r['image_id']:r for r in data if r['condition']=='clean'}
 groups=[('real','all'),('real','line'),('real','infill'),('synthetic','all'),('synthetic','line'),('synthetic','infill')]
 conditions=list(dict.fromkeys((r['condition'],r['level']) for r in data))
 for cond,lev in conditions:
  subset=[r for r in data if r['condition']==cond and r['level']==lev]
  for domain,pattern in groups:
   rs=[r for r in subset if r['domain']==domain and (pattern=='all' or r['pattern']==pattern)]
   y=np.array([LABELS.index(r['label']) for r in rs]);z=np.array([[float(r[k]) for k in LABELS] for r in rs])
   cz=np.array([[float(clean[r['image_id']][k]) for k in LABELS] for r in rs])
   a=z.argmax(1);b=cz.argmax(1)
   m=extra(y,z);c=metric(y,b);p=paired(y,a,b)
   row=dict(model=model,condition=cond,level=lev,domain=domain,pattern=pattern,n=len(y),**flat(m),absolute_f1_decrease=c['macro_f1']-m['macro_f1'],relative_f1_decrease=(c['macro_f1']-m['macro_f1'])/c['macro_f1'] if c['macro_f1'] else None,flip_rate=float((a!=b).mean()),confidence_change=float(probs(z).max(1).mean()-probs(cz).max(1).mean()),delta_f1_ci_low=p['f1_ci'][0],delta_f1_ci_high=p['f1_ci'][1])
   for i,k in enumerate(LABELS):row['precision_'+k]=m['precision'][i];row['recall_'+k]=m['recall'][i]
   allmetrics.append(row);details.append(dict(model=model,condition=cond,level=int(lev),domain=domain,pattern=pattern,metrics=m,perturbed_minus_clean=p))
write(R/'robustness/metrics.csv',allmetrics);dump(R/'robustness/paired_details.json',details)
for domain in ['real','synthetic']:
 fig,axes=plt.subplots(2,4,figsize=(15,7),sharey=True)
 for ax,cond in zip(axes.flat,cfg['perturbations']):
  for model in cfg['models']:
   rs=[r for r in allmetrics if r['model']==model and r['domain']==domain and r['pattern']=='all' and r['condition'] in ['clean',cond]]
   rs.sort(key=lambda r:int(r['level']))
   ax.plot([int(r['level']) for r in rs],[100*r['macro_f1'] for r in rs],marker='o',label=model)
  ax.set(title=cond,xlabel='Severity',xticks=[0,1,2,3],ylim=(0,102))
 axes.flat[7].axis('off');axes.flat[7].legend(*axes.flat[0].get_legend_handles_labels(),loc='center')
 fig.suptitle(domain+' · macro F1 (%)');fig.tight_layout();fig.savefig(R/f'robustness/curves_{domain}.png',dpi=150);plt.close(fig)
print('Robustness metrics',len(allmetrics))
# Retrospective paired scoring of saved official predictions; no model selection.
manifest=read(W/'research_phase11/manifests/official_test.csv.gz')
manifest=[r for r in manifest if r['status']=='readable']
ids=[r['image_id'] for r in manifest]
y=np.array([LABELS.index(r['label']) for r in manifest])
pred={}
for key in cfg['models']:
 rs=read(W/f'research_phase11/results/predictions_{key}.csv.gz')
 assert [r['image_id'] for r in rs]==ids
 pred[key]=np.array([[float(r[k]) for k in LABELS] for r in rs]).argmax(1)
out=[]
for a,b in [('Swin_51','Mobile_51'),('Swin_51','R18_51'),('Mobile_51','R18_51')]:
 for group in ['all','line','infill']:
  mask=np.ones(len(y),bool) if group=='all' else np.array([r['pattern']==group for r in manifest])
  out.append(dict(a=a,b=b,group=group,**paired(y[mask],pred[a][mask],pred[b][mask])))
dump(R/'statistics/official_paired.json',out)
print('Official paired recalculation',len(y),out[0]['delta_f1'],out[0]['f1_ci'])
# Existing seed summaries are descriptive, with shared development data.
seedrows=[]
for r in read(W/'research_phase15/paired_seed_contrasts.csv'):
 seedrows.append(dict(source='phase15',experiment=r['folder'],contrast=r['contrast'],group=r['group'],seed1=r['seed151_pp'],seed2=r['seed152_pp'],seed3=r['seed153_pp'],mean_pp=r['mean_pp'],sd_pp=r['sample_sd_pp']))
rs=read(W/'research_phase14/limitation5/distillation_pilot.csv')
for split in ['validation','development']:
 vals=[]
 for seed in ['141','142']:
  get=lambda method:float(next(r['macro_f1'] for r in rs if r['seed']==seed and r['split']==split and r['method']==method))
  vals.append(100*(get('distilled')-get('supervised')))
 seedrows.append(dict(source='phase14',experiment='distillation',contrast='distilled minus supervised',group=split,seed1=vals[0],seed2=vals[1],seed3='',mean_pp=float(np.mean(vals)),sd_pp=float(np.std(vals,ddof=1))))
write(R/'statistics/seed_contrasts.csv',seedrows)
