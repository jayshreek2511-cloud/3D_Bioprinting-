from common import *
from scipy.stats import binomtest
cfg=load(R/'config.json');rng=np.random.default_rng(1604);B=cfg['bootstrap_replicates']
def pair(y,a,b):
 n=len(y);c=np.bincount(9*y+3*a+b,minlength=27)
 v=rng.multinomial(n,c/n,size=B).reshape(B,3,3,3)
 def f(m):
  d=np.diagonal(m,axis1=1,axis2=2);t=m.sum(2);p=m.sum(1)
  return np.divide(2*d,t+p,out=np.zeros_like(d,dtype=float),where=t+p!=0).mean(1)
 delta=f(v.sum(3))-f(v.sum(2));aa=int(((a==y)&(b!=y)).sum());bb=int(((a!=y)&(b==y)).sum())
 return dict(delta_f1=metric(y,a)['macro_f1']-metric(y,b)['macro_f1'],ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),delta_accuracy=float((a==y).mean()-(b==y).mean()),a_correct_b_wrong=aa,a_wrong_b_correct=bb,mcnemar_p=float(binomtest(aa,aa+bb,.5).pvalue) if aa+bb else 1.)
data={}
for key in cfg['models']:
 data[key]={(r['condition'],r['level'],r['image_id']):r for r in read(R/f'robustness/logits_{key}.csv.gz')}
out=[]
for a,b in [('Swin_51','Mobile_51'),('Swin_51','R18_51'),('Mobile_51','R18_51')]:
 assert data[a].keys()==data[b].keys()
 keys=list(data[a])
 for cond,lev in dict.fromkeys(k[:2] for k in keys):
  for domain in ['real','synthetic']:
   for pattern in ['all','line','infill']:
    ks=[k for k in keys if k[:2]==(cond,lev) and data[a][k]['domain']==domain and (pattern=='all' or data[a][k]['pattern']==pattern)]
    y=np.array([LABELS.index(data[a][k]['label']) for k in ks])
    def pred(m):return np.array([[float(data[m][k][s]) for s in LABELS] for k in ks]).argmax(1)
    out.append(dict(a=a,b=b,condition=cond,level=lev,domain=domain,pattern=pattern,n=len(y),**pair(y,pred(a),pred(b))))
write(R/'statistics/panel_model_pairs.csv',out)
summary=[]
for p in ['limitation1','limitation2']:
 for r in read(W/f'research_phase15/{p}/seed_summary.csv'):
  summary.append(dict(phase=15,experiment=p,method=r['method'],grid=r['grid'],split=r['split'],group=r['group'],seeds=r['seeds'],mean=r['mean_macro_f1'],sd=r['sample_sd'],minimum=r['minimum'],maximum=r['maximum'],values=r['seed_scores']))
rs=read(W/'research_phase14/limitation5/distillation_pilot.csv')
for method in ['supervised','distilled']:
 for split in ['validation','development']:
  vals=[float(r['macro_f1']) for r in rs if r['method']==method and r['split']==split]
  summary.append(dict(phase=14,experiment='distillation',method=method,grid='',split=split,group='all',seeds=len(vals),mean=float(np.mean(vals)),sd=float(np.std(vals,ddof=1)),minimum=min(vals),maximum=max(vals),values='|'.join(map(str,vals))))
write(R/'statistics/seed_summary.csv',summary)
print('Paired panel comparisons',len(out),'seed summaries',len(summary))
