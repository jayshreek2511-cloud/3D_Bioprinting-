"""Summarize paired-seed evidence and make comparable plots and report data."""
from pathlib import Path
from collections import defaultdict
import csv,json,re,hashlib
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]
D=R/'results'
F=R/'figures'

def average(v):
    return float(np.mean(v)) if len(v) else None
def stats(v):
    x=np.asarray(v,float); n=len(x)
    if n==0:return None
    mean=float(x.mean())
    sd=float(x.std(ddof=1)) if n>1 else None
    half=float(t.ppf(.975,n-1)*sd/np.sqrt(n)) if sd is not None else None
    return dict(n=n,mean=mean,sd=sd,lo=mean-half if half is not None else None,hi=mean+half if half is not None else None,
                positive=int((x>1e-10).sum()),values=x.tolist())
def get(r,k='evaluation',m='macro_f1'):
    return r['scores'][k][m]
def pairs(a,b,k='evaluation',m='macro_f1'):
    return stats([get(b[s],k,m)-get(a[s],k,m) for s in sorted(set(a)&set(b))])
def read(p):
    return json.loads(p.read_text())

phase4=R.parent/'research_phase4'
old={i:read(D/f'E01_mixed_0.1_{i}.json') for i in range(42,50)}
width={i:read(D/f'E02_mixed_0.1_{i}.json') for i in range(42,50)}
assert all(old[i]['sampler_sha256']==width[i]['sampler_sha256'] and
           old[i]['initial_state_sha256']==width[i]['initial_state_sha256'] for i in old)
for i in (42,43,44):
 for name,z in [('E01',old),('E02',width)]:
  expected=read(phase4/'results'/f'{name}_mixed_0.1_{i}.json')
  assert expected['sampler_sha256']==z[i]['sampler_sha256']
  expected_scores, actual_scores = expected['scores']['real'], z[i]['scores']['real']
  # Runtime is recorded separately and varies with device load.
  assert ({k:v for k,v in expected_scores.items() if k!='inference_seconds'} ==
          {k:v for k,v in actual_scores.items() if k!='inference_seconds'})
a={}
fields=['real','trajectory_base','palette_held_palette','real_line','real_infill','real_dhash_excluded']
# Phase 4 used real_line and real_infill cohort keys. Preserve unknowns if a source is older.
for flag,seedset in [('old',[42,43,44]),('new',[45,46,47,48,49])]:
  x,y=({s:z[s] for s in seedset} for z in (old,width))
  a[flag]={k:dict(base=stats([get(r,k) for r in x.values()]),geometry=stats([get(r,k) for r in y.values()]),
                  delta=pairs(x,y,k))
           for k in fields if k in x[seedset[0]]['scores']}
  a[flag]['error_delta']={m:pairs(x,y,'real',m) for m in ('defective_to_good','good_to_over')}
  a[flag]['good_to_under_delta']=stats([(y[s]['scores']['real']['confusion'][0][1]-
                                          x[s]['scores']['real']['confusion'][0][1])/200 for s in seedset])
  a[flag]['width_mae']=stats([get(r,'trajectory_base','width_mae_mask_px') for r in y.values()])
  bf=np.asarray([get(x[i],'real') for i in seedset]); dr=np.asarray([get(y[i],'real')-get(x[i],'real') for i in seedset])
  a[flag]['baseline_vs_delta_correlation']=float(np.corrcoef(bf,dr)[0,1])
  a[flag]['leave_one_seed_out_mean']=[float(np.delete(dr,i).mean()) for i in range(len(dr))]
table=[]
models=defaultdict(dict)
eff=defaultdict(dict)
for p in D.glob('*.json'):
    m=re.fullmatch(r'([A-Z0-9a-z]+)_(\d+)_(\d+)_(\d+)',p.stem)
    if not m:continue
    code,size,subset,seed=m.groups();size,subset,seed=int(size),int(subset),int(seed)
    if seed==97:continue
    r=read(p)
    table.append(r)
    if code.startswith('EFF'):
        eff[(code,size)][(subset,seed)]=r
    else:models[code][seed]=r
for c in ('B02','B03','B04','B05','B06','B07','B08'):
 for i in models[c]:
    assert models['B01'][i]['sampling_sha256']==models[c][i]['sampling_sha256']
    assert models['B01'][i]['initial_state_sha256']==models[c][i]['initial_state_sha256']
for control,candidate in [('D03','D04'),('D05','D06'),('D05','D05weighted'),('D08control','D08')]:
 for i in models[candidate]:
    assert models[control][i]['sampling_sha256']==models[candidate][i]['sampling_sha256']
    assert models[control][i]['initial_state_sha256']==models[candidate][i]['initial_state_sha256']
for size in (96,192,768):
 for i in eff['EFF06',size]:
    assert eff['EFF05',size][i]['sampling_sha256']==eff['EFF06',size][i]['sampling_sha256']
    assert eff['EFF05',size][i]['initial_state_sha256']==eff['EFF06',size][i]['initial_state_sha256']
summ={}
for code,arms in sorted(models.items()):
    summ[code]=dict(scores={k:{m:stats([get(r,k,m) for r in arms.values() if k in r['scores'] and m in r['scores'][k]])
                               for m in ('macro_f1','good_to_over','good_to_under','defective_to_good','good_rejection')}
                            for k in next(iter(arms.values()))['scores']},
               seconds=stats([r['seconds'] for r in arms.values()]),seed_count=len(arms),
               target_exposures=stats([r['target_exposures'] for r in arms.values()]),
               aux={name:stats([r['aux'][name] for r in arms.values() if name in r['aux']])
                    for name in {k for r in arms.values() for k in r['aux']}},
               exposures=next(iter(arms.values()))['exposures'])
contrasts={}
for a0,b0 in [('B01','B02'),('B03','B02'),('B04','B02'),('B05','B02'),('B01','B08'),('D03','D04'),
              ('D05','D06'),('D08control','D08'),('F01','F02'),('F01','F03'),('F01','F04'),
              ('F05','F06'),('F01','F07'),('G01','G02'),('G01','G03'),('G04','G02')]:
    contrasts[a0+'→'+b0]={k:pairs(models[a0],models[b0],k) for k in
                          ('evaluation','new_base','new_held_palette','new_zoom')}
new_confirm=a['new']['real']['delta']
gate=bool(new_confirm['positive']>=4 and new_confirm['mean']>0 and
          all(contrasts[c]['evaluation']['mean']>0 for c in ('B03→B02','B04→B02','B05→B02')))
ef={}
for size in (96,192,768):
    y={}
    for code in ('EFF02','EFF05','EFF06'):
        value=eff[code,size]
        y[code]={m:stats([get(r,k,metric) for r in value.values()]) for m,k,metric in
             [('f1','evaluation','macro_f1'),('line','evaluation_line','macro_f1'),
              ('infill','evaluation_infill','macro_f1'),('fa','evaluation','defective_to_good'),
              ('fr','evaluation','good_rejection')]}
        y[code]['cost']=stats([r['seconds'] for r in value.values()])
        y[code]['recall']=[stats([r['scores']['evaluation']['recall'][i] for r in value.values()]) for i in range(3)]
        y[code]['subset_means']={str(s):average([get(r) for k,r in value.items() if k[0]==s]) for s in sorted({k[0] for k in value})}
        y[code]['within_subset_optimizer_range']=average([max(get(r) for k,r in value.items() if k[0]==s)-
              min(get(r) for k,r in value.items() if k[0]==s) for s in {k[0] for k in value}])
    y['delta']=pairs(eff['EFF05',size],eff['EFF06',size])
    y['delta_by_subset']={str(s):pairs({i:r for i,r in eff['EFF05',size].items() if i[0]==s},
                                     {i:r for i,r in eff['EFF06',size].items() if i[0]==s})
                         for s in sorted({k[0] for k in eff['EFF06',size]})}
    ef[size]=y
z=read(D/'zoom_ratio_check.json')
harm=read(R/'manifests/harmonized_widths.json')
vis=[r for r in harm if r['visible_median'] is not None]
hd=dict(n=len(harm),paired_optical=len(vis),optical_median_absolute_difference=float(np.median([
      abs(r['median']-r['visible_median']) for r in vis])) if vis else None,
      zoom_pairs=len(z),scale_change_median=float(np.median([r['zoom_width']/r['base_width']-1 for r in z])),
      ratio_abs_change_median=float(np.median([abs(r['zoom_width_over_bore']/r['base_width_over_bore']-1) for r in z])))
summary=dict(replication=a,arms=summ,contrasts=contrasts,efficiency=ef,calibration_gate_passed=gate,
             geometry=hd,train_runs=len(table)+16,
             model_wall_seconds=sum(r['seconds'] for r in table)+sum(r['seconds'] for r in list(old.values())+list(width.values())))
(D/'summary.json').write_text(json.dumps(summary,indent=2))
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for name,z,color in [('Classification',old,'#16677b'),('Width',width,'#c65a24')]:
 for i,r in z.items():
    ax[0].plot([h['step'] for h in r['history']],[h['metrics']['macro_f1'] for h in r['history']],
               '.-',alpha=.34,color=color,label=name if i==42 else None)
for i,k in enumerate(fields):
 if k not in a['new']: continue
 q=a['new'][k]['delta']; ax[1].errorbar(q['mean'],i,xerr=[[q['mean']-q['lo']],[q['hi']-q['mean']]],fmt='o')
ax[0].legend();ax[0].set_xlabel('Updates');ax[0].set_ylabel('Held trajectory macro F1')
ax[1].axvline(0,color='gray');ax[1].set_yticks(range(len(fields)),fields);ax[1].set_xlabel('Width minus baseline, 5-seed mean and t interval')
fig.savefig(F/'replication_learning_curves.png',dpi=130);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for name in ('EFF02','EFF05','EFF06'):
 xx=sorted(ef)
 yy=[ef[i][name]['f1']['mean'] for i in xx];err=[ef[i][name]['f1']['sd'] for i in xx]
 ax[0].errorbar(xx,yy,yerr=err,fmt='o-',label=name)
 xx=sorted(ef)
 yy=[ef[i][name]['fa']['mean'] for i in xx]
 ax[1].plot(xx,yy,'o-',label=name)
for i,axis in enumerate(ax):
 axis.set_xscale('log',base=2);axis.set_xticks([96,192,768],['96','192','768'])
 axis.set_xlabel('Distinct eligible real images');axis.set_ylabel('Macro F1' if i==0 else 'False acceptance');axis.legend()
fig.savefig(F/'data_efficiency.png',dpi=135);plt.close(fig)
fig,axs=plt.subplots(1,4,figsize=(12,4),layout='constrained')
for ax,name in zip(axs,('B01','B02','D05','D06')):
 mat=np.array(models[name][42]['scores']['evaluation']['confusion'])
 ax.imshow(mat,vmin=0,vmax=200,cmap='Blues')
 ax.set_title(name+' | seed 42');ax.set_xticks(range(3),['Good','Under','Over'],rotation=35)
 ax.set_yticks(range(3),['Good','Under','Over']);ax.set_xlabel('Predicted');ax.set_ylabel('Actual')
 for i in range(3):
  for j in range(3):ax.text(j,i,int(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>105 else 'black')
fig.savefig(F/'confusion_matrices.png',dpi=135);plt.close(fig)
print('Assembled',summary['train_runs'],'runs and summaries. Calibration gate:',gate)
