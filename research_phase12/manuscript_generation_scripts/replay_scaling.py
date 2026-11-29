from pathlib import Path
import csv,json,re,statistics,collections
from scipy.stats import t
R=Path(__file__).resolve().parents[1]; W=R.parent
def read(path):
    with (W/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def load(path):return json.loads((W/path).read_text(encoding='utf-8-sig'))
def write(name,headers,rows):
    with (R/'verified_results'/f'{name}.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(headers);w.writerows(rows)
def md(path):
    for s in (W/path).read_text(encoding='utf-8-sig').splitlines():
        if s.startswith('| ') and '---' not in s:yield [x.strip() for x in s.strip('|').split('|')]
def f(n):return f'{100*float(n):.3f}'
P8B='research_phase8b/results/locked_metrics.csv'; P8C='research_phase8c/results/cohort_metrics.csv'
P9='research_phase9/results/cohort_metrics.csv'; P10='research_phase10/results/checkpoint_metrics.csv'
headers=['Model','Fit N','Draw / recipe','Seed','Updates','Fit presentations','Overall F1 %','Line F1 %','Infill F1 %','Accuracy %']
data=collections.defaultdict(list)
def pivot(path,fn):
    groups=collections.defaultdict(dict)
    for r in read(path):
        meta=fn(r)
        if meta is not None and r['cohort'] in ('all','line','infill'):groups[tuple(meta)][r['cohort']]=r
    for (protocol,arm,n,draw,seed,s),values in groups.items():
        if set(values)=={'all','line','infill'}:
            data[protocol].append([arm,int(n),draw,int(seed),int(s),int(s)*64,*[f(values[g]['f1']) for g in ('all','line','infill')],f(values['all']['accuracy'])])
pivot(P8B,lambda r:('phase8b',r['model'],r['budget'],r['pool'],r['seed'],360))
pivot(P8C,lambda r:('phase8c',r['model'],r['budget'],r['pool']+'/'+r['recipe'],r['seed'],r['step']))
def identify(r,phase):
    x=re.fullmatch(r'(.+)_(scale_\d+|fullreal|full|real_\d+|matchedmix_\d+|source_.+)_(\d+)_s(\d+)',r['checkpoint'])
    if not x:return None
    a,group,seed,step=x.groups()
    if phase=='phase10' and group.startswith('scale_'):return None
    n={'full':480725,'fullreal':322543}.get(group)
    if n is None and group.rsplit('_',1)[-1].isdigit():n=group.rsplit('_',1)[-1]
    if n is None:
        histories=next((h for h in read('research_phase9/results/training_histories.csv') if h['run']==r['checkpoint'].rsplit('_s',1)[0]),None)
        if histories:n=histories['fit_images']
    if n is None:return None
    suffix=('balanced' if group.startswith('scale_') else 'small_source') if phase=='phase9' else (
        'full_mixed' if group=='full' else 'full_real' if group=='fullreal' else 'source_control')
    return phase+'_'+suffix,a,n,group,seed,step
pivot(P9,lambda r:identify(r,'phase9')); pivot(P10,lambda r:identify(r,'phase10'))
# Record whether each reported metric corresponds to the original validation-selected horizon.
locks9=load('research_phase9/configs/evaluation_lock.json')['runs']; locks10=load('research_phase10/configs/lock.json')['trainings']
for r in data['phase9_balanced']:
    arm,n,group,seed,step,*_=r
    if n==50000 and arm in ('Mobile','Swin') and seed in (51,52):
        selected=locks9.get(f'{arm}_{group}_{seed}',{}).get('selection')
        if step in (2160,selected):data['phase10_source_control'].append(r.copy())
for protocol, rows in data.items():
    rows.sort(key=lambda r:(r[1],r[0],r[2],r[4],r[3]))
    selection=[]
    for a,n,d,seed,step,*_ in rows:
        if protocol.startswith('phase9'):lock=locks9.get(f'{a}_{d}_{seed}')
        elif protocol.startswith('phase10'):lock=locks10.get(f'{a}_{d}_{seed}') or locks9.get(f'{a}_{d}_{seed}')
        else:lock=None
        selection.append('yes' if lock and lock['selection']==step else 'no' if lock else '—')
    write(protocol,headers+['Validation selected'],[r+[v] for r,v in zip(rows,selection)])
    aggregate=collections.defaultdict(list)
    for a,n,d,seed,step,ex,*scores in rows:
        aggregate[a,n,d,step,ex].append([float(z) for z in scores])
    out=[]
    for (a,n,d,s,ex),vectors in aggregate.items():
        vals=list(zip(*vectors)); cells=[]
        for v in vals:
            m=statistics.mean(v); sd=statistics.stdev(v) if len(v)>1 else None
            ci=t.ppf(.975,len(v)-1)*sd/len(v)**.5 if sd is not None else None
            cells.extend([f'{m:.3f}',f'{sd:.3f}' if sd is not None else '—',f'[{m-ci:.3f}, {m+ci:.3f}]' if ci is not None else '—'])
        out.append([a,n,d,s,ex,len(vectors),*cells])
    labs=['Model','Fit N','Draw / recipe','Updates','Presentations','Seeds']
    for label in ('Overall','Line','Infill','Accuracy'):labs.extend([label+' mean %',label+' SD pp',label+' descriptive seed 95% interval %'])
    write(protocol+'_seed_summary',labs,out)
validation=[]
for k,z in locks10.items():
    if '_scale_' in k:continue
    for q in z['history']:
        mm=q['validation']; step=q['step']
        validation.append([k,step,64*step,int(step==z['selection']),*[f(mm[j]['f1']) for j in ('all','line','infill')],f(mm['all']['accuracy'])])
write('phase10_validation_horizons',['Run','Updates','Presentations','Validation selected','Overall F1 %','Line F1 %','Infill F1 %','Accuracy %'],validation)
src=list(md('research_phase10/REAL_ONLY_TRAINING_RESULTS.md'))
for name,s in [('matched_source_contrasts',[x for x in src if len(x)==9 and '/' in x[1] and x[1].split('/')[0] in ('50000','100000')]),
               ('full_roster_contrasts',[x for x in src if len(x)==9 and x[1] in ('1440/1440','2880/2880','5040/7512','selected/selected')])]:
    write(name,['Model','Horizon / cohort','Endpoint','Real-only F1','Mixed F1','Seed 51 pp','Seed 52 pp','Mean pp','Archived 95% seed interval pp'],s)
p11=load('research_phase11/results/classification.json')
p11_out=[]
for key,scores in p11.items():
  for mask,record in scores.items():
   for cohort,v in record.items():
    if cohort in ('all','line','infill','real_line','real_infill','synthetic_line','synthetic_infill','real','synthetic'):
        p11_out.append([key,mask,cohort,v['n'],f(v['f1'][0]) if 'f1' in v else '—',f(v['macro_f1']),f(v['accuracy'])])
write('phase11_frozen_test',['Model_seed','Benchmark','Slice','N','Good class F1 %','Macro F1 %','Accuracy %'],p11_out)
# Preserve original contrast intervals, pooled estimates and experimental context without recomputing them.
for phase,name in [('8b','DATA_EFFICIENCY_RESULTS'),('8b','ATTENTION_SPECIFICITY_RESULTS'),('8c','DATA_EFFICIENCY_RESULTS'),('8c','PRETRAINED_ARCHITECTURE_COMPARISON'),('9','ARCHITECTURE_SCALING_RESULTS'),('9','REAL_SYNTHETIC_DATA_EFFICIENCY'),('10','FULL_DATASET_TRAINING_RESULTS'),('10','REAL_ONLY_TRAINING_RESULTS'),('11','STATISTICAL_COMPARISON')]:
    (R/'verified_results'/f'archived_phase{phase}_{name}.md').write_bytes((W/f'research_phase{phase}/{name}.md').read_bytes())
for k,v in data.items():print(k,len(v),sorted(set(x[1] for x in v)),sorted(set(x[0] for x in v)))
assert {500,1000,2000,4000,10000,25000,50000,100000,480725,322543}<=set(r[1] for rr in data.values() for r in rr)
