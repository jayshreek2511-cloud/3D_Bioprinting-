from pathlib import Path
import json,csv,re,shutil
R=Path(__file__).resolve().parents[1]; W=R.parent
P8=W/'research_phase8b'; P9=W/'research_phase9'; P10=W/'research_phase10'; P11=W/'research_phase11'
F=R/'figures'; T=R/'tables'
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def mdrows(p):
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('| ') and '---' not in line:
            yield [c.strip() for c in line.strip().strip('|').split('|')]
def table(name,header,rows):
    rows=list(rows)
    with (T/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f);out.writerow(header);out.writerows(rows)
    (T/(name+'.md')).write_text('\n'.join('| '+' | '.join(map(str,row))+' |' for row in [header,['---']*len(header),*rows])+'\n',encoding='utf-8')
C=load(P11/'results/classification.json'); S=load(P11/'results/statistics.json'); Q=load(P11/'results/reliability.json')
I=load(P11/'results/integrity.json'); L=load(P11/'FINAL_TEST_LOCK.json')
D=load(P10/'results/study.json'); E=load(P10/'results/policies.json')['full/51']['policies']
A=load(P10/'results/latency_statistics.json'); H=load(P11/'results/computational.json')
models=['R18','Mobile','Swin']; label={'R18':'ResNet18','Mobile':'MobileNetV3-Large','Swin':'Swin-Tiny'}
primary='Swin_51'; keys=['Swin_51','R18_51','Mobile_51']
subgroups=['real','synthetic','real_line','real_infill','synthetic_line','synthetic_infill']
masks=['released','exact_filtered','dhash_gt_3','dhash_gt_4','dhash_gt_6']
def pc(x):return f'{100*x:.3f}'
def pct(x):return f'{100*x:.2f}'
def f1(m,g='all',b='released'):return C[m][b][g]['macro_f1']
source_rows=list(mdrows(P10/'REAL_ONLY_TRAINING_RESULTS.md'))
small=[[int(x[0]),x[3],*map(float,x[4:7])] for x in mdrows(W/'research_phase8c/DATA_EFFICIENCY_RESULTS.md') if x[0].isdigit() and len(x)==9]
scale=[[int(x[0]),x[2],*map(float,x[3:6])] for x in mdrows(P9/'ARCHITECTURE_SCALING_RESULTS.md') if x[0].isdigit() and x[1]=='selected']
attention=[[x[0],x[1],float(x[5]),x[6],x[7]] for x in mdrows(P8/'ATTENTION_SPECIFICITY_RESULTS.md') if x[0].startswith(('attention minus','fine attention'))]
source=[[x[0],x[1],x[2],*x[3:]] for x in source_rows if x[1].endswith('/matched')]
def tables():
    eligible=load(P9/'results/eligibility.json')['natural_strata']
    from collections import Counter
    official_train=Counter()
    path=W/'research_audit/manifests/dataset_counts.csv'
    with path.open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['split']=='train':official_train['/'.join(row[k] for k in ('domain','pattern','class'))]+=int(row['count'])
    assert sum(official_train.values())==488316
    table('dataset',['Domain pattern class','Official train','Eligible fit','Official test','Exact-filtered test'],
          [[k.replace('/',' · '),official_train[k],eligible[k],v,I['strata']['filtered'][k]] for k,v in I['strata']['release'].items()])
    table('architecture',['Model','Parameters','Selected classifier','MACs per image','Peak MiB'],[[label[k],H['models'][k+'_51']['parameters'], 'Three-class linear output',H['models'][k+'_51']['macs'],f"{H['models'][k+'_51']['peak_allocated_mib']:.2f}"] for k in models])
    table('configurations',['Study','Fit membership','Replicates','Exposure / selection'],[
       ['Attention controls','2K balanced primary','3 paired optimizer seeds','Matched Phase 8B fixed checkpoint'],['Pretrained efficiency','500 to 4K balanced','3 draws × 2 seeds','1,440 matched updates'],
       ['Balanced scaling','4K to 100K nested balanced','3 seeds','Validation-selected within budget'],['Full mixture','480,725 eligible','2 paired seeds','1,440 / 2,880 / 7,512 updates'],
       ['Source control','50K / 100K real or matched 50:50','2 paired seeds','2,160 matched updates'],['Frozen test','122,380 released images','Seed 51 primary, seed 52 descriptive','One frozen protocol']])
    table('attention',['Contrast','Endpoint','Mean pp','Seed interval pp','Image interval pp'],attention)
    table('small_data',['Fit count','Arm','Macro F1','Line F1','Infill F1'],small)
    table('balanced_scale',['Fit count','Arm','Macro F1','Line F1','Infill F1'],scale)
    table('natural_exposure',['Arm','Step','Macro F1 %','Line F1 %','Infill F1 %'],[[k,j,*[pc(D['exposure'][k][j][g]) for g in ('all','line','infill')]] for k in models for j in ('1440','2880','7512')])
    table('source',['Arm','Budget','Slice','Real-only F1','Mixed F1','Seed 51 pp','Seed 52 pp','Mean pp','Seed interval pp'],source)
    table('routing',['Policy','Escalated %','Overall F1 %','Infill F1 %','Corrected','Introduced'],[[k,pc(v['escalated']),pc(v['metrics']['all']['f1']),pc(v['metrics']['infill']['f1']),v['corrected'],v['introduced']] for k,v in E.items() if v['kind']=='cascade'])
    ni=list(mdrows(P10/'NONINFERIORITY_ANALYSIS.md'));table('noninferiority',ni[0],ni[1:])
    table('official',['Model','N','Accuracy %','Macro precision %','Macro recall %','Macro F1 %','Weighted F1 %','Balanced accuracy %'],
          [[label[m.split('_')[0]],v['n'],*[pc(v[k]) for k in ('accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','balanced_accuracy')]] for m in keys for v in [C[m]['released']['all']]])
    table('subgroups',['Subgroup','N',*map(label.get,['Swin','R18','Mobile'])],[[g.replace('_',' '),C[primary]['released'][g]['n'],*[pc(f1(k,g)) for k in keys]] for g in subgroups])
    table('classes',['Model','Class','True N','Predicted N','Precision %','Recall %','F1 %','Pred Good','Pred Under','Pred Over'],
          [[label[m.split('_')[0]],q,v['true_class_counts'][i],v['predicted_class_counts'][i],*[pc(v[a][i]) for a in ('precision','recall','f1')],*v['confusion'][i]] for m in keys for v in [C[m]['released']['all']] for i,q in enumerate(('Good','Under','Over'))])
    table('paired',['Comparator','Macro F1 difference pp','97.5% lower pp','97.5% upper pp'],
          [[label[k.split('_')[0]],*[pc(v) for v in [d['point'],*d['ci97_5']]]] for k in keys[1:] for d in [S['released']['all']['paired'][k]['macro_f1']]])
    table('calibration',['Arm','NLL','Brier','ECE','Error AUROC','Error AP','Coverage at 80% target','High confidence errors'],
          [[label[k.split('_')[0]],*[f'{v[a]:.5f}' for a in ('nll','brier','ece','error_detection_auroc','error_detection_ap')],
             pc(v['referral']['0.8']['n_acted']/v['n']),v['high_confidence_error_count']] for k in keys for v in [Q[k]['released']['all']]])
    table('computational',['Arm','Panel','N','Mean ms','Median ms','P95 ms','P99 ms'],
          [[label[k.split('_')[0]],p,v['n'],*[f'{v[a]:.3f}' for a in ('mean','median','p95','p99')]] for k in keys for p in ('balanced','natural_proxy') for v in [H['models'][k][p]]])
    table('leakage',['Benchmark','N','Swin F1 %','ResNet18 F1 %','MobileNetV3-Large F1 %'],
          [[b,C[primary][b]['all']['n'],*[pc(f1(k,b=b)) for k in keys]] for b in masks])
    literature=list(mdrows(R/'LITERATURE_COMPARISON.md'))
    if literature:table('prior_art',literature[0],literature[1:])
if __name__=='__main__':tables()
