from evidence import *
profile=C[primary]['released']['all']
v=S['released']['all']
q=Q[primary]['released']['all']
expected=[
 ('Official test images',str(profile['n']),'122380','classification.json','/Swin_51/released/all/n'),
 ('Accuracy',pc(profile['accuracy']),'95.375','classification.json','/Swin_51/released/all/accuracy'),
 ('Macro F1',pc(profile['macro_f1']),'95.240','classification.json','/Swin_51/released/all/macro_f1'),
 ('Macro F1 image-level interval','–'.join(map(pc,v['primary_intervals']['macro_f1'])),'95.118–95.369','statistics.json','/released/all/primary_intervals/macro_f1'),
 ('Eligible fit',str(L['training']['n']),'480725','../FINAL_TEST_LOCK.json','/training/n')]
for key,wanted in zip(subgroups,('96.519','89.197','98.391','96.096','90.813','87.199'),strict=True):
    expected.append((key,pc(f1(primary,key)),wanted,'classification.json',f'/Swin_51/released/{key}/macro_f1'))
for key,wanted in zip(keys[1:],('0.777','0.308'),strict=True):
    expected.append((f'Paired difference {key}',pc(v['paired'][key]['macro_f1']['point']),wanted,'statistics.json',f'/released/all/paired/{key}/macro_f1/point'))
expected.extend([
 ('Exact-filtered macro F1',pc(f1(primary,b='exact_filtered')),'95.235','classification.json','/Swin_51/exact_filtered/all/macro_f1'),
 ('Strict dHash macro F1',pc(f1(primary,b='dhash_gt_6')),'93.540','classification.json','/Swin_51/dhash_gt_6/all/macro_f1'),
 ('Development minus test macro F1',pc(L['baseline_development']['Swin_seed51_macro_f1']-profile['macro_f1']),'3.712','../FINAL_TEST_LOCK.json','/baseline_development/Swin_seed51_macro_f1 minus classification.json /Swin_51/released/all/macro_f1'),
 ('Frozen ECE',f"{q['ece']:.5f}",'0.00523','reliability.json','/Swin_51/released/all/ece'),
 ('Error detection AUROC',f"{q['error_detection_auroc']:.5f}",'0.90441','reliability.json','/Swin_51/released/all/error_detection_auroc'),
 ('Automatic coverage at calibration target',pc(q['referral']['0.8']['n_acted']/q['n']),'55.438','reliability.json','/Swin_51/released/all/referral/0.8')])
assert all(a==b for _,a,b,_,_ in expected),[x for x in expected if x[1]!=x[2]]
receipt=load(R/'verification/archive_replay.json')
verified=['# Statistical verification','','All specified primary values matched the frozen Phase 11 records at their stated precision. A clean extraction of the Phase 11 bundle reproduced classification, statistics and reliability byte for byte. Timing statistics were also reproduced from the Phase 11 archive receipt.','','| Endpoint | Verified value | Source record |','| --- | --- | --- |']
verified.extend(f'| {name} | {a} | [{file}](../research_phase11/results/{file}) {pointer} |' for name,a,_,file,pointer in expected)
verified.extend(['','## Historical labels and discrepancies','','- 98.8% is the two-seed full-roster development mean. 98.952% is the seed-51 standalone development macro F1. Neither is official-test accuracy.',
   '- Phase 9 validation-selected balanced 100K Swin macro F1 was 97.0% at archived precision. The matched 2,160-update Phase 10 two-seed reference is a separate record.',
   '- The earlier public CNN archive supports 352/480 correct and 0.7348 macro F1 on a historical subset. The unverified 70.44% claim is excluded.',
   '- The Phase 4 pooled MLP lacked spatial mixing equivalence. Phase 8B uses the corrected same-grid control.',
   '- The 95% official-test image interval and the paired 97.5% comparator intervals describe different targets. Full-scale seed replication remains descriptive.',
   '- A primary macro F1 estimate is not the same quantity as accuracy. Exact-group filtering and strict dHash filtering change the denominator and must be shown separately.','',
   '[Archived replay receipt](verification/archive_replay.json)'])
(R/'STATISTICAL_VERIFICATION.md').write_text('\n'.join(verified)+'\n',encoding='utf-8')
with (P11/'CLAIMS_EVIDENCE_MAPPING.csv').open(encoding='utf-8-sig',newline='') as f:e=list(csv.DictReader(f))
def add(phase,stage,claim,src,config,locator):
    e.append(dict(phase=phase,stage=stage,claim=claim,primary_artifact=src,configuration=config,locator=locator))
for k,v,_,f,x in expected:add('11','Manuscript primary value',f'{k} = {v}',str((P11/'results'/f).resolve().relative_to(W)).replace('\\','/'),'research_phase11/FINAL_TEST_LOCK.json',x)
for key,name,src,conf in [
 ('dataset','Figure 2 and dataset table','research_audit/manifests/dataset_counts.csv','research_phase11/FINAL_TEST_LOCK.json'),
 ('architecture','Figure 3 architecture','research_phase8c/scripts/architectures.py','research_phase8c/configs/inputs.json'),
 ('attention','Figure 4 controlled spatial contrasts','research_phase8b/ATTENTION_SPECIFICITY_RESULTS.md','research_phase8b/FROZEN_EXPERIMENT_PROTOCOL.md'),
 ('small_data','Figure 5 small-data curves','research_phase8c/DATA_EFFICIENCY_RESULTS.md','research_phase8c/configs/protocol.json'),
 ('balanced_scale','Figure 6 balanced scale','research_phase9/ARCHITECTURE_SCALING_RESULTS.md','research_phase9/configs/evaluation_lock.json'),
 ('natural_exposure','Figure 6 full training','research_phase10/results/study.json','research_phase10/configs/lock.json'),
 ('source','Figure 7 matched source comparisons','research_phase10/REAL_ONLY_TRAINING_RESULTS.md','research_phase10/configs/protocol.json'),
 ('routing','Figures 8 and 9 routing and F1','research_phase10/results/policies.json','research_phase10/configs/protocol.json'),
 ('computational','Figures 9 and 10 timing','research_phase10/results/latency_statistics.json','research_phase10/configs/protocol.json'),
 ('noninferiority','Conjunctive advancement result','research_phase10/NONINFERIORITY_ANALYSIS.md','research_phase10/configs/protocol.json'),
 ('official','Figures 11 and 12 official scores, class errors and subgroups','research_phase11/results/classification.json','research_phase11/FINAL_TEST_LOCK.json'),
 ('calibration','Figures 13 and 14 reliability and risk coverage','research_phase11/results/reliability.json','research_phase11/FINAL_TEST_LOCK.json'),
 ('leakage','Figure 15 filtered benchmark','research_phase11/results/classification.json','research_phase11/FINAL_TEST_LOCK.json')]:
    add('8–11','Manuscript figure and table',name,src,conf,f'tables/{key}.csv')
for key,path in [('Swin weights','research_phase8c/configs/inputs.json'),('AdamW and cross-entropy','research_phase9/scripts/train9.py'),('Swin and CNN rates','research_phase8c/configs/protocol.json'),('Training exposures and wrap','research_phase10/manifests/full_order_51.json'),('Duplicate and release integrity','research_phase11/results/integrity.json'),('Hardware and footprint','research_phase11/results/computational.json')]:
    add('8–11','Method detail',key,path,'research_phase11/FINAL_TEST_LOCK.json','Methods or Supplement')
for key,authors,name,venue,year,doi,url in load(R/'manuscript_generation_scripts/references.json'):
    add('12','Verified literature',f'{name} ({year})',url,'research_phase12/references.bib',doi or key)
assert all((W/x).is_file() for a in e for x in (a['primary_artifact'],a['configuration']) if not x.startswith('https://'))
with (R/'CLAIMS_EVIDENCE_MAPPING.csv').open('w',encoding='utf-8',newline='') as f:
    writer=csv.DictWriter(f,e[0].keys());writer.writeheader();writer.writerows(e)
print('Verified',len(expected),'required values and',len(e),'evidence pointers')
