from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

F=R/'figures'
L=locked(); I=load(R/'results/integrity.json'); C=load(R/'results/classification.json')
S=load(R/'results/statistics.json'); Q=load(R/'results/reliability.json'); H=load(R/'results/computational.json')
main=L['primary']; peers=L['comparators']; raw=C[main]['released']['all']; exact=C[main]['exact_filtered']['all']
raw_stats=S['released']['all']; allq=Q[main]['released']['all']
names={'Swin':'Swin-Tiny','R18':'ResNet18','Mobile':'MobileNetV3-Large'}
def display(key):
    model,seed=key.split('_');return f'{names[model]} ({seed})'
def pct(value):return f'{100*value:.3f}%'
def pp(value):return f'{100*value:+.3f}'
def band(v,delta=False):
    fmt=pp if delta else pct
    return f'[{fmt(v[0])}, {fmt(v[1])}]'
def num(x):return f'{int(x):,}'
def md(headers,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']*len(headers),*rows])
def report(name,body):
    (R/f'{name}.md').write_text(body.strip()+'\n',encoding='utf-8')
def rate(n,d):return f'{num(n)} / {num(d)} ({pct(n/d)})' if d else '0 / 0'
def shortscore(k):
    return [num(k['n']),pct(k['accuracy']),pct(k['macro_f1'])]
def pick(v,keys):return [pct(v[k]) for k in keys]
all_models=[main,*peers,*L['seed_replications']]
primary_models=[main,*peers]
scorekeys=['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','balanced_accuracy']
strata=I['strata']
classification=[]; class_rows=[]; errors=[]; matrices=[]; table=[]
for key in primary_models:
    for benchmark in ('released','exact_filtered'):
        q=C[key][benchmark]['all']
        classification.append([display(key),benchmark,num(q['n']),*pick(q,scorekeys)])
        for i,label in enumerate(LABELS):
            class_rows.append([display(key),benchmark,label,num(q['true_class_counts'][i]),num(q['predicted_class_counts'][i]),
                  pct(q['precision'][i]),pct(q['recall'][i]),pct(q['f1'][i])])
        errors.append([display(key),benchmark,*[rate(q[k],q[d]) for k,d in
                       [('defect_to_good','defective'),('good_to_defect','good'),('under_to_over','under'),('over_to_under','over')]]])
        for label,counts in zip(LABELS,q['confusion'],strict=True):
            matrices.append([display(key),benchmark,label,*map(num,counts)])
        table.append([display(key),benchmark,*shortscore(q)])
report('FINAL_CLASSIFICATION_RESULTS',f'''
# Final classification results

The primary endpoint is three-class macro F1 on all {num(raw['n'])} readable released test images. Accuracy counts correct classifications over all images in each row. Macro precision, recall and F1 give each class equal weight. Balanced accuracy equals macro recall. Weighted F1 weights by true class counts. Precision denominators are predicted counts. Recall denominators are true counts. Each class F1 uses twice its true positives divided by true plus predicted class counts. Every aggregate uses all images in the indicated benchmark.

{md(['Model','Benchmark','N','Accuracy','Macro precision','Macro recall','Macro F1','Weighted F1','Balanced accuracy'],classification)}

## Class metrics

{md(['Model','Benchmark','Label','True N','Predicted N','Precision','Recall','F1'],class_rows)}

## Directional errors

{md(['Model','Benchmark','Defective → Good','Good → defective','Under → Over','Over → Under'],errors)}

## Count confusion matrices

{md(['Model','Benchmark','True class','Predicted Good','Predicted Under','Predicted Over'],matrices)}

[Full machine-readable benchmark and subgroup records](results/classification.json)
''')
groups=[]
for k in primary_models:
    for name,values in C[k].items():
        for g,q in values.items():
            if g=='balanced_12_strata':
                groups.append([display(k),name,g,num(q['underlying_n']),pct(q['accuracy']),pct(q['macro_f1']),
                    *[pct(v) for v in q['recall']]])
            else:groups.append([display(k),name,g,*shortscore(q),*[pct(v) for v in q['recall']]])
report('SUBGROUP_ANALYSIS',f'''
# Subgroup analysis

All rows preserve the cohort's observed class distribution except **balanced_12_strata**. That summary assigns equal weight to the 12 domain, pattern and true-class cells, using the observed row-normalized confusion counts. Its N counts underlying records. Balanced metrics apply to the resulting weighted confusion matrix. The three true-class recalls and the class supports in the JSON expose small or weak subgroups.

{md(['Model','Benchmark','Subgroup','N','Accuracy','Macro F1','Good recall','Under recall','Over recall'],groups)}

[Per-class precision, recall, F1 and confusion for every group](results/classification.json)
''')
comp=[]
for name,g in S.items():
    for subgroup,v in g.items():
        for k,tests in v['paired'].items():
            for endpoint,a in tests.items():
                comp.append([name,subgroup,num(v['n']),display(k),endpoint,pp(a['point']),
                    band(a['ci95'],True),band(a['ci97_5'],True)])
seeds=[[display(k),*shortscore(C[k]['released']['all']),*shortscore(C[k]['exact_filtered']['all'])] for k in all_models]
report('STATISTICAL_COMPARISON',f'''
# Statistical comparison

On the released benchmark, Swin-Tiny seed 51 achieved accuracy {pct(raw['accuracy'])} with 95% interval {band(raw_stats['primary_intervals']['accuracy'])} and macro F1 {pct(raw['macro_f1'])} with 95% interval {band(raw_stats['primary_intervals']['macro_f1'])}.

The 2,000 paired resamples preserve domain, pattern and true class. Multinomial draws from the joint prediction cells exactly represent resampling images within each stratum for confusion-derived metrics. Use a two-sided 97.5% interval per comparison for the two confirmatory macro F1 contrasts, with a positive lower bound required for superiority. Accuracy differences and subgroup and leakage analyses are descriptive. Intervals describe sampled-image variation conditional on the release and fixed checkpoint. Seed 52 supplies a separate optimizer replicate.

{md(['Model and seed','Released N','Accuracy','Macro F1','Exact-filtered N','Accuracy','Macro F1'],seeds)}

{md(['Benchmark','Subgroup','N','Comparator','Swin minus comparator','Difference pp','95% interval pp','97.5% interval pp'],comp)}

[Paired results and primary precision intervals](results/statistics.json)
''')
reli=[]; workloads=[]
for k in primary_models:
    for b,groups0 in Q[k].items():
        for g,q in groups0.items():
            reli.append([display(k),b,g,num(q['n']),*[f"{q[x]:.5f}" if q[x] is not None else 'NA'
                for x in ('nll','brier','ece','error_detection_auroc','error_detection_ap','error_prevalence','aurc')],
                num(q['high_confidence_error_count'])])
            if g!='all':continue
            for name,op in q['referral'].items():
                a=op['acted']
                workloads.append([display(k),b,name,f"{op['cutoff']:.8f}",num(op['n_all']),num(op['n_acted']),
                    num(op['n_referred']),rate(op['n_acted'],op['n_all']),rate(a['defect_to_good'],op['true_defective']),
                    rate(a['good_to_defect'],op['true_good']),num(op['defective_referred']),num(op['good_referred']),
                    pct(a['accuracy']),pct(a['macro_f1'])])
report('FINAL_RELIABILITY_REPORT',f'''
# Predictive reliability

Temperatures and confidence cutoffs come from the 600-image Phase 10 calibration cohort and were frozen in the test lock. Compute NLL as mean negative log probability of the nominal true class. Brier averages summed squared multiclass probability errors. ECE uses 10 equal-width confidence bins and sample-frequency weights. Failure-detection scores use one minus confidence, with errors as the positive class. AP should be read against error prevalence. Risk–coverage curves group ties and plot error among automatically classified images at each coverage. AURC uses the corresponding coverage increments. High-confidence errors have scaled confidence at least 0.90.

{md(['Model','Benchmark','Group','N','NLL','Brier','ECE','Error AUROC','Error AP','Prevalence','AURC','High confidence errors'],reli)}

## Frozen referral decisions

Coverage counts automatic decisions over all eligible images. The displayed defective-to-Good and Good-to-defective rates divide by all true defects and all true Good images, respectively. The data ledger also gives acted true-class denominators. Referred images contribute to workload and have no automatic decision. Acted accuracy and F1 condition on the acted cohort.

{md(['Model','Benchmark','Calibration target','Cutoff','All','Acted','Referred','Coverage','Defect accepted','Good rejected','Referred defects','Referred Good','Acted accuracy','Acted F1'],workloads)}

[Reliability diagrams](figures/calibration.png) · [Risk–coverage](figures/risk_coverage.png) · [Full reliability ledger](results/reliability.json)
''')
integrity=[]
for k in strata['release']:
    integrity.append([k,*[num(strata[name].get(k,0)) for name in ('release','readable','filtered')]])
marginals=[]
for index,values in enumerate([('real','synthetic'),('line','infill'),LABELS]):
    for value in values:
        marginals.append([value,*[num(sum(n for k,n in strata[name].items() if k.split('/')[index]==value))
                                 for name in ('release','readable','filtered')]])
exact_rows=[[name,*[num(x[k]) for k in ('affected_test_images','within_current_test_groups','within_current_test_members',
                                      'cross_partition_test_images','cross_partition_groups')]] for name,x in I['exact'].items()]
report('OFFICIAL_TEST_INTEGRITY_AUDIT',f'''
# Official test integrity audit

The released archive lists **{num(I['archived_rows'])} official test images**, against the expected {num(I['expected_release'])}. The local image count was {num(I['local_image_files'])}. The audit checked local file bytes and native RGB decoding against the archived fingerprints before inference. There were {num(len(I['expected_paths_missing']))} missing paths, {num(len(I['untracked_paths']))} additional paths and {num(I['local_changed'])} changed readable files. Decode status counts were {', '.join(f'{key} {num(value)}' for key,value in I['status'].items())}. The leaked-group sensitivity removes every exact-group test member as specified in the lock. The released benchmark incorporates all readable released images.

{md(['Stratum','Released inventory','Readable','Exact-filtered'],integrity)}
 
{md(['Margin','Released inventory','Readable','Exact-filtered'],marginals)}

{md(['Duplicate key','Test images in any group','Groups repeated in test','Members repeated in test','Cross-split test images','Cross-split groups'],exact_rows)}

The original source authors reported performance on the release's outer holdout. A separate audited public CNN baseline reported 352 correct out of 480 official-test subset images, with ordered CSV labels matching its script. Its predictions lack image IDs and checkpoints. Exposure by those studies means independent confirmation here is limited to the new frozen methodology's selection and scoring process. Public release directories indicate augmentation but lack image-to-source, acquisition-run, video and augmentation ancestry. Exact SHA checks and dHash cannot create that provenance.

[Audited official manifest](manifests/official_test.csv.gz) · [Integrity totals](results/integrity.json) · [Original release](https://zenodo.org/records/13939763) · [Source paper](https://doi.org/10.1002/adfm.202424553)
''')
spec=[]
for k in all_models:
    v=L['models'][k]
    spec.append([display(k),v['checkpoint'],pct(v['validation']['all']['f1']),pct(v['validation']['infill']['f1']),
                  f"{v['temperature']:.8f}",v['sha256']])
report('FINAL_MODEL_SPECIFICATION',f'''
# Final model specification

Swin-Tiny is the torchvision shifted-window implementation with a three-class output head. Phase 10's seed-51 standalone comparator is retained. Validation chose each model's training horizon by overall macro F1, infill macro F1 and earliest step. Seed 52 is a separate predeclared replicate. The checkpoints all use the 480,725-image eligible Phase 9 natural-mixture fit manifest with paired optimization orders. No training took place in Phase 11.

{md(['Model and seed','Checkpoint','Validation macro F1','Validation infill F1','Temperature','Weight SHA-256'],spec)}

Inputs are native 224 × 224 JPEG decoded to RGB, scaled by 255 and standardized with ImageNet RGB means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Inference uses CUDA BF16 autocast and stores float32 logits in Good, Under, Over order. Softmax on the frozen temperature-scaled logits supplies predictive probabilities. The default classification takes the highest logit. Optional referral uses the frozen calibration confidence cutoffs.

Phase 10's full Swin-Tiny two-seed endpoint mean was {pct(L['baseline_development']['Swin_two_seed_endpoint_mean'])}. The seed-51 standalone comparator scored {pct(L['baseline_development']['Swin_seed51_macro_f1'])} on the exposed development cohort. The seed-51 value is the relevant descriptive test–development comparison.

[Versioned lock and cutoff values](FINAL_TEST_LOCK.json) · [Lock digest](FINAL_TEST_LOCK.sha256)
''')
comp_rows=[]
for k in primary_models:
    data=H['models'][k]
    for panel in ('balanced','natural_proxy'):
        q=data[panel]
        comp_rows.append([display(k),panel,num(q['n']),num(data['parameters']),num(data['macs']),f"{data['peak_allocated_mib']:.2f}",
             *[f"{q[m]:.3f}" for m in ('mean','median','p95','p99')]])
host=H['timing_hardware']
report('COMPUTATIONAL_PERFORMANCE',f'''
# Computational performance

The timing trials are the frozen Phase 10 full-training standalone records for these exact seed-51 checkpoints. The two 120-image panels are class/pattern balanced and a natural real-share proxy. The protocol warms each model, randomizes image and model order, and repeats three times. Batch-1 BF16 latency includes JPEG decode, normalization, transfer, model inference, synchronized CPU probability transfer and final label processing. The panels use exposed development images and do not consume the reserved test.

{md(['Model','Panel','Trials','Parameters','Profiled MACs','Peak allocated MiB','Mean ms','Median ms','P95 ms','P99 ms'],comp_rows)}

The timing host used {host['gpu']}, {host['cpu']}, {host['os']}, CUDA {host['cuda']} and PyTorch {host['torch']}. The supplementary footprint pass used one resident model and a warm batch of one. Peak allocation includes model storage and execution, minus the common pre-model CUDA allocations. MACs count each convolution module once using its output size, kernel and channel groups, plus half of the profiled leaf GEMM FLOPs for linear layers and attention. This avoids counting nested convolution events twice. Elementwise, normalization, reduction and uninstrumented fused operators are outside that convention. These measurements characterize the workstation. Phase 10 remains the record for the rejected cascade's mean and tail latency comparison.

[Timing samples](results/frozen_phase10_standalone_timing.csv.gz) · [Profiler and hardware ledger](results/computational.json)
''')
phase_catalogue=[
 ('1','Audit and historical benchmark','Published CNN and public baseline evaluated variants of the official holdout. The baseline archive saved 352/480 correct and macro F1 0.7348 on a selected 480-image subset.',
  'research_audit/reports/BASELINE_CODE_AUDIT.md','research_audit/manifests/archive_directory_summary.json','Saved predictions'),
 ('2','Exploratory simulation','Matched lighting and shader interventions preserve fixed-frame geometry buffers in the tested renders. Camera changes affect projection.',
  'research_pilots/PILOT_PROGRESS.md','research_pilots/reports/UPDATED_RESEARCH_TRIAL_MATRIX.md','Blender controls'),
 ('3','Exploratory learning','Preliminary real train-folder and held simulation screens exposed shortcut sensitivity and a controlled-color collapse.',
  'research_trials/TRIAL_PROGRESS.md','research_trials/configs/trials.json','G1–G4 and controlled color'),
 ('4','Exploratory architecture controls','Matched earlier attention comparisons did not show a consistent advantage across seeds. The limited infill gain motivated the controlled Phase 8B study.',
  'research_phase4/reports/MATCHED_TRANSFORMER_COMPARISON.md','research_phase4/configs/main.json','Matched Transformer comparison'),
 ('5','Exploratory geometry supervision','Privileged width supervision did not replicate a consistent real-image benefit across five new seeds. The controlled optical ratio result remains a simulation observation.',
  'research_phase5/reports/EXECUTIVE_SUMMARY_FOR_CHATGPT.md','research_phase5/configs/protocol.json','Replication and geometry'),
 ('6','Exploratory reliability','On the provisional cohort, temperature scaling reduced ensemble ECE from 0.058 to 0.025. Physical ambiguity remained unmeasured.',
  'research_phase6/reports/EXECUTIVE_SUMMARY_FOR_CHATGPT.md','research_phase6/configs/analysis.json','Calibration and reviewer status'),
 ('7','Exploratory intervention and referral','The confidence-plus-stability policy changed acted errors by one case at matched 80% development coverage, with a paired interval spanning zero.',
  'research_phase7/EXECUTIVE_SUMMARY_FOR_CHATGPT.md','research_phase7/configs/protocol.json','Matched coverage'),
 ('8A','Architecture audit and feasibility','The earlier attention block used a 4 × 4 feature grid. Its pooled MLP comparator omitted the equivalent spatial mixer.',
  'research_phase8a/SPATIAL_TOKENIZATION_AUDIT.md','research_phase8a_addendum/M_SPLIT_FEASIBILITY.md','4 × 4 tokenization and allocation'),
 ('8B','Controlled development','Fine attention improved overall F1 over matched fine static mixing by 2.44 pp and reduced infill F1 by 0.96 pp. The full ResNet18 led both development tasks among primary arms.',
  'research_phase8b/EXECUTIVE_SUMMARY_FOR_CHATGPT.md','research_phase8b/FROZEN_EXPERIMENT_PROTOCOL.md','Fine attention vs static'),
 ('8C','Pretrained development','Swin reached 91.7% macro F1 overall and 87.0% infill on the exposed development cohort.',
  'research_phase8c/EXECUTIVE_SUMMARY_FOR_CHATGPT.md','research_phase8c/FROZEN_PROTOCOL.md','Validation-selected Swin'),
 ('9','Scaling and adaptive development','Five balanced budgets ran from 4K to 100K. The archived 2K cascades remain separate from scaled architecture results.',
  'research_phase9/results/study.json','research_phase9/configs/evaluation_lock.json','scaling, source; archived adaptive evidence in Phase 10 verification'),
 ('10','Full-data and source-controlled development','Full natural training used 480,725 IDs. Real-only improved the size- and class/pattern-matched source comparisons. The cascade passed classification and mean latency and failed both P95 gates.',
  'research_phase10/results/study.json','research_phase10/configs/lock.json','exposure, real_vs_mix, gates'),
 ('11','Frozen release-test evaluation','Standalone Swin-Tiny seed 51 was the primary model for the official benchmark and the exact-filtered sensitivity.',
  'research_phase11/results/classification.json','research_phase11/FINAL_TEST_LOCK.json','/Swin_51/released/all')]
assert all((W/k).exists() for _,_,_,a,b,_ in phase_catalogue for k in (a,b))
historical=[]; evidence=[]
def add(phase,stage,claim,artifact,config,locator=''):
    evidence.append(dict(phase=phase,stage=stage,claim=claim,primary_artifact=artifact,configuration=config,locator=locator))
for phase,stage,claim,a,b,pointer in phase_catalogue:
    historical.append([phase,stage,claim,f'[Evidence](../{a})',f'[Configuration](../{b})'])
    add(phase,stage,claim,a,b,pointer)
lock_path='research_phase11/FINAL_TEST_LOCK.json'
for key,value in C.items():
    for bench, groups0 in value.items():
        for group,q in groups0.items():
            add('11','Frozen test measurement',f'{key} {bench} {group} classification, class/directional errors and confusion',
                'research_phase11/results/classification.json',lock_path,f'/{key}/{bench}/{group}')
for area,results,desc in [('statistics',S,'Image-level paired estimates and confidence intervals'),
                          ('reliability',Q,'Calibrated probability quality, error detection and frozen referral workload')]:
    for k,z in results.items():
        for b in z:
            add('11','Frozen test measurement',f'{desc} for {k} / {b}',f'research_phase11/results/{area}.json',lock_path,f'/{k}/{b}')
add('1','Release provenance','Historical source-author outer holdout exposure and incomplete provenance','research_audit/reports/ORIGINAL_RESEARCH_SUMMARY.md',
    'research_audit/manifests/resource_inventory.csv','Collection and labels')
add('11','Release audit','Counts, exact and cross-split duplicates, missing and unreadable local files','research_phase11/results/integrity.json',lock_path)
add('11','Workstation measurement','Batch-one mean, median, P95, P99 latency; model parameters, MACs and peak allocated GPU memory','research_phase11/results/computational.json',lock_path)
add('10','Exposed development','Swin 98.8% two-seed endpoint mean macro F1','research_phase10/results/study.json',
    'research_phase10/configs/lock.json','/exposure/Swin/7512/all')
add('10','Exposed development','Swin 98.95% seed-51 macro F1','research_phase10/results/policies.json',
    'research_phase10/configs/lock.json','full/51 → policies → Swin → metrics → all → f1')
add('10','Exposed development','CACT P95 exceeds advancement margin on both timing panels','research_phase10/results/latency_statistics.json',
    'research_phase10/configs/protocol.json','/primary')
add('5–7','Provenance limitation','No validated observed deposition annotations or independent printing-run evidence','research_phase7/HUMAN_VALIDATION_STATUS.md',
    'research_phase5/reports/REAL_ACQUISITION_PROTOCOL.md')
assert all((W/r[k]).is_file() for r in evidence for k in ('primary_artifact','configuration'))
write(R/'CLAIMS_EVIDENCE_MAPPING.csv',evidence)

all_test=raw_stats['paired']
bottom=[]
for k in peers:
    item=all_test[k]['macro_f1']
    verdict='supports Swin superiority under the predefined criterion' if item['ci97_5'][0]>0 else (
      'favors the comparator under the simultaneous interval' if item['ci97_5'][1]<0 else 'does not resolve superiority')
    bottom.append(f'{display(k)} comparison {pp(item["point"])} pp, 97.5% CI {band(item["ci97_5"],True)}, {verdict}.')
decisions=' '.join(bottom)
real_line=C[main]['released']['real_line']; real_infill=C[main]['released']['real_infill']
synthetic=C[main]['released']['synthetic']; real=C[main]['released']['real']
pooled_line=C[main]['released']['line']; pooled_infill=C[main]['released']['infill']
slice_comparisons=[]
for g in ('real_line','real_infill','synthetic_line','synthetic_infill'):
    vals={k:C[k]['released'][g] for k in primary_models}
    slice_comparisons.append([g,num(vals[main]['n']),*[pct(vals[k]['macro_f1']) for k in primary_models]])
diff=raw['macro_f1']-L['baseline_development']['Swin_seed51_macro_f1']
op=allq['referral']['0.8']
report('RESEARCH_CONTRIBUTIONS',f'''
# Research contributions and evidence catalogue

The project contributes a controlled comparison of spatial mixing and pretrained models, a source-matched scaling study, and a frozen evaluation on the released extrusion benchmark. The confidence cascade quantifies an operational trade-off in which average latency falls while P95 breaches the engineering bound. Prior work establishes adaptive cascades and uncertainty-aware monitoring. Phase 11 anchors the final methodology in the selected standalone model.

{md(['Phase','Evidence status','Supported result','Result','Configuration'],historical)}

The test estimates qualify release-label performance after the new methodology was frozen. They support paired comparisons within the release. Prior exploratory and development experiments motivated the final design. The final benchmark and its exact and hash sensitivities quantify the remaining reporting uncertainty.

[Claim-to-evidence map](CLAIMS_EVIDENCE_MAPPING.csv) · [Prior-art verification from Phase 10](../research_phase10/RESEARCH_NOVELTY_VERIFICATION.md)
''')
report('LIMITATIONS_AND_UNSUPPORTED_CLAIMS',f'''
# Limitations and unsupported claims

- The released labels describe nominal extrusion command or synthetic emitter class. Independent observed geometry, downstream construct quality and clinical or operational safety are outside this measurement.
- Provenance is directory-level. Acquisition runs, crop ancestry and full augmentation linkage remain unknown. Exact exclusion removes observable duplicate membership. dHash filtering shifts cohort composition and may leave correlated images.
- The source study evaluated its outer holdout, and the historical public baseline scored a 480-image subset. Phase 11 confirms performance after freezing this project's selection. Test images are neither a new acquisition nor a novel challenge release.
- Confidence intervals resample images conditional on fixed checkpoints, with unknown run clustering. The two optimization seeds provide a descriptive sensitivity. Report subgroup sample counts and retain the higher uncertainty for small filtered strata.
- Temperature scaling and referral were fixed on an earlier, real-only calibration cohort. Transferring them to the mixed official cohort changes prevalence and workload. Error-detection AP is prevalence-dependent. A confident nominal classification can disagree with measured deposition.
- Timing uses one workstation. The natural panel is a prevalence proxy and the profiler MAC count uses supported operators only. The rejected cascade remains comparative Phase 10 evidence.
- Architectural novelty, categorical claims about attention, first-ever adaptive inference, superiority over unmatched published models, independent printing-run generalization and physical control effectiveness remain unsupported.
''')
paper=[]
for name in ('real','synthetic','line','infill','real_line','real_infill','synthetic_line','synthetic_infill','balanced_12_strata'):
    a=C[main]['released'][name]; b=C[main]['exact_filtered'][name]
    paper.append([name,num(a.get('underlying_n',a['n'])),pct(a['accuracy']),pct(a['macro_f1']),
          num(b.get('underlying_n',b['n'])),pct(b['accuracy']),pct(b['macro_f1'])])
report('PAPER_RESULTS_TABLES',f'''
# Results tables

Use released test as the prespecified primary denominator. Exact-filtered results follow the prior full-group exclusion policy. Seed 51 is primary. All percentages reflect nominal labels.

{md(['Model','Benchmark','N','Accuracy','Macro F1'],table)}

{md(['Swin subgroup','Released N','Accuracy','Macro F1','Exact-filtered N','Accuracy','Macro F1'],paper)}

{md(['Comparator','Swin minus comparator macro F1 pp','97.5% paired CI pp'],
       [[display(k),pp(all_test[k]['macro_f1']['point']),band(all_test[k]['macro_f1']['ci97_5'],True)] for k in peers])}
''')
summ=f'''Standalone Swin-Tiny seed 51 recorded **{pct(raw['accuracy'])} accuracy** and **{pct(raw['macro_f1'])} macro F1** on {num(raw['n'])} readable official test images. After excluding exact duplicate groups, it scored **{pct(exact['accuracy'])} accuracy** and **{pct(exact['macro_f1'])} macro F1** on {num(exact['n'])} images. The primary test macro F1 differed from the exposed seed-51 development result by {pp(diff)} percentage points.'''
report('MASTER_PHASE11_REPORT',f'''
# Master Phase 11 report

{summ}

1. The frozen primary official-test estimate is {pct(raw['accuracy'])} accuracy and {pct(raw['macro_f1'])} macro F1. The overall F1 95% image-level interval is {band(raw_stats['primary_intervals']['macro_f1'])}.
2. Pooled line macro F1 was {pct(pooled_line['macro_f1'])}, and pooled infill was {pct(pooled_infill['macro_f1'])}. Real line reached {pct(real_line['macro_f1'])} and real infill {pct(real_infill['macro_f1'])}. All real scored {pct(real['macro_f1'])}, and all synthetic {pct(synthetic['macro_f1'])}. The change from development also reflects the different domain, class and pattern composition of the released test.
3. {decisions}
4. Exact exclusion changed macro F1 by {pp(exact['macro_f1']-raw['macro_f1'])} pp. Perceptual filtering is more stringent and descriptive. The dHash 3/4/6 macro F1 sequence is {', '.join(pct(C[main][f'dhash_gt_{i}']['all']['macro_f1']) for i in (3,4,6))}.
5. Frozen scaling yielded ECE {allq['ece']:.5f}, error AUROC {allq['error_detection_auroc']:.5f} and AP {allq['error_detection_ap']:.5f}. The 80% calibration target referred {num(op['n_referred'])} images on the test, with {pct(op['n_acted']/op['n_all'])} achieved automatic coverage.
6. The strongest contributions combine matched analyses, data scaling and source control with this frozen release-test benchmark. Established attention, cascades and deferral ideas provide the prior context.
7. Independent print-run performance, observed defect accuracy, cross-equipment/material transfer and closed-loop safety remain unsupported.

{md(['Released subgroup','N',*[display(k)+' macro F1' for k in primary_models]],slice_comparisons)}

{chr(10).join('- ['+k.replace('_',' ').title()+']('+k+'.md)' for k in (
    'FINAL_MODEL_SPECIFICATION','OFFICIAL_TEST_INTEGRITY_AUDIT','FINAL_CLASSIFICATION_RESULTS','SUBGROUP_ANALYSIS',
    'STATISTICAL_COMPARISON','FINAL_RELIABILITY_REPORT','COMPUTATIONAL_PERFORMANCE','RESEARCH_CONTRIBUTIONS',
    'LIMITATIONS_AND_UNSUPPORTED_CLAIMS','PAPER_RESULTS_TABLES','EXECUTIVE_SUMMARY_FOR_CHATGPT'))}
''')
report('EXECUTIVE_SUMMARY_FOR_CHATGPT',f'''
# Phase 11 executive summary

{summ}

{decisions} Real line scored {pct(real_line['macro_f1'])} macro F1 and real infill {pct(real_infill['macro_f1'])}. The exact-filtered sensitivity and additional dHash exclusions are separate from the prespecified released benchmark.

The model and all referral cutoffs were frozen before official access. Phase 10's rejected cascade remains a comparative latency result. Data, weights and pixels are excluded from the share bundle. Per-image logits and the frozen roster reproduce the final scores. Acquisition-run independence, observed defects and physical safety remain unresolved.
''')
fig,axes=plt.subplots(1,2,figsize=(10.4,4.4),layout='constrained')
for ax,g in zip(axes,('all','real_infill')):
    ax.plot([.30,1],[.30,1],':',color='#82909a',label='Ideal')
    for k,col in zip(primary_models,('#594689','#126995','#a45c00')):
        bins=[x for x in Q[k]['released'][g]['bins'] if x['n']]
        ax.plot([x['confidence'] for x in bins],[x['accuracy'] for x in bins],marker='o',color=col,label=names[k.split('_')[0]])
    ax.set(title='All official test images' if g=='all' else 'Real infill',xlabel='Average confidence',ylabel='Observed accuracy',
           xlim=(.30,1.02),ylim=(0,1.03));ax.grid(alpha=.2)
axes[0].legend(frameon=False)
fig.savefig(F/'calibration.png',dpi=260);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10.4,4.3),layout='constrained')
for ax,g in zip(axes,('all','real_infill')):
    for k,col in zip(primary_models,('#594689','#126995','#a45c00')):
        q=Q[k]['released'][g]
        ax.plot(np.asarray(q['coverage'])*100,np.asarray(q['risk'])*100,color=col,label=names[k.split('_')[0]])
    ax.set(title='All official test images' if g=='all' else 'Real infill',xlabel='Automatic coverage (%)',
       ylabel='Error among acted images (%)',xlim=(0,100));ax.grid(alpha=.2)
axes[0].legend(frameon=False)
fig.savefig(F/'risk_coverage.png',dpi=260);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(10.2,4),layout='constrained')
for ax,k in zip(axes,primary_models):
    c=np.array(C[k]['released']['all']['confusion']); a=c/c.sum(1,keepdims=True)
    pic=ax.imshow(a,cmap='Blues',vmin=0,vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j,i,f'{100*a[i,j]:.1f}%',ha='center',va='center',color='white' if a[i,j]>.55 else '#253040')
    ax.set(xticks=range(3),yticks=range(3),xticklabels=('Good','Under','Over'),yticklabels=('Good','Under','Over'),
           title=names[k.split('_')[0]],xlabel='Predicted label')
axes[0].set_ylabel('Nominal label')
fig.savefig(F/'official_confusion.png',dpi=260);plt.close(fig)
print('Published Phase 11 reports, figures and evidence map',flush=True)
