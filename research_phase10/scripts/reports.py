"""Write Phase 10 evidence reports from sealed outputs."""
from pathlib import Path
import numpy as np
from policies import R,load,rows
C=load('configs/protocol.json');L=load('configs/lock.json');M=load('results/study.json')
T=load('results/latency_statistics.json');D=load('results/policies.json');B=load('results/primary_bounds.json')
V=load('results/phase9_reproduction.json');Z=load('results/checkpoint_statistics.json')
primary='R18/entropy/20/replace';compare=L['primary_comparator']
full=D['full/51']['policies'];r=full[primary];base=full[compare]
m=C['primary']
MODELS=('R18','Mobile','Swin')
def report(name,text):(R/f'{name}.md').write_text(text.strip()+'\n',encoding='utf-8')
def md(headers,records):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [headers,['---']*len(headers),*records])
def f(x):return f'{float(x):.3f}'
def pct(x):return f'{100*x:.1f}%'
def pp(x):return f'{100*x:+.2f}'
def ci(x):return '['+', '.join(pp(v) for v in x)+']'
def three(q):return [f(q[k]) for k in ('all','line','infill')]
def three_scores(q):return [f(q[k]['f1']) for k in ('all','line','infill')]

ex=[]
for a,v in M['exposure'].items():
    for k in ('1440','2880','7512','selected','balanced_100k_2160'):
        ex.append([a,k,*three(v[k])])
diff=[]
for a,v in M['exposure'].items():
    for k,g in v['end_minus_balanced_100k'].items():
        diff.append([a,k,*[pp(x) for x in g['deltas']],pp(g['mean']),ci(g['interval'])])
pilots=[]
for a in MODELS:
    h=load(f'results/pilot_{a}.json')
    params=[L['trainings'][f'{a}_full_{s}'] for s in C['paired_seeds']]
    pilots.append([a,f(h['seconds_per_step']),f(h['estimated_hours_if_all_as_slow']),
             '/'.join(str(x['selection']) for x in params),'/'.join(f(x['seconds']) for x in params),
             f(max(x['peak_mib'] for x in params))])
report('FULL_DATASET_TRAINING_RESULTS',f'''
# Full eligible natural-mixture results

The Phase 9 catalogue contains **480,725** eligible train images after decode and protected/exact-group exclusions. The borrowed Phase 9 streaming runner used native SHA-checked JPEGs decoded to a restartable disk-backed cache. Physical reads are sorted within a minibatch and restored to the original paired order. Every first-cycle schedule reaches all **480,725 unique IDs**. The last of 7,512 batches adds 43 wrap exposures, for 480,768 presentations. There were two paired seeds, 51 and 52, across all three models. Receipts are [seed 51](manifests/full_order_51.json) and [seed 52](manifests/full_order_52.json). The official test was never opened.

{md(['Arm','Measured early seconds/update','Six-fit bound in hours','Val-selected steps','Wall seconds per fit','Max allocated MiB'],pilots)}

The estimate comes from the retained first 180 training updates for each backbone, including checkpoint and streaming overhead. All were below 24 GPU-hours. Training used the Phase 9 BF16, native 224 px and AdamW recipes with batch size 64 and verified checkpoints. No additional exposure cycle was run. Checkpoints at 1,440, 2,880 and 7,512 were scored, and validation chose the separate selected column.

{md(['Arm','Horizon','Overall macro F1','Line','Infill'],ex)}

{md(['Arm','Full 7,512 minus balanced 100K 2,160','Seed 51 pp','Seed 52 pp','Mean pp','Descriptive seed interval'],diff)}

Natural and balanced training differ in source/class proportions, unique-image count and update exposure. The direct comparison is not a pure dataset-size effect. The full-cycle figure shows within-natural-roster progress as optimizer exposure grows. All results concern the same previously exposed 2,000 release-train evaluation files with unknown run provenance.

[Full exposure curve](figures/full_exposure.png) · [Per-checkpoint class and direction metrics](results/checkpoint_metrics.csv)
''')

design=load('results/real_design.json')
source_rows=[]
real_scale=[]
for a,nr in M['real_vs_mix'].items():
    for b,w in nr.items():
        for g,v in w.items():
            z=v['difference'];source_rows.append([a,b,g,f(np.mean(v['real'])),f(np.mean(v['mixed'])),
                        *[pp(a) for a in z['deltas']],pp(z['mean']),ci(z['interval'])])
    for g in ('all','line','infill'):
        lo=nr['50000/matched'][g]['real'];hi=nr['100000/matched'][g]['real']
        delta=np.asarray(hi)-np.asarray(lo)
        real_scale.append([a,g,pp(delta[0]),pp(delta[1]),pp(delta.mean())])
full_real_rows=[]
for a,horizons in M['full_real_vs_natural'].items():
    for h,w in horizons.items():
        for g,v in w.items():
            z=v['difference'];full_real_rows.append([a,h,g,f(np.mean(v['real'])),f(np.mean(v['mixed'])),
                       *[pp(x) for x in z['deltas']],pp(z['mean']),ci(z['interval'])])
report('REAL_ONLY_TRAINING_RESULTS',f'''
# Real-only versus mixed-source training

Compare Mobile and Swin with the same seed, 2160 matched updates and separate validation-selected checkpoints. The 50K real-only roster matches the preserved 50K Phase 9 balanced roster's pattern/class counts. The natural eligible pool cannot supply 16,666 unique real images in every 100K stratum. At 100K the study caps strata by unique supply and redistributes unused slots. The matched companion contains 50,000 real and 50,000 official synthetic images with **identical pattern/class counts** to that skew-constrained real-only roster. The original Phase 9 balanced 100K results provide a separate unmatched reference. Real-only 50K is nested within real-only 100K.

{md(['Nominal stratum','50K count','100K matched count','100K archived balanced count'],[
(k,design['real_50'][k],design['real_100'][k],design['balanced_100'][k]) for k in sorted(design['real_50'])])}

{md(['Model','Count/horizon','Slice','Real-only F1','Matched mixed F1','Seed 51 pp','Seed 52 pp','Mean pp','Descriptive seed interval'],source_rows)}

Identical target counts and training presentations control major confounders, while real-only supplies more real images by design. The same released image evaluation data are used. Source effects are conditional on these rosters and two optimization seeds. Neither equivalence nor independent run counts follow from these comparisons.

The real-only image-count comparison below holds optimizer updates and image source fixed. The 100K cohort adds unique images and shifts nominal class/pattern shares because of real stratum limits.

{md(['Model','Slice','100K − 50K seed 51 pp','Seed 52 pp','Mean pp'],real_scale)}

## Full real-only catalogue

Both seeds for Mobile and Swin reached **322,543** unique real images in 5,040 updates, with 17 wrap exposures. Compare the two full rosters at 1,440 and 2,880 equal updates. The 5,040/7,512 rows compare one complete cycle for each roster. All comparisons here change nominal pattern/class composition and unique count with source. The endpoint also changes update exposure.

{md(['Model','Real / natural horizon','Slice','Real F1','Natural F1','Seed 51 pp','Seed 52 pp','Mean pp','Descriptive seed interval'],full_real_rows)}
''')
def one(q,k='all'):return q['metrics'][k]['f1']
def errors(q):return q['metrics']['all']['defect_accept']
def point(q):return [f(one(q)),f(one(q,'line')),f(one(q,'infill')),pct(q['metrics']['all']['accuracy']),
                     pct(errors(q)),pct(q['metrics']['all']['good_flag']),pct(q['escalated']),q['corrected'],q['introduced']]
data=[]
controls=[]
for k,z in D.items():
    d=z['policies']
    for a in (*MODELS,'R18/ensemble','Mobile/ensemble',*[f'{n}/entropy/{r}/replace' for n in ('R18','Mobile') for r in (10,20,30,50)]):
        data.append([k,a,*point(d[a])])
    for a in ('R18','Mobile'):
        for q in (10,20,30,50):
            c=d[f'{a}/entropy/{q}/replace']
            u=d[f'{a}/random/{q}']
            o=d[f'{a}/oracle/{q}']
            bounds=u['quantiles']['all']
            controls.append([k,a,q,pct(c['escalated']),f(one(c)),*[f(x) for x in bounds],f(one(o)),f(one(o,'infill'))])
report('LARGE_DATA_CASCADE_RESULTS',f'''
# Large-data adaptive inference

Phase 9 archival reproduction recomputed the five balanced budgets, 480,725 eligibility count, source contrasts and Pareto statistics byte for byte. Its 20% and 30% policies were **2K-trained**. Phase 10 uses 10K, 50K and 100K Phase 9 validation-selected checkpoints and new full natural-mixture checkpoints. For both paired seeds, each CNN and Swin share the same fit membership and release-held images. Calibration alone determines temperatures and escalation cutoffs. Labels are nominal.

{md(['Budget/seed','Policy','Overall F1','Line','Infill','Accuracy','Defects accepted as Good','Good flagged','Escalation','Errors corrected','New errors'],data)}

{md(['Budget/seed','CNN','Nominal target %','Achieved escalation','Entropy F1','Random p2.5','Random median','Random p97.5','Oracle F1','Oracle infill'],controls)}

Random has 100 masks at the achieved entropy-route count. The label-informed oracle first routes correctable errors and avoids introducing errors wherever the count permits. This upper-bounds achievable accuracy for those two models and fixed route count, even though its macro F1 is not optimized. Corrected and new errors refer to changes relative to the first CNN on routed images.

[Phase 9 reproduction including exact route and latency receipts](results/phase9_reproduction.json) · [Phase 10 per-image routes and probabilities](results/routing_predictions.csv.gz)
''')

abl=[]
for ident in ('full/51','full/52'):
    for k,q in D[ident]['policies'].items():
        if q['kind']!='cascade' or round(q['target']*100) not in (20,30):continue
        abl.append([ident,k,f(q['swin_weight']),pct(q['escalated']),f(one(q)),f(one(q,'infill')),
             q['corrected'],q['introduced'],*[str(q['by_class'][v]['corrected'])+' / '+str(q['by_class'][v]['introduced']) for v in ('good','under','over')]])
report('ROUTING_AND_FUSION_ABLATIONS',f'''
# Routing and fusion ablations

The first model provides confidence, entropy, margin and the predicted class. Predicted-class conditioned entropy uses a separate calibration quantile when that bucket has at least 15 examples. The regularized benefit router uses standardized probability/uncertainty features and learns three outcomes: correctable, harmful and unchanged. Its score is predicted probability of correction minus probability of harm. Cross-fitted calibration scores set its cutoff, then it is refit on all calibration examples. It uses no printed-pattern field. Verified runtime pattern metadata is unavailable, so a pattern-conditioned router was not evaluated.

For the exact same routed images, compare full replacement, unweighted probability mean, and a Swin weight selected from 0.25, 0.50 or 0.75 by calibration macro F1. Other images retain CNN probabilities. The corresponding error counts isolate the routed portion. The main slice is shown here. The machine-readable ledger includes all budgets, targets and secondary seeds.

{md(['Budget/seed','Route and fusion','Swin weight','Actual escalation','Overall F1','Infill F1','Corrected','New errors',
      'Good + / −','Under + / −','Over + / −'],abl)}

Measured latency covers the prespecified entropy policies, reference ensembles and both full seed-51 primary fusion alternatives. The broader routers are accuracy ablations. This does not support an additional latency or advancement claim for the learned router.
''')

gates=[]
for name,b in B.items():
    is_harm=name=='defect_accept'
    limit=m['false_accept_harm_margin'] if is_harm else -m['f1_loss_margin']
    side='upper95' if is_harm else 'lower95'
    gates.append([name,pp(b['point']),side,pp(b[side]),pp(limit),str(M['gates'][name])])
for panel,q in T['primary'].items():
    for end,limit in [('mean',m['mean_latency_ratio']),('p95',m['p95_latency_ratio'])]:
        gates.append([f'{panel} {end} ratio',f(q[f'{end}_ratio']),'upper95',f(q[f'{end}_ratio_upper95']),
                      f(limit),str(M['gates'][f'{panel}_{"latency" if end=="mean" else "tail"}'])])
result=('The prespecified operating policy passed all exposed-development gates.' if M['passed'] else
        'The prespecified operating policy did not pass all exposed-development gates.')
report('NONINFERIORITY_ANALYSIS',f'''
# Noninferiority analysis

**{result}** The sole primary policy was full-data seed-51 R18 entropy at the 20% target with probability replacement, designated before opening Phase 10 results. The standalone classification comparator **{compare}** was chosen by the frozen validation rule. Standalone Swin is the latency comparator. A different post hoc route, fusion, threshold or pretrained architecture cannot substitute for this result.

{md(['Endpoint','Point estimate','One-sided bound','Bound','Practical limit','Pass'],gates)}

Classification effects and limits are in percentage points. Latency rows are cascade/standalone ratios. Accuracy bounds use 2,000 paired stratified image resamples. Latency bounds use 2,000 paired image resamples with all three timing repetitions retained. The overall and infill lower bounds must satisfy −0.50 pp, the additional defective-to-Good upper bound +1.00 pp, the mean latency ratio upper bound 0.80 and P95 upper bound 1.10 on both panels. These prespecified engineering tolerances have no physical or clinical validation.

The joint claim needs every one-sided test to pass. This intersection–union procedure applies to one primary policy with a conjunction of endpoints. Secondary policy results and hash sensitivities are descriptive. Data are already exposed and run-level independence is unknown. Bounds condition on the checkpoints and this released cohort. A point estimate alone does not establish noninferiority.
''')

rr=[]
for n in ('10000','50000','100000','full'):
    for name in (*MODELS,'R18/entropy/20/replace','R18/entropy/30/replace','R18/ensemble','Mobile/ensemble'):
        q=D[f'{n}/51']['policies'][name]
        r0=q['reliability']
        for target in ('0.8','0.9','1.0'):
            p=q['operating'][target]
            rr.append([n,name,target,f(r0['nll']),f(r0['brier']),f(r0['ece']),f(r0['aurc']),
                       p['n_acted'],p['n_referred'],f(p['accuracy_acted']),f(p['macro_f1_acted']),
                       f(p['macro_f1_line_acted']),f(p['macro_f1_infill_acted']),p['n_defect_accepted'],
                       p['n_good_flagged'],p['n_defective_referred'],p['n_good_referred']])
p80=r['operating']['0.8'];p100=r['operating']['1.0']
report('RELIABILITY_AND_REFERRAL',f'''
# Reliability and referral

Fit one temperature per checkpoint on the 600-image calibration cohort. ECE uses ten equal-width bins. Brier is the mean sum of squared three-class probability errors. Risk–coverage sorts by final confidence. Confidence quantiles from calibration define optional inspection referral. Cascade routing and final referral use separate stages.

{md(['Budget','Policy','Cal. coverage','NLL','Brier','ECE','AURC','Acted','Referred','Acted accuracy',
      'Acted F1','Acted line F1','Acted infill F1','Defects accepted','Good flagged','Defects referred','Good referred'],rr)}

All percentages and counts have distinct denominators. Acted accuracy and F1 condition on the nonreferred images. Defect acceptance and Good flags arise among acted images, but their rates use all actual defects and actual Good images respectively. Referrals divide by all evaluated images for coverage. A policy can improve acted accuracy by sending more cases to inspection. At the 80% calibration target the primary route referred {p80['n_referred']} of 2,000 images and accepted {p80['n_defect_accepted']} nominal defects, versus {p100['n_defect_accepted']} with no referral. This is a workload trade-off within nominal labels and does not verify the physical consequences of either decisions or referrals.

[Risk–coverage figure](figures/full_risk_coverage.png) · [Full referral metric ledger](results/policies.json)
''')

H=load('results/timing_hardware.json')
timings=[]
for n,q in T['by_policy'].items():
    b,p,k=n.split('/',2)
    timings.append([b,p,k,q['n'],pct(q['second_pass_rate']),*[f(q[t]) for t in ('mean','median','p95','p99')]])
report('MEASURED_LATENCY_REPORT',f'''
# Measured sequential latency

Use {H['gpu']}, PyTorch {H['torch']} and CUDA {H['cuda']}, native-input JPEG decode, batch 1 and BF16. Per budget, warm each model {H['warmup']} times. Randomize per-image policy order and image order in each repeat. Each policy has three repeats on both 120-image panels. Include decode, normalization, transfer, first model, CPU-synchronized probabilities, route computation, conditional Swin, fusion and final prediction. These times measure the operational classification path before optional human inspection. The natural panel resamples the exposed development roster according to nominal pattern/class shares from eligible real training images. It is a prevalence proxy.

{md(['Budget','Panel','Policy','Measurements','Second model invoked','Mean ms','Median','P95','P99'],timings)}

The host used {H['cpu']} with {H['os']} and Python {H['python']}. Maximum CUDA allocation was {H['warm_resident_model_peak_mib']:.1f} MiB with all three models resident. The parameter counts are {', '.join(a+' '+f"{v:,}" for a,v in H['model_parameters']['full'].items())}. These are workstation-specific batch-1 measurements. Tail latency includes the sequential second-stage cost. No independent acquisition or deployment workload was observed.

[Full-data timing versus F1](figures/full_latency_pareto.png) · [Per-image timings](results/timing_trials.csv)
''')

leak=[]
patterns=[]
for b,k in M['leakage'].items():
    for q,v in k.items():
        line=[b,q,v['n'],v['line'],v['infill']]
        line +=[f(v['scores'][a]['all']['f1']) for a in (*MODELS,primary)] if 'scores' in v else ['sparse']*4
        leak.append(line)
        if b=='full' and 'scores' in v:
            for g in ('line','infill'):
                patterns.append([q,g,v[g],*[f(v['scores'][a][g]['f1']) for a in (*MODELS,primary)]])
sim=load('results/simulation_summary.json')
h=rows('results/high_confidence_errors.csv') if (R/'results/high_confidence_errors.csv').exists() else []
from collections import Counter
high=Counter((r['budget'],r['seed'],r['model'],r['pattern']) for r in h)
report('ROBUSTNESS_AND_LEAKAGE_SENSITIVITY',f'''
# Robustness and leakage sensitivity

The byte-SHA and decoded-pixel-SHA audit found zero overlaps between any audited fit roster and the protected validation, calibration and evaluation cohorts. The exact-duplicate sensitivity therefore retains the same evaluation images. For each budget all arms use the same retained evaluation IDs at dHash exclusion radii 3, 4 and 6. Radius zero denotes the full cohort. Perceptual proximity cannot establish a printing run or detect every transform. Sparse strata are withheld rather than used to claim stable ranks.

{md(['Budget','Excluded dHash radius','Remaining','Line','Infill','R18 overall F1','Mobile','Swin','Primary route form'],leak)}

{md(['Full-data dHash radius','Pattern','Retained images','R18 F1','Mobile F1','Swin F1','Primary cascade F1'],patterns)}

At full budget, the matched release check stores the primary one-sided classification bounds under every sufficiently populated mask. High-confidence nominal errors use scaled probability of at least 0.90.

{md(['Budget','Seed','Arm','Pattern','Count of high-confidence errors'],[(*k,v) for k,v in sorted(high.items())])}

The 107 matched Blender states come from 19 held bakes and use base, palette and zoom views. Palette preserves projection. Zoom changes projection. Report agreement with the nominal simulation command alongside class flips and divergence. No simulation outcome validates physical deposition quality.

{md(['Budget','Arm','Pattern','View','Pairs','Class flips','JS','Base nominal agreement','View agreement'],[
(v['budget'],v['model'],v['pattern'],v['view'],v['n'],pct(v['flip']),f(v['js']),pct(v['base_agreement']),pct(v['agreement']))
for v in sim])}

[Exact overlap audit](results/exact_overlap_audit.json) · [Common hash masks](manifests/perceptual_masks.csv) · [Held state and bake pairs](results/simulator_pairs.csv)
''')

rb=full['R18/random/20']['quantiles']['all']
rand_delta=one(r)-rb[1]
accepted=M['passed']
decision=('Advance CACT as a candidate for the separate reserved-test approval gate.' if accepted else
          f'Retain {compare} as the strongest validation-selected full-data standalone reference. CACT did not clear the primary gate.')
sw=M['exposure']['Swin']['7512']; mb=M['exposure']['Mobile']['7512']; res=M['exposure']['R18']['7512']
newgain={a:pp(v['end_minus_balanced_100k']['all']['mean']) for a,v in M['exposure'].items()}
source_summary=' '.join(f'For {a} at {b.replace("/matched", " images")}, real minus mixed was {pp(v["all"]["difference"]["mean"])} pp overall and {pp(v["infill"]["difference"]["mean"])} pp on infill.'
                        for a,t in M['real_vs_mix'].items() for b,v in t.items() if b.endswith('/matched'))
fast=T['by_policy'][f'full/balanced/{primary}']
slow=T['by_policy']['full/balanced/Swin']
other_panels=[]
for pan in ('balanced','natural_proxy'):
    for name in (*MODELS,primary):
        v=T['by_policy'][f'full/{pan}/{name}']
        other_panels.append([pan,name,f(v['mean']),f(v['p95'])])
report('FINAL_METHODOLOGY_DECISION',f'''
# Final methodology decision

**{decision}** These are candidate-selection data on the previously exposed cohort. The reserved test was not opened.

1. **Full natural-mixture training.** Full-cycle minus balanced 100K endpoint macro F1 changes were {', '.join(a+' '+v+' pp' for a,v in newgain.items())}. The comparison changes source composition, count and total presentations. Use the 1,440→2,880→7,512 within-roster curve to interpret convergence.
2. **Real-only training.** {source_summary} Effects are conditional on the chosen count, arm and compatible class/pattern mixture.
3. **Swin at full scale.** Full-cycle mean overall/infill F1 was {f(sw['all'])}/{f(sw['infill'])} for Swin, {f(mb['all'])}/{f(mb['infill'])} for Mobile and {f(res['all'])}/{f(res['infill'])} for R18.
4. **Routing versus random.** At the primary achieved rate, ordinary entropy changed overall F1 by {pp(rand_delta)} pp versus the median of 100 matched-count random routes. It corrected {r['corrected']} errors and introduced {r['introduced']}. Oracle separation remains a theoretical accuracy bound.
5. **Performance margins.** {result} Primary overall and infill changes were {pp(B['overall']['point'])} and {pp(B['infill']['point'])} pp, with lower one-sided bounds {pp(B['overall']['lower95'])} and {pp(B['infill']['lower95'])} pp.
6. **Measured latency.** The balanced panel mean was {fast['mean']:.2f} ms for the cascade and {slow['mean']:.2f} ms for standalone Swin. The table below includes both faster-model references, with full timing detail in the measured report.
7. **Referral workload.** The 80% coverage-target setting referred {p80['n_referred']} cases and reduced the nominal accepted-defect count from {p100['n_defect_accepted']} to {p80['n_defect_accepted']}. It shifts work to inspection, and physical safety remains unverified.
8. **Reserved-test readiness.** {'Only a fresh authorization and the separate locked procedure could use the reserved test.' if accepted else 'Do not advance this cascade to the reserved test on the strength of these data. Preserve the candidate results and the standalone reference.'}

{md(['Timing panel','Policy','Mean ms','P95 ms'],other_panels)}

No new architecture search or operating deployment was initiated.
''')

report('RESEARCH_NOVELTY_VERIFICATION',f'''
# Research novelty verification

Confidence-based deferral and conditional computation are established. BranchyNet exits early within a model. Wang et al. evaluated cascades in both convolutional and vision-Transformer model families. Ratul et al. used a cascaded image classifier with CNN stages including ResNet18 and a final Swin stage. The main difference here is the extrusion task, the simple two-stage operating rule, and direct testing of tail latency and class-specific noninferiority. [BranchyNet](https://arxiv.org/abs/1709.01686) · [Wisdom of Committees](https://arxiv.org/abs/2012.01988) · [Ratul et al.](https://doi.org/10.1016/j.sysarc.2026.103753)

Learning to defer separates classifier confidence from the value of a second opinion. Jitkrittum et al. show when downstream error patterns can favor a post-hoc deferral rule. The regularized correction/harm router here applies this idea to testing whether the second model corrects or introduces nominal extrusion errors. [Learning to Defer](https://proceedings.mlr.press/v119/mozannar20b.html) · [Confidence-based deferral](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf)

Kelly et al. establish the source extrusion classification and control task. Zhang et al. report Transformer-based extrusion monitoring, and PRISMNet reports uncertainty-aware bioprinting control. They use different design and performance criteria. Phase 10 compares full train-origin data, source controls, sequential measured latency, inspection workload, and predefined uncertainty gates. Those are task-specific experimental contributions. This is no evidence of a first-ever confidence cascade, CNN–Transformer architecture or uncertainty method. It establishes neither state of the art nor independent printing-run or physical validation. [Kelly et al.](https://doi.org/10.1002/adfm.202424553) · [Zhang et al.](https://doi.org/10.1016/j.aei.2026.104323) · [PRISMNet](https://doi.org/10.1016/j.addma.2026.105185)
''')

report('RESERVED_TEST_EVALUATION_PROTOCOL',f'''
# Reserved test evaluation protocol

**The official test was not opened in Phase 10.** {result} A separate authorized evaluation would require a versioned lock with the chosen checkpoints, model source, exact-file and decode hash policy, preregistered endpoint and denominators, temperature and route/referral thresholds, per-seed or ensemble definition, latency panels, and uncertainty analysis.

1. Document the historical reservation and any exposures by earlier source authors or original baseline. Keep the official test unavailable to selection, model training and calibration.
2. Freeze the new method and valid comparator without official-test predictions. Preserve the calibration parameters and primary margins and record any deviations before access.
3. Run one image-level analysis on the reserved test and report complete class/pattern and error profiles, exposure and provenance limits. No test-based retries or model switches.
4. Treat unknown printing-run and crop ancestry as a limitation even if the test is scored. Physical ground truth, operational safety and clinical reliability are separate claims.

If the current cascade gate fails, retain this protocol without spending the test to rescue the method. Any revised operating condition should use separate predeclared evidence.
''')

arch=[[k,f(v['f1']),f(v['infill']),v['corrected'],v['introduced'],f(v['latency']['mean_ms'])]
      for k,v in V['archived_routes'].items()]
gpu_hours=sum(v['seconds'] for k,v in L['trainings'].items() if '_scale_' not in k)/3600
base_text=f"Primary {f(one(r))} overall and {f(one(r,'infill'))} infill versus {compare} {f(one(base))} and {f(one(base,'infill'))}."
report('EXECUTIVE_SUMMARY_FOR_CHATGPT',f'''
# Phase 10 executive handoff

{decision} {base_text} Both paired seeds and all three architectures completed the 480,725-image natural-mixture cycle at 7,512 updates. Real-only source contrasts used 50K and matched 100K rosters. The archived 2K cascade evidence was reproduced independently and was not pooled with new 10K/50K/100K/full results.

The frozen full-data R18 entropy 20% replacement rule faced one validation-selected standalone comparator for classification and Swin for latency. {result} Timing used balanced and natural-proxy panels, and classification margins used paired one-sided bounds. The official test remained reserved. No independent printing-run or physical performance claim follows.
''')
titles=[('Full natural training','FULL_DATASET_TRAINING_RESULTS'),('Real-only source contrasts','REAL_ONLY_TRAINING_RESULTS'),
('Large-data cascade','LARGE_DATA_CASCADE_RESULTS'),('Routing and fusion','ROUTING_AND_FUSION_ABLATIONS'),
('Noninferiority','NONINFERIORITY_ANALYSIS'),('Reliability and referral','RELIABILITY_AND_REFERRAL'),
('Measured latency','MEASURED_LATENCY_REPORT'),('Robustness and leakage','ROBUSTNESS_AND_LEAKAGE_SENSITIVITY'),
('Prior work and originality','RESEARCH_NOVELTY_VERIFICATION'),('Methodology decision','FINAL_METHODOLOGY_DECISION'),
('Reserved-test protocol','RESERVED_TEST_EVALUATION_PROTOCOL'),('Executive handoff','EXECUTIVE_SUMMARY_FOR_CHATGPT')]
links='\n'.join(f'- [{a}]({b}.md)' for a,b in titles)
report('MASTER_PHASE10_REPORT',f'''
# Master Phase 10 report

**{decision}** {base_text}

All six full natural-mixture fits reached all **480,725** eligible images. Four full real-only fits each reached **322,543** unique images. The 22 new fits used {gpu_hours:.2f} GPU-active wall hours for their measured training loops, against the 24-hour soft budget. That excludes offline cache building and separate inference. The validation-selected seed-51 reference was {compare}. The primary operating policy was specified once before new scoring. {result} The exposure, source, calibration and latency studies use the same development release with separate validation/calibration inputs.

## Reproduced Phase 9 reference

{md(['2K-trained archived route','Overall F1','Infill F1','Corrected','New errors','Measured mean ms'],arch)}

Those archived policies used 2K-trained checkpoints. They do not establish that routing preserves performance for 100K or full-data checkpoints. The 50K source comparison reuses Phase 9 balanced artifacts. The 100K real-only test adds a class/pattern-matched companion mixture while retaining the prior fully balanced 100K reference.

[Progress](PHASE10_PROGRESS.md) · [Frozen protocol](FROZEN_PROTOCOL.md)

{links}
''')
progress=R/'PHASE10_PROGRESS.md'
old=progress.read_text(encoding='utf-8-sig')
marker='## Completed and deferred scope'
if marker not in old:
    progress.write_text(old.rstrip()+'\n\n'+marker+'\n\n'
       '- Reproduced Phase 9 study and Pareto statistics byte for byte.\n'
       '- Completed six natural-mixture fits, the 12 new targeted source fits and four full real-only fits. The initial source design assertion was resolved by permitting eligible images shared by both arms.\n'
       '- Scored sealed checkpoint exports, the bounded routers and referral, measured panels, Blender interventions and diagnostic hash sensitivities.\n'
       '- Deferred any extra natural exposure cycle. Runtime pattern conditioning remains unsupported by available metadata.\n'
       '- The official test remained closed.\n',encoding='utf-8')
print('Completed Phase 10 report set')
