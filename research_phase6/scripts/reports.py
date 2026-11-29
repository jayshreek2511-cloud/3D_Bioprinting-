"""Produce the Phase 6 report set from sealed analysis outputs."""
from collections import Counter
import hashlib
import json
import numpy as np
from infer import R,P5,table,write

S=R/'results'
A=json.loads((S/'audit.json').read_text())
M=json.loads((S/'reliability.json').read_text())
F=json.loads((S/'simulation.json').read_text())
m=M['models']
strong=m['C01_max']['all']
scaled=m['C04_temperature']['all']
ensemble=m['C05_ensemble']['all']
d=M['decisions']
g=F['geometry']

def pct(x):
    return f'{100*x:.1f}%'

def report(name,text):
    (R/'reports'/f'{name}.md').write_text(text.strip()+'\n',encoding='utf-8')

def md(head,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head),*rows])

history=[]
for phase,root in enumerate(('research_audit','research_pilots','research_trials','research_phase4','research_phase5'),1):
    for f in sorted((R.parent/root/'reports').glob('*.md')):
        contents=f.read_text(encoding='utf-8-sig')
        history.append(dict(phase=phase,report=f.relative_to(R.parent).as_posix(),
                            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),lines=len(contents.splitlines())))
write(R/'manifests/source_report_inventory.csv',history)
reviewers={}
for name in ('A','B'):
    path=R.parent/'research_pilots/annotations'/f'independent_{name}.csv'
    rows=table(path)
    reviewers[name]=dict(cases=len(rows),completed=sum(any(v.strip() for k,v in row.items() if k!='blind_id') for row in rows))
(S/'review_status.json').write_text(json.dumps(reviewers,indent=2))
assert all(v['cases']==48 for v in reviewers.values())

report('PREDICTION_ERROR_AUDIT',f'''
# Prediction error audit

The inventory covers Phases 3–5 and lists source file, cohort, ID/label/pattern fingerprint, and logit availability. Phases 3 and 4 saved hard predictions in the audited CSVs. Phase 5 saved logits. Matching requires identical image IDs, labels and pattern. Smoke runs are inventoried and excluded from summaries. Reused images across phases can be compatible even if cohort names differ. Repeated results and optimizer seeds may be dependent. The broad archive frequency is descriptive and weights each included run equally. The separate strong reference screen uses exactly three compatible seeds and 600 distinct evaluation images.

{md(['Cohort labels','Images','Runs','All correct','All incorrect'],[
(', '.join(x['cohorts']),x['n'],x['runs'],x['always_correct'],x['always_incorrect']) for x in A['clusters']])}

{md(['Pattern','Images','All 3 correct','All 3 incorrect','Any wrong at confidence ≥0.90','Seed disagreement','Good→Over','Over→Good','Under→Good'],[
[k]+[x[v] for v in ('n','always_correct','always_incorrect','high_confidence_incorrect','disagreement','good_to_over','over_to_good','under_to_good')]
for k,x in A['reference'].items()])}

Directed errors in the second table use the ensemble argmax. “Correct” means agreement with the nominal command label. High-confidence errors and seed disagreement are flags for review. They cannot establish ambiguity or label error. The per-cohort CSVs include per-image error and disagreement rates and directed counts.

Phase 3 architectures were compared using same-seed pairs on exactly matched image IDs. B01 is the ordinary custom CNN, B02 is pretrained ResNet18, B03 is the frozen DINOv2 linear probe, and B04 is the hybrid. Architecture contrasts include the corresponding preprocessing and fitting recipes.

{md(['Architecture arm A','Arm B','Domain','Disagreement'],[
(x['arm_a'],x['arm_b'],x['domain'],pct(float(x['disagreement']))) for x in table(S/'architecture_disagreement.csv')])}

[Analyst contact sheet](../figures/analyst_error_contact_sheet.jpg) · [File inventory](../manifests/archive_prediction_inventory.csv)
''')

strata=['consistent_incorrect','high_confidence_incorrect','high_disagreement','consistent_correct','random_control']
report('BLINDED_REVIEW_PROTOCOL',f'''
# Blinded review protocol

The 120-image error packet has 60 line and 60 infill images from the frozen 600-image provisional evaluation cohort. It is separate from the prior 48-image geometry review. Share only the reviewer-only packet. The analyst key is in the manifests directory and the analyst montage shows the strata.

{md(['Selection stratum','Line','Infill'],[(k.replace('_',' '),*[A['reference'][p]['packet_strata'].get(k,0) for p in ('line','infill')]) for k in strata])}

Selection proceeded in the table order without replacement, capped at 12 per targeted stratum per pattern. Line had only four consistent errors and seven remaining high-confidence errors after the first stratum was selected. Seeded random draws from the remaining images filled both pattern quotas. These controls are sampled from the residual pools. The enrichment and overlapping criteria prevent estimation of population prevalence from the 120-image packet alone.

Two reviewers should record observed category, ambiguity, nozzle visibility, material boundary visibility, overlap, possible transition, confidence and inability to determine. Lock original responses before any adjudication. Report raw agreement and category agreement with uncertainty counts, then compare ambiguity and visibility between sampled strata within pattern. Interpret disagreement with nominal command among determinate, concordant observations separately from indeterminate or discordant reviews. A single frame can suggest a transition but confirming it requires a time series. No reviewer responses have been entered.

[Reviewer instructions](../annotations/README.md)
''')

report('REFERENCE_RELIABILITY',f'''
# Strong reference reliability

Phase 4 B06 is the long-budget fully fine-tuned pretrained ResNet18 fitted to 6,000 real and official synthetic images collectively. The three restored checkpoints exactly reproduced archived development hard predictions on 1,200 images each. Phase 6 uses full-precision logits for 900 real images and 321 renders. It uses seed 42 as the fixed single-model reference, following the archive's representative-seed convention, and averages probabilities of seeds 42–44 for C05. No checkpoint was fitted or reselected. The frozen real cohort excludes IDs and decoded-exact matches to the Phase 3 fit and development cohort. Source-run and augmentation-parent overlaps remain unknown. Phase 5 already used the real cohorts for exploration. They are suitable for provisional comparisons.

{md(['Method','Accuracy','Macro F1','NLL','Brier','ECE','Error AUROC','Error AP','AURC'],[
[k]+[f'{x[v]:.3f}' for v in ('accuracy','macro_f1','nll','brier')]+[f"{x['top']['ece']:.3f}"]+
[f'{x[v]:.3f}' for v in ('error_auroc','error_ap','aurc')] for k,gp in m.items() for x in [gp['all']]])}

C01 uses maximum softmax probability, C02 entropy and C03 the top-two margin. Their class probabilities and categories are identical. C04 minimizes calibration NLL for one scalar temperature, {M['temperature']:.3f}, using 300 calibration images. C05 uses the equal-weight ensemble. Ensemble disagreement uses the mean KL divergence of seed probabilities from the ensemble mean. C06 MC dropout was postponed because the strong reference lacks a comparable dropout-trained checkpoint. A dropout-equipped custom CNN has a different architecture and training protocol.

Brier is mean summed three-class squared error. ECE uses 10 equal-width bins on [0,1], left closed except for the final bin, which includes 1. Top-label ECE compares maximum probability against nominal agreement. Classwise ECE compares predicted class probability against the corresponding one-versus-rest outcome. Error AP prevalence corresponds to each model's error rate. AURC is the mean cumulative nominal multiclass error over every image prefix sorted by increasing uncertainty. The retrospective rank curves differ from operating decisions whose thresholds were fixed on calibration.

{md(['Classwise ECE','Good','Under','Over'],[
(k,*[f"{x['classwise'][label]['ece']:.3f}" for label in ('good','under','over')])
for k,gp in m.items() for x in [gp['all']] if k in ('C01_max','C04_temperature','C05_ensemble','pattern_temperature')])}

[Reliability diagrams](../figures/reliability.png) · [Risk–coverage curves](../figures/risk_coverage.png) · [Metrics and bin counts](../results/reliability.json)
''')

rows=[]
for goal,block in d.items():
    entries=block.items() if goal.startswith('0.') else [(goal,block)]
    for method,x in entries:
        rows.append([goal,method,*[pct(x[k]) for k in ('coverage','referred','acted_binary_error','acted_multiclass_error','defective_accepted','good_flagged')]])
operating=[]
for q,x in M['matched_phase5_targets'].items():
    p=x['low_data_D05']
    operating.append([pct(float(q)),pct(np.mean(x['strong_false_reject'])),pct(np.mean(x['strong_false_accept'])),
                       pct(np.mean([v['false_rejection'] for v in p])),pct(np.mean([v['false_acceptance'] for v in p]))])
report('SELECTIVE_CLASSIFICATION',f'''
# Selective extrusion assessment

Actions are accept as Good, flag as defective, and refer. Confidence rejection thresholds come from calibration score quantiles of the target coverage. Defect subtype is the larger of probabilities for Under and Over when an image is flagged. Asymmetric decisions use separate thresholds on calibrated Good probability. Calibration grid search first meets the coverage target using the minimum covered count, then minimizes empirical error cost using a 5:1 defect-acceptance to Good-flag ratio. This ratio is illustrative. Conventional controls use argmax without referral or a single cost-tuned binary threshold with no referral. Pooled temperature is fit for NLL first. Decision thresholds are a separate calibration step.

{md(['Cal. coverage target','Policy','Eval. coverage','Referred','Acted binary error','Acted 3-class error','Defects accepted','Good flagged'], rows)}

Defects accepted divides by all 400 nominal defect images. Good flagged divides by all 200 nominal Good images. Acted error divides by the number of decisions made. Nominal class proportions are balanced by design and may differ from acquisition prevalence. At nominal 80% coverage, pooled confidence covers {pct(d['0.8']['confidence']['class_coverage']['good'])} of Good, {pct(d['0.8']['confidence']['class_coverage']['under'])} of Under and {pct(d['0.8']['confidence']['class_coverage']['over'])} of Over. Full class and pattern coverage for every policy is in the metrics. Coverage transfers imperfectly from calibration to evaluation. The confidence policy reached {pct(d['0.95']['confidence']['coverage'])} at 95% calibration target, so its result describes the achieved coverage.

## Direct check of the Phase 5 low-data result

These are separate decisions without referral, using the same calibration rule and cohorts as Phase 5. Strong reference scores are averaged across three archived seeds and D05 across five. Achieved rates can differ despite common calibration targets. Training budgets and sources differ. This comparison quantifies the size of the reference operating problem and cannot isolate a training treatment.

{md(['Cal. false rejection target','B06 eval. false rejection','B06 eval. false acceptance','D05 eval. false rejection','D05 eval. false acceptance'],operating)}

At 80% calibration coverage, the asymmetric policy accepts fewer nominal defects than pooled confidence while flagging more nominal Good images. High-coverage cost tuning disproportionately flags Good. Thresholds quantify image-level comparisons relative to nominal labels. Their workload and safety implications need independent run-level evaluation and a defensible error-cost model.
''')

pr=[]
for name in ('C01_max','C04_temperature','C05_ensemble','pattern_temperature'):
    for k in ('line','infill'):
        u=m[name][k]
        pr.append([name,k,*[f'{u[v]:.3f}' for v in ('macro_f1','nll','error_auroc','error_ap','aurc')],
                   f"{u['top']['ece']:.3f}",*[f"{u['confidence_quantiles'][z][1]:.3f}" for z in ('correct','incorrect')]])
cov=[]
for q in ('0.5','0.7','0.8','0.9','0.95'):
    for method in ('confidence','pattern_threshold'):
        x=d[q][method]
        cov.append([q,method,pct(x['pattern_coverage']['line']),pct(x['pattern_coverage']['infill']),
                    pct(x['pattern_acted_risk']['line']),pct(x['pattern_acted_risk']['infill'])])
report('PATTERN_SPECIFIC_RELIABILITY',f'''
# Pattern-specific reliability

There are 150 calibration and 300 evaluation images per pattern, with equal nominal class counts. Infill accuracy is lower on each of the three individual seeds, and the ensemble preserves the difference. The original dataset publication also reported lower live infill accuracy. Within-release differences may reflect deposition overlap, label construction, history and other pattern-specific conditions. Their contributions remain unmeasured. [Kelly et al., 2025](https://doi.org/10.1002/adfm.202424553)

{md(['Method','Pattern','Macro F1','NLL','Error AUROC','Error AP','AURC','ECE','Median confidence correct','Median confidence incorrect'],pr)}

Pooled temperature is {M['temperature']:.3f}. Separate temperatures are {M['pattern_temperatures']['line']:.3f} for line and {M['pattern_temperatures']['infill']:.3f} for infill. Pattern-specific temperature improves line ECE relative to pooled scaling, while worsening infill ECE here. Pattern-specific calibration thresholds below both use probabilities from the pooled temperature. Each separate subgroup threshold has only 150 calibration images and must remain provisional, particularly at high coverage.

{md(['Cal. target','Policy','Line coverage','Infill coverage','Line acted 3-class risk','Infill acted 3-class risk'],cov)}

The relative referral change at the 80% target comes with an overall error tradeoff. Pattern metadata is available in this release and in authored simulation. Deployment requires reliable pattern metadata from the printing program plus synchronization to image timestamps. The baseline predicts from an image without being passed the pattern.
''')

summary=[]
for block,key in [('appearance','appearance'),('phases','phase'),('trajectories','trajectory')]:
    summary.extend([block,x[key],x['n'],pct(x['accuracy']),pct(x['confidence']),x['high_confidence_errors'],f"{x['entropy']:.3f}"]
                   for x in F[block])
report('SIMULATION_STRESS_TESTS',f'''
# Controlled simulation stress tests

The existing Phase 5 holdout has 107 geometry states across 19 bakes and four trajectory families. Each state has base, held palette and zoom views. The Phase 4 strong classifier was trained on official real and synthetic images. Its performance on these authored renders is a controlled transfer diagnostic. The table uses seed 42. Phase and trajectory rows use only base images. Label agreement is against nominal commands. Projected geometry and step timing are separate variables.

{md(['Grouping','Slice','Images','Nominal agreement','Mean top probability','Wrong at ≥0.90','Entropy'],summary)}

{md(['Intervention','Matched meshes','Class flips','Agreement change (pp)','Confidence change (pp)'],[
(k,x['n'],x['flips'],f"{100*x['accuracy_delta']:+.1f}",f"{100*x['confidence_delta']:+.1f}")
for k,x in F['paired'].items()])}

{md(['Seed','Base agreement','Base confidence','Confidence-based shift AUROC'],[
(k,pct(x['base_accuracy']),pct(x['base_confidence']),f"{x['uncertainty_sim_vs_real_auroc']:.3f}")
for k,x in F['seed_sensitivity'].items()])}

The shift AUROC treats the 107 base renders as one known shifted domain and the 600 real images as the comparison domain, with higher uncertainty used to flag shift. This is descriptive and cannot establish detection on new real domains. Raw confidence remained much higher than nominal agreement on these renders. Zoom reduced confidence while improving nominal agreement in this cohort. The rising and falling post-step mixtures have different command labels, paths, time since change and bake counts. Falling already excludes the late parallel-wide bake from the original freeze. These factors prevent a causal attribution to transition direction. Steady states can also produce confident errors. The per-image table includes nominal labels, frames since step, bake, and trajectory, and the JSON includes bake-level aggregates.

[Summary figure](../figures/simulation_stress.png) · [Per-render audit](../results/simulation_per_image.csv)
''')

report('GEOMETRY_ERROR_DETECTION',f'''
# Geometry as an error-detection signal

The Phase 5 zoom audit supplied validated projected width-to-bore measurements on {g['n']} eligible base-image geometries, from {g['bakes']} bakes on straight and arc routes. The response is disagreement with the nominal command label of the B06 seed-42 prediction. {g['errors']} of {g['n']} are errors by that definition. Geometry is the projected ratio and its absolute distance from one. No measurements from real imagery were used.

{md(['Nominal class','Count','Median ratio','Classifier disagreements'],[
(k,x['n'],f"{x['median_ratio']:.3f}",x['errors']) for k,x in g['labels'].items()])}

{md(['Signal','Error AUROC','Error AP'],[
(k,f"{g[k]['auc']:.3f}",f"{g[k]['average_precision']:.3f}") for k in
('raw_confidence','confidence','geometry','combined')]+[
('combined shuffled, median [2.5%, 97.5%]',
 ' / '.join(f"{g['combined_shuffled']['auc'][i]:.3f}" for i in (1,0,2)),
 ' / '.join(f"{g['combined_shuffled']['average_precision'][i]:.3f}" for i in (1,0,2)))])}

The three fitted comparators use standardized logistic regression and hold out one full bake at a time. Scaling is fit within each train split. The shuffle comparison permutes the ratio in fit and held data separately within each outer split for 100 fixed-seed replicates. The ranges describe those permutations. The raw confidence ranking is a fixed baseline and requires no fit. Combining geometry with the fitted confidence model improved pooled AUROC relative to that fitted comparator. It reached approximately the upper end of the shuffled AUROC distribution, with AP inside that distribution. The simple raw confidence ranking performed better on both metrics. The high concentration of failures by nominal class and the restriction to two line trajectories limit interpretation. Geometry yielded no demonstrated incremental advantage over the practical raw confidence baseline. Real validation requires blinded geometry observations and calibrated independent runs.
''')

report('INDEPENDENT_EVALUATION_READINESS',f'''
# Independent real evaluation readiness

The two prior 48-image geometry review sheets have {reviewers['A']['completed']} and {reviewers['B']['completed']} completed responses. The separate 120-image error review is prepared with two empty forms. The original author request was checked and remains unsent. It asks for released-image to run, video, frame and augmentation-parent mappings, grouped split assignments, time synchronization, labeling and optical calibration. Those records remain unresolved.

An institutional collection is technically plausible based on the published camera and calibration approach and the prior acquisition protocol. Workspace records provide no evidence of local facility access, funding, staffing or a scheduled session. An initial independent acquisition should retain synchronized video, print program and settings, camera and scale calibration, session and run identifiers, and unaugmented source frames. Keep line and infill and both change directions within the plan. Assign whole runs to fit, calibration and locked evaluation before processing. Capture observed judgments and physical measurement eligibility separately from command labels. Have two independent reviewers mark visibility, ambiguity, observed category and uncertainty, then adjudicate discordant cases separately. Choose eventual sample size from variability across pilot runs and a predefined precision objective.

[Published acquisition](https://doi.org/10.1002/adfm.202424553)
''')
for name in ('AUTHOR_DATA_REQUEST_DRAFT','REAL_ACQUISITION_PROTOCOL'):
    report(name,(P5/'reports'/f'{name}.md').read_text(encoding='utf-8-sig'))

report('RESEARCH_DIRECTION_DECISION',f'''
# Research direction decision

| Hypothesis | Current evidence | Evidence needed for stronger conclusions |
| --- | --- | --- |
| Selective classification is measurable and useful to investigate | At an 80% calibration coverage target, the strong reference covers {pct(d['0.8']['confidence']['coverage'])} of evaluation and makes {pct(d['0.8']['confidence']['acted_binary_error'])} binary errors among acted images. Full-coverage argmax makes {pct(d['argmax_no_referral']['acted_binary_error'])}. The strong reference's matched binary operating points are substantially better than the Phase 5 low-data model. | Locked independent runs, observed-deposition labels, and application-specific costs and referral workload. |
| Line and infill have a reliability gap | Ensemble macro F1 is {m['C05_ensemble']['line']['macro_f1']:.3f} line and {m['C05_ensemble']['infill']['macro_f1']:.3f} infill. Every strong seed agrees on the direction. | Paired run-level sampling, control of nuisance variables, and review of overlap, boundaries and ambiguities. |
| Confidence can fail under shift | Seed 42 averaged {pct(F['appearance'][0]['confidence'])} confidence on base renders with {pct(F['appearance'][0]['accuracy'])} nominal agreement. Some matched interventions change the selected class with little average confidence response. | Real shifts with synchronized acquisition. The simulation contrast does not identify the real failure mechanisms. |
| Ambiguity relates to classifier error | A blinded, enriched 120-image packet is ready. Human outcomes are pending. | Independent scoring and adjudication, then test within pattern while accounting for enriched sampling. |
| Geometry adds information beyond confidence | The combined simulation model loses to raw confidence on the eligible cohort. | Real validation is pending. Additional simulation tests would need other bakes and a stronger preregistered comparison. |

T17 and T18 are completed as provisional calibration and ensemble comparisons. T19 has a descriptive confidence-based domain discrimination check. A domain-aware referral effect on unseen real domains remains pending. T20 and T21 await reviewer judgments and command provenance. T22 and T23 are completed as controlled stress and pattern calibration screens. T24 is complete for the limited simulation subset, with real testing pending.

A defensible paper could ask how much nominal and observed-deposition error a conventional classifier avoids when it refers uncertain cases, and whether that gain transfers across patterns and independent runs. The Phase 5 paired and shuffled-target results make a substantive comparative section. The controlled width-to-bore measurement and matched render counterfactuals offer distinct simulation evidence. Temperature scaling and ensembling are established baselines. Prior work already includes uncertainty-aware bioprinting control. Methodology selection and novelty claims remain open. [Targeted literature review](TARGETED_LITERATURE_REVIEW.md)
''')

report('EXECUTIVE_SUMMARY_FOR_CHATGPT',f'''
# Phase 6 executive handoff

The three strong Phase 4 ResNet18 checkpoints reproduce archived development predictions exactly. On the reused provisional 600-image cohort, seed 42 achieved {strong['macro_f1']:.3f} macro F1 and {strong['error_auroc']:.3f} error AUROC. The ensemble achieved {ensemble['macro_f1']:.3f} macro F1 and {ensemble['error_auroc']:.3f} error AUROC. Pooled scaling changed ECE from {strong['top']['ece']:.3f} to {scaled['top']['ece']:.3f}. Infill remains harder on all three seeds. Confidence referral, calibrated on 300 disjoint images, incurred {pct(d['0.8']['confidence']['acted_binary_error'])} binary error at {pct(d['0.8']['confidence']['coverage'])} achieved coverage.

In held render studies, confidence can be high despite widespread nominal label disagreement. Geometry adds no demonstrated gain beyond raw confidence in the simulated subset. Real ambiguity and nominal-to-observed discordance remain unmeasured. Completed 120 image packet preparation with empty reviewer forms. The separate 48-image geometry review remains blank. Prior art includes PRISMNet. Priority evidence is blinded observed categorization and whole-run real evaluation. No final method, no new model training and no use of the official test.
''')

sections=[('Prediction audit','PREDICTION_ERROR_AUDIT'),('Blinded review','BLINDED_REVIEW_PROTOCOL'),
('Strong reference','REFERENCE_RELIABILITY'),('Selective assessment','SELECTIVE_CLASSIFICATION'),
('Pattern reliability','PATTERN_SPECIFIC_RELIABILITY'),('Simulation stress','SIMULATION_STRESS_TESTS'),
('Geometry','GEOMETRY_ERROR_DETECTION'),('Real evaluation','INDEPENDENT_EVALUATION_READINESS'),
('Decision','RESEARCH_DIRECTION_DECISION'),('Executive handoff','EXECUTIVE_SUMMARY_FOR_CHATGPT'),
('Literature','TARGETED_LITERATURE_REVIEW')]
index='\n'.join(f'- [{title}]({path}.md)' for title,path in sections)
report('MASTER_PHASE6_REPORT',f'''
# Master Phase 6 report

**The strongest archive evidence supports studying referral and its pattern-dependent error tradeoff.** The strong reference makes fewer nominal errors than the low-data Phase 5 model at comparable calibration targets. Its confidence still ranks errors well enough to reduce error by deferring some images. Independent observed labels and real run provenance remain essential.

Phase 1 established the release structure and provenance gap. Phase 2 supplied counterfactual rendering and review infrastructure. Phase 3 established the architecture screens and fixed official-train fit and development sets. Phase 4 verified the conventional long-budget ResNet18 checkpoints. Phase 5 failed to establish a stable per-image geometry supervision lift under its protocol and validated projected width-to-bore measurement in controlled renders. The source report inventory records {len(history)} files across these phases.

Phase 6 reused three checkpoints, ran inference only, and used the Phase 5 frozen 300/600 real image cohorts plus 321 held synthetic renders. The archived prediction audit covers nine cohorts matched exactly by ID, label and pattern. The official test was reserved. Strong performance and selective reliability are measured on provisional samples with unknown run independence. The analysis found a line/infill reliability gap, overconfidence on held renders, and no incremental advantage from geometry over raw confidence on the eligible subset. The analyst-only error key is kept separate from the reviewer-only packet. No human results were recorded and no method was finalized.

## Reports

{index}

[Reproduction](../scripts/REPRODUCE.md) · [Progress and trial status](../PHASE6_PROGRESS.md)
''')
print('Phase 6 report set written')
