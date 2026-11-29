"""Produce the Phase 7 exploratory reports from the fixed scoring run."""
from collections import Counter
from pathlib import Path
import hashlib
import json
from policies import R, SIGNALS, TARGETS, COSTS, table, write

root=R.parent
M=json.loads((R/'results/policy_metrics.json').read_text())
verify=json.loads((R/'manifests/checkpoint_verification.json').read_text())
P=M['policies']
E=M['matched']
ensemble=M['models']['ensemble']
single=M['models']['seed42']
win=ensemble['winner']

def pct(x):
    return f'{100*x:.1f}%'

def dec(x):
    return f'{x:.3f}'

def md(head,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [head,['---']*len(head),*rows])

def report(name,text):
    (R/f'{name}.md').write_text(text.strip()+'\n',encoding='utf-8')

archive=[]
for phase,d in enumerate(('research_audit','research_pilots','research_trials','research_phase4','research_phase5','research_phase6'),1):
    for f in sorted((root/d/'reports').glob('*.md')):
        content=f.read_text(encoding='utf-8-sig')
        archive.append(dict(phase=phase,report=f.relative_to(root).as_posix(),
                            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),lines=len(content.splitlines())))
write(R/'manifests/source_report_inventory.csv',archive)

counts=Counter(r['domain'] for r in table(R/'manifests/feature_fit.csv'))
report('DISTRIBUTION_FAMILIARITY',f'''
# Distribution familiarity

The frozen reference uses 512-dimensional global average pooling features from the archived fine-tuned ResNet18 members. Features are standardized within model using the 6,000 archived fit images only ({counts['real']:,} real and {counts['synthetic']:,} official synthetic). The held simulation is separately authored and was excluded. The Phase 5 real calibration and evaluation cohorts were excluded from all feature statistics. The Phase 7 reference reproduces all archived classifications and uses the same preprocessing. Recorded weights, epochs, and parity refer to identical files. The Phase 6 extraction used a different batch shape, and the largest observed full-precision logit difference was {max(x['phase6_max_logit_difference'] for x in verify['checks']):.5f} with complete argmax agreement.

Maximum softmax uncertainty is one minus top probability. Entropy uses the predictive class probabilities. Energy is negative log-sum-exp at temperature 1, averaged over member energies for the ensemble. Mahalanobis distance uses the nearest nominal-class centroid and a shared Ledoit–Wolf shrinkage covariance estimated on within-class fit residuals. The diagonal alternative regularizes the per-feature residual variance as 0.8 empirical variance plus 0.2. The nearest-neighbor signal is mean standardized Euclidean distance to five fit images. Feature distances are averaged across member-specific fits in the ensemble. Ensemble disagreement is mean KL from each predictive vector to the mean vector.

{md(['Classifier','Score','Real error AUROC','Real error AP','Real error AURC','Base-render error AUROC','Base-render vs. real AUROC'],[
(model,k,dec(v['signal']['all'][k]['auroc']),dec(v['signal']['all'][k]['ap']),dec(v['signal']['all'][k]['aurc']),
 dec(v['simulation'][k]['auroc']),dec(v['domain'][k]['auroc'])) for model,v in M['models'].items() for k in SIGNALS if k!='stability'])}

Real error detection uses the 600 nominally labeled real development images. Render error detection uses the 107 original simulator renders and nominal simulation commands. Domain discrimination compares those 107 renders with the 600 real images and treats unfamiliarity as higher score. AUROC below 0.5 can indicate reverse ordering. The apparent domain signal depends on domain mixture and real/simulation composition, and the feature reference already includes official synthetic training images. Discriminating selected simulation renders from real images does not establish an ability to detect unreliable predictions on newly acquired real runs. Ensemble MSP ranked real errors better than every standalone ensemble feature distance.
''')

def intervention_table(model,domain):
    return [(key.rsplit('/',1)[1],v['n'],pct(v['flip']),f"{v['js']:.5f}",
         f"{100*v['confidence_delta']:+.2f}",f"{v['disagreement_delta']:+.5f}",
         pct(v['baseline_wrong']),pct(v['transformed_wrong']))
        for key,v in M['interventions'].items() if key.startswith(f'{model}/{domain}/')]
intervention_head=['Intervention','Pairs','Flips','Mean JS (nats)','Confidence Δ (pp)','Mean disagreement Δ (nats)','Base error','View error']
report('INTERVENTION_STABILITY',f'''
# Intervention stability

The genuine simulator comparisons pair exactly 107 world geometry states by mesh identity across base, held palette and zoom. Palette preserves the projection. Zoom preserves the world mesh and changes its apparent scale in the image. Nominal command labels are fixed across matched views. All comparisons keep bake and trajectory metadata.

{md(intervention_head,intervention_table('seed42','simulation')+intervention_table('ensemble','simulation'))}

The first two rows use seed 42 and the last two use the ensemble. The real-image tests below use the ensemble. Each evaluation image was perturbed by brightness factors 0.95 and 1.05, contrast factors 0.95 and 1.05 about its channel mean, and one seeded independent Gaussian noise view with σ = 2 gray levels on the 8-bit scale. Arrays were rounded and clipped to the display range. Pixel coordinates, spatial scale and field of view were preserved. These are plausible mild label-preserving camera approximations. Clipping and noise can alter subtle boundaries in already marginal images. The perturbations do not test view-angle shifts, physical camera changes or genuine relabeling.

{md(intervention_head,intervention_table('ensemble','real'))}

Instability is mean Jensen–Shannon divergence from the base probability vector over the applicable transformed views. Ensemble disagreement is mean member-to-ensemble KL, so it is measured separately from view instability. Real-image error detection uses base errors and frozen evaluation images. Simulation error detection uses base errors and matched simulator interventions. Reported single-seed disagreement changes use the common three-member disagreement diagnostic. Score ranges across these two protocols are distinct.

{md(['Classifier','Domain','Confidence AUROC','Stability AUROC','Confidence AURC','Stability AURC'],[
(model,domain,dec(scores['msp']['auroc']),dec(scores['stability']['auroc']),
dec(scores['msp']['aurc']),dec(scores['stability']['aurc']))
for model,v in M['models'].items() for domain,scores in
[('real',v['signal']['all']),('base simulation',v['simulation'])]])}

Simulation interventions gave more flips than the mild real approximations. Base-render error prediction by stability was stronger than confidence on the simulation slice. On the real images, ensemble confidence was stronger than stability. These tests measure model sensitivity under specified views alongside nominal target agreement. Geometry validation and real shift discrimination remain separate from this comparison.
''')

report('COMBINED_RELIABILITY',f'''
# Combined reliability

All candidates were fit to nominal multiclass error using only the existing 300 calibration images. We used five fixed folds stratified by nominal label and pattern. Standardization and logistic fitting were within each training fold, with L2 regularization and C = 1. We compared four confidence-containing candidate sets, a feature-only comparator, and an equal-weight standardized sum. Candidate selection among the four learned combinations used out-of-fold AURC. The winner for the ensemble was **{win.replace('_',' ')}**. The winner was refit once on all calibration images. All candidates are shown for transparency. The provisional 600-image cohort was used for comparison only.

{md(['Model','Score','Calibration OOF AURC','Eval. error AUROC','Eval. error AP','Eval. error AURC'],[
(model,k,dec(fit['oof']['aurc']),*[dec(v['signal']['all'][k][x]) for x in ('auroc','ap','aurc')])
 for model,v in M['models'].items() for k,fit in v['cv'].items()])}

{md(['Model','Strong individual comparison','Eval. AUROC','Eval. AP','Eval. AURC'],[
(model,k,*[dec(v['signal']['all'][k][x]) for x in ('auroc','ap','aurc')])
for model,v in M['models'].items() for k in ('msp','ensemble_disagreement','stability')])}

The fixed seed-42 combined score improved AP relative to the disagreement score, but slightly worsened AURC. For the ensemble, ordinary confidence slightly outperformed the selected combination on nominal multiclass error AUROC, AP and AURC. The calibration-selected ensemble combination omits distribution distance. At 80% matched retrospective coverage it avoided one extra binary error among 480 acted images. At the 80% calibration target both policies made nine acted binary errors. These small differences do not establish an incremental contribution. The fitted weights and fold metrics are in the JSON. The binned reliability diagram shows error fractions against the predicted risk proxy and includes small bins for transparency.

[Error reliability diagram](figures/error_reliability.png) · [Per-image combination scores](results/per_image_combined.csv)
''')

p_rows=[]
for q in TARGETS:
    for k,u in P[str(q)].items():
        p_rows.append([pct(q),k,*[pct(u[z]) for z in ('coverage','binary_risk','subclass_risk','fa','good_flag','good_not_accepted')]])
r80=P['0.8']
report('SELECTIVE_POLICY_COMPARISON',f'''
# Selective policy comparison

Policies accept Good, flag a defect, or refer. For ranked policies, score thresholds are quantiles fitted on calibration. The ensemble provides the class decisions for all policies except the fixed seed-42 confidence comparison. Asymmetric decisions use separate Good probability thresholds for acceptance and flagging. The grid first meets the calibration coverage target with the minimum qualifying accepted-or-flagged count, then minimizes the specified false-acceptance and Good-flag cost. Defect subtype is assigned by the larger Under or Over probability when flagged. Targets are fixed at 50%, 70%, 80%, 90% and 95%. The ensemble no-referral baseline has 100% coverage and {pct(P['no_referral']['binary_risk'])} binary error.

{md(['Cal. target','Policy','Eval. coverage','Acted binary risk','Acted 3-class risk','Defects accepted','Good flagged','Good flagged or referred'],p_rows)}

Defects accepted divides by all 400 nominal defect images. Good flagged and Good flagged or referred divide by all 200 nominal Good images. Referral is one minus coverage. The class-specific coverage at the 80% calibration target follows. Coverage by class, pattern and referral are retained for every target in the JSON.

{md(['Policy','Good coverage','Under coverage','Over coverage','Referral'],[
(k,*[pct(v['class_coverage'][c]) for c in ('good','under','over')],pct(v['referral'])) for k,v in r80.items()])}

## Retrospective matched coverage diagnostic

These ranks enforce the same acted count in evaluation and use no evaluation labels to construct the rank. They describe comparative curves, distinct from calibration-locked operating thresholds.

{md(['Matched coverage','Single confidence','Ensemble confidence','Distribution','Stability','Combined','Equal weight'],[
(pct(q),*[pct(E[str(q)][v]['binary_risk']) for v in
('confidence','ensemble_confidence','distribution','stability','combined','equal_weight')]) for q in TARGETS])}

At 80% matched coverage the combined-minus-ensemble binary risk difference was {100*(E['0.8']['combined']['binary_risk']-E['0.8']['ensemble_confidence']['binary_risk']):+.2f} percentage points. A 500-draw paired image bootstrap within pattern and nominal class gave a 95% descriptive interval of {100*M['bootstrap80_matched_combined_minus_ensemble'][0]:+.2f} to {100*M['bootstrap80_matched_combined_minus_ensemble'][1]:+.2f} points. It conditions on locked score fits and does not capture run clustering, calibration variability or independent deployment.

## Hypothetical cost sensitivity

Loss uses a hypothetical weight times the fraction of defects accepted plus the fraction of Good flagged. Referral has no monetary interpretation here. Different referral workloads are shown as achieved coverage. The table gives the asymmetric policy refit at the 80% calibration target for each weight. All costs and target settings are in the JSON.

{md(['Defect cost weight','Coverage','Binary risk','Defects accepted','Good flagged'],[
(c,*[pct(M['costs']['0.8'][str(c)][k]) for k in ('coverage','binary_risk','fa','good_flag')]) for c in COSTS])}

Zero observed defects accepted for an asymmetric setting is a count in this provisional nominally labeled cohort. It gives no assurance of operating safety. The asymmetric policy increases Good flags and changes which class is referred.

[Risk–coverage curves](figures/risk_coverage.png) · [Calibration-locked operating points](figures/policy_operating_points.png)
''')

report('PATTERN_RELIABILITY',f'''
# Pattern reliability

Each pattern has 150 calibration and 300 evaluation images. Observed label mechanisms and independent run assignments remain unverified. Full-coverage three-class ensemble accuracy was {pct(ensemble['base_metrics']['line']['accuracy'])} for line and {pct(ensemble['base_metrics']['infill']['accuracy'])} for infill. The same direction holds for seed 42. Lower accuracy and preferential referral can both contribute to an operating gap.

{md(['Model','Pattern','Score','Error AUROC','Error AP','AURC'],[
(model,k,s,*[dec(v['signal'][k][s][j]) for j in ('auroc','ap','aurc')])
for model,v in M['models'].items() for k in ('line','infill') for s in
('msp','stability','knn5',v['winner'])])}

{md(['Calibration target','Policy','Threshold fit','Line coverage','Line binary risk','Infill coverage','Infill binary risk'],[
(pct(q),k,source,*[pct(v['by_pattern'][pattern][e]) for pattern in ('line','infill') for e in ('coverage','risk')])
for q in TARGETS for k in ('ensemble_confidence','combined') for source,v in
[('pooled',P[str(q)][k]),('per pattern',M['patterns'][str(q)][k])]])}

For the 80% retrospective within-pattern match, ensemble confidence gives {pct(E['0.8']['ensemble_confidence']['within_pattern_matched']['line'])} binary risk on line and {pct(E['0.8']['ensemble_confidence']['within_pattern_matched']['infill'])} on infill. The selected combination gives {pct(E['0.8']['combined']['within_pattern_matched']['line'])} and {pct(E['0.8']['combined']['within_pattern_matched']['infill'])}. Conditioning means separate calibration quantiles rather than retraining. It redistributes the referral workload and did not establish a robust gain. Line has only six three-class ensemble errors at full coverage, so subgroup error ranking metrics are unstable. The dataset supplies pattern labels, and a deployment would require the print program synchronized to frame timestamps. These subgroup diagnostics do not establish that the tested uncertainty signals explain the underlying pattern performance gap.
''')

checks=[]
for task,base,prefix in [('classification error','research_phase6/annotations','reviewer'),
                         ('geometry','research_pilots/annotations','independent')]:
    for reviewer in ('A','B'):
        path=root/base/f'{prefix}_{reviewer}.csv'
        contents=table(path)
        completed=sum(any(str(x).strip() for k,x in v.items() if k!='blind_id') for v in contents)
        checks.append(dict(task=task,reviewer=reviewer,n=len(contents),completed=completed))
assert [v['n'] for v in checks]==[120,120,48,48]
(R/'results/review_status.json').write_text(json.dumps(checks,indent=2))
report('HUMAN_VALIDATION_STATUS',f'''
# Human validation and real acquisition status

{md(['Packet','Reviewer','Cases','Cases with responses'],[
(v['task'],v['reviewer'],v['n'],v['completed']) for v in checks])}

The existing separate packets remain blinded and unanswered. No labels were invented. Agreement, nominal-versus-observed deposition comparisons, and error associations with ambiguity, overlap and visibility remain pending. On receipt, keep responses locked and score agreement before adjudication. Compare nominal, reviewer-observed and indeterminate cases explicitly. The 120-image sample is enriched for error and disagreement. Analyze by sampling stratum and pattern. Population estimates require known inclusion probabilities or an independent probability sample.

The existing acquisition protocol and author draft were reviewed. No workspace record establishes printer access, synchronized imaging, process log export or reviewer availability. Institutional feasibility is unconfirmed. The author request remains unsent.

## Proposed variability pilot

- Confirm printer access, synchronized imaging and process log export with the facility. Record a shared trigger or clock and verify timestamp drift before the first run. Keep raw frames, commands, scale calibration, and session, run and frame IDs. Record optical and acquisition settings and any changes.
- Plan three separate sessions with four independent prints per session as a starting design. Include two line and two infill runs per session, with steady segments and both command change directions where feasible. Randomize acquisition order within session to avoid a systematic order-by-pattern effect. Record failure, occlusion and missing views. The scope is a variability and protocol pilot.
- Store nominal commands, geometry measurement eligibility, and blinded observed deposition in separate records. Use both reviewers where feasible and preserve disagreement and indeterminate observations. Preserve time away from command changes for transition analysis.
- Estimate variation by run and session for error, paired referral gain, class coverage and annotation agreement. Use this pilot to set the final number of runs and a meaningful gain margin. Preassign all crops, frames and augmentations by parent run. Reserve whole runs for calibration and final evaluation. Use subsequent whole new sessions for validation when possible. Keep all pilot data designated exploratory, including any dry-run holdout.
- Keep the public official test reserved. The existing Phase 5 and Phase 6 real cohorts remain exploratory. No pilot sessions have been scheduled or acquired within Phase 7.
''')
report('FINAL_EXPLORATORY_DECISION',f'''
# Final exploratory decision

**Retain the conventional three-model ensemble with ordinary confidence referral as the reference for independent real validation.** Calibration chose {win.replace('_',' ')} for the ensemble. Its evaluation AURC was {ensemble['signal']['all'][win]['aurc']:.5f}, compared with {ensemble['signal']['all']['msp']['aurc']:.5f} for ordinary ensemble confidence. Both committed nine binary errors at the 80% calibration target. Matching evaluation coverage retrospectively at 80% differed by one decision. The paired descriptive interval spans zero. No reproducible advantage for a combined score has been established.

Feature distributions offer an auditable comparison, but their standalone ranking was weaker than ensemble confidence on nominal real errors. Mild route-preserving image changes and matched simulation interventions probe different sensitivities. Simulator stability is useful for diagnosing render dependence. The tested real approximation stability signal did not justify adding inference costs to the reference policy.

The strongest study design is independent whole-run evaluation, with matched coverage and reviewer-observed labels alongside command labels. Preserve the Phase 5 specificity and replication findings and the Phase 6 confidence study as comparative evidence. Lock the operating range, margin of practical improvement, and disaggregated analysis before collecting a confirmatory cohort. Prior literature establishes uncertainty-aware bioprinting precedent. This is an exploratory reference choice without a final novelty claim.
''')
report('EXECUTIVE_SUMMARY_FOR_CHATGPT',f'''
# Phase 7 executive summary

All 3,600 archived Phase 4 predictions reproduced using the original B06 checkpoints. The frozen analysis compares fixed seed 42 and the three-seed ensemble without retraining. Ensemble confidence outperformed standalone feature and real-perturbation scores on error detection. The calibration-selected combination, confidence plus stability, tied ensemble confidence on acted binary error at the 80% calibration target. At 80% matched evaluation coverage it differed by one error among 480 decisions, with a paired image-level interval spanning zero. Model and policy selection used calibration only.

Simulation palette and zoom induced substantially more flips than mild real image perturbations. The visual stability score predicted nominal errors well on the held renders and did not improve the real ensemble baseline. The line/infill gap persisted. Both blinded packets are blank and institutional access unconfirmed. Retain ordinary ensemble confidence as the independent validation reference. Official test remains reserved. Conduct a separate run-level, observed-deposition study before claiming added method value or novelty.
''')
entries=[('Distribution familiarity','DISTRIBUTION_FAMILIARITY'),('Intervention stability','INTERVENTION_STABILITY'),
         ('Combined reliability','COMBINED_RELIABILITY'),('Selective policies','SELECTIVE_POLICY_COMPARISON'),
         ('Pattern reliability','PATTERN_RELIABILITY'),('Human review and acquisition','HUMAN_VALIDATION_STATUS'),
         ('Exploratory decision','FINAL_EXPLORATORY_DECISION'),('Executive handoff','EXECUTIVE_SUMMARY_FOR_CHATGPT')]
links='\n'.join(f'- [{title}]({file}.md)' for title,file in entries)
report('MASTER_PHASE7_REPORT',f'''
# Master Phase 7 report

Phase 7 found no established improvement over ordinary ensemble confidence referral. The three ResNet18 checkpoints were restored without training. Phase 7 verified 1,200 archived predictions per checkpoint and recorded SHA-256 identities. GPU-enabled extraction and inference took {verify['wall_seconds']:.2f} seconds of pipeline wall time. Feature statistics used only the 6,000 archived fit images. The 300-image calibration and 600-image provisional development cohorts remained separate. The official test remained reserved.

The {len(archive)} archived reports trace the dataset and provenance limits, simulator verification, architecture and auxiliary trials, long-budget checkpoint replication, Phase 5 specificity controls, and Phase 6 referral findings. Phase 7 leaves earlier artifacts intact. It adds feature-space familiarity, matched intervention stability, calibration-only score comparisons, and the remaining independent acquisition design.

Ordinary ensemble confidence reached {pct(r80['ensemble_confidence']['coverage'])} evaluation coverage at the 80% calibration target with {pct(r80['ensemble_confidence']['binary_risk'])} binary risk among acted images. The selected combination reached {pct(r80['combined']['coverage'])} and {pct(r80['combined']['binary_risk'])}. Both used nominal labels. Counts, fits, grouped risk and curves are archived. Known run provenance and human-observed outcomes remain missing.

{links}

[Progress](PHASE7_PROGRESS.md) · [Protocol](configs/protocol.json) · [Reproduction](scripts/REPRODUCE.md)
''')
print('Phase 7 reports and human-review status written')
