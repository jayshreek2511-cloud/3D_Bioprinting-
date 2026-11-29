"""Create Phase 5 reports from verified results."""
import csv,json,statistics
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
D=R/'results'
P=R/'reports'
S=json.loads((D/'summary.json').read_text())
A=S['replication']
arms=S['arms']
C=S['contrasts']
Z=S['geometry']
risk=json.loads((D/'risk_results.json').read_text())
j=json.loads((D/'independent_summary.json').read_text())
mask=json.loads((D/'new_mask_evaluation.json').read_text())
def read(p):return json.loads(p.read_text())
def f(x):return '—' if x is None else f'{x:.3f}'
def score(arm,cohort='evaluation',metric='macro_f1'):
    v=arms[arm]['scores'].get(cohort,{}).get(metric)
    return '—' if v is None else f(v['mean'])
def val(arm,cohort='evaluation',metric='macro_f1'):
    return arms[arm]['scores'][cohort][metric]['mean']
def pretty(q):
    return f(q['mean'])+' ± '+f(q['sd'])
def effect(q):
    return f"{q['mean']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}], {q['positive']}/{q['n']} positive"
def tab(head,rs):
    return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join('---' for i in head)+' |',
        *['| '+' | '.join(str(x) for x in r)+' |' for r in rs]])
def put(name,txt):
    (P/f'{name}.md').write_text(txt.strip()+'\n',encoding='utf-8')
def plot(name):
    return f'[Figure](../figures/{name})'
arows=[]
for name in ('old','new'):
 for k in ('real','real_dhash_excluded','real_line','real_infill','trajectory_base','palette_held_palette'):
    if k not in A[name]:continue
    m=A[name][k]
    arows.append((name,k,pretty(m['base']),pretty(m['geometry']),effect(m['delta'])))
sel_old=A['old']['real']['delta']
sel_new=A['new']['real']['delta']
put('REPLICATION_AND_STABILITY',"""
# Replication and statistical stability

Seeds 42–44 replay exactly, including the original real score and sampler SHA-256. Five new paired seeds (45–49) use the same Phase 4 selected image IDs, batch draws, initial backbone and classification head, ImageNet normalization, Adam schedule, 150 updates and held-trajectory checkpoint selection. The training trace stores all 32 image IDs for each update. Arm initial-state and draw hashes match within each seed. Each run processes 4,800 classification views. The replay writes only under Phase 5.

"""+tab(['Seed block','Cohort','Categorical mean ± SD','Width mean ± SD','Paired difference [95% t interval]'],arows)+f"""

The near-duplicate sensitivity uses the frozen radius ≤3 dHash screen from Phase 3 on the same real development cohort. It is a fixed-checkpoint subset check. File hashes do not prove independence of different frames. Intervals are paired training-seed intervals conditional on a fixed image cohort.

Across the five new seeds, the width-minus-baseline mean real shift was {sel_new['mean']:+.3f}. The leave-one-seed-out means were {', '.join(f'{x:+.3f}' for x in A['new']['leave_one_seed_out_mean'])}. Baseline F1 and paired lift had a descriptive correlation of {A['new']['baseline_vs_delta_correlation']:.3f}. Change scores share the baseline algebraically, so this statistic cannot identify a causal seed effect. The former lift was sensitive to a weak categorical seed, and the new seed block did not reproduce a stable advantage.

New-seed mean shifts were {A['new']['error_delta']['defective_to_good']['mean']:+.3f} defective→Good, {A['new']['error_delta']['good_to_over']['mean']:+.3f} Good→Over and {A['new']['good_to_under_delta']['mean']:+.3f} Good→Under. Held trajectory width MAE was {pretty(A['new']['width_mae'])} grid pixels. Per-class precision and recall, logits, confusion counts and exact exposure histories are retained per seed. {plot('replication_learning_curves.png')}
""")
def armrow(arm):
    return (arm,pretty(arms[arm]['scores']['evaluation']['macro_f1']),score(arm,'new_base'),
            score(arm,'new_held_palette'),score(arm,'new_zoom'),score(arm,metric='defective_to_good'),
            score(arm,metric='good_rejection'),f(arms[arm]['target_exposures']['mean']))
columns=['Arm','New real F1 ± SD','New path F1','Palette F1','Zoom F1','False acceptance','False rejection','Auxiliary exposures']
put('GEOMETRY_SPECIFICITY_CONTROLS',"""
# Geometry specificity controls

B01 categorical, B02 correct legacy width, B03 global shuffle, B04 class/pattern shuffle, B05 class-conditional mean, B06 constant mean, B07 emitter-scale proxy, and B08 detached-head width used a common initialized ResNet18 and auxiliary architecture. Exact image-sequence and initialization hashes match across all eight arms within each of five seeds. Each run uses 150 updates, 32 images per update, and an auxiliary weight of 0.1. The classifier and backbone receive the same exposures. Geometry-target edits occur at the state level. Random shuffles are fixed across optimizer seeds, and all statistics and targets are from fit geometries. Emitter scale is matched to training width mean and variance. Width eligibility is identical across applicable arms.

"""+tab(columns,[armrow(f'B0{i}') for i in range(1,9)])+f"""

On the new frozen real evaluation images, correct width minus categorical was {effect(C['B01→B02']['evaluation'])}. Correct width minus global shuffle was {effect(C['B03→B02']['evaluation'])}; minus class/pattern shuffle was {effect(C['B04→B02']['evaluation'])}; and minus class means was {effect(C['B05→B02']['evaluation'])}. These are conditional training-seed intervals. The correct-target arm does not establish a robust specificity advantage. B08 tests head fitting without geometry gradients into the backbone. Its paired categorical difference was {effect(C['B01→B08']['evaluation'])}. Inspect the per-run weighted shared-layer gradient norms and measured auxiliary exposure counts for objective differences.
""".replace('; minus',' and minus'))
put('GEOMETRY_TARGET_VALIDATION',f"""
# Geometry target validation

Projected liquid masks were read on the original 80 × 80 ray grid. For both phases, the harmonized procedure estimates a principal downstream direction, rejects insufficient or weakly elongated masks, and measures contiguous perpendicular spans at 16–21, 22–27 and 28–33 grid pixels from the approximate nozzle center. A station requires at least four valid contiguous slices. Compute median width and within-station spread over eligible spans. Infill receives no line width. The harmonized common gate has {Z['n']} listed fit/held cases. Among {Z['paired_optical']} cases with both optical and projected eligible measurements, median absolute width difference was {f(Z['optical_median_absolute_difference'])} grid pixels.

Blender projection used the 32-point mesh ring at local z −1.033 and radius 0.607, corresponding to the front bore opening. The evaluated tracking camera projected it to 15.05 grid pixels with the base focal length and 17.31 under +15% magnification. This geometric reference is in the same image coordinates as the width measurements. Actual real calibration is unavailable. Among {Z['zoom_pairs']} paired held geometries with eligible base and zoom widths, median width increased {Z['scale_change_median']*100:.1f}%, while median absolute relative change of width/bore was {Z['ratio_abs_change_median']*100:.1f}%. Local sampling can still change under magnification and a visible edge need not coincide with a projected boundary.

C01 uses legacy /30 on common eligible cases, C02 uses harmonized width standardized on fit states, C03 divides by projected bore, C04 supervises eligible stations, and C05 adds width variation. They share the same model, draws and three optimizer seeds. Most fit scenes retain a fixed camera, so dividing by bore there is also a constant rescaling. The magnification check demonstrates the measurement property on held geometry. Differences in scale, station selection and optimization remain relevant to training.
"""+'\n'+tab(columns,[armrow(f'C0{i}') for i in range(1,6)]))
dletters=['D01','D02','D03','D04','D05','D06','D07','D08','D08control','D05weighted']
put('COMPLEMENTARY_DATA_SOURCES',"""
# Complementary synthetic sources

D01 real, D02 real + official, D03 real + generated, D04 same with width, D05 real + both synthetic sources, D06 same with width, D07 official pretraining then real, and D08 generated width pretraining then real. D08control substitutes categorical generated pretraining. D05weighted applies the ordinary categorical objective with defective classes weighted 1.6 versus Good 1.0. Each source pool has 192 eligible images; generated images use unique geometry/base views. The paired alternatives have identical sample IDs, draws and initial weights, with 150 total updates. Source and class/pattern slots are predetermined. D05–D06 hold the 12 real, 10 official and 10 generated slots per batch. Models with absent sources fill a larger share of the batch from available sources, which changes exposure. Sequential arms switch at update 76 and reset Adam.

"""+tab(columns,[armrow(x) for x in dletters])+f"""

D06 minus D05 on the new real evaluation cohort was {effect(C['D05→D06']['evaluation'])}. D04 minus D03 was {effect(C['D03→D04']['evaluation'])}; D08 minus its generated-first classification-only control was {effect(C['D08control→D08']['evaluation'])}. The D05–D06 comparison directly tests incremental supervision beyond inclusion of official synthetic data. It does not imply real printing-run generalization. Draw counts and unique images are stored separately.
""".replace('; D08',' and D08'))
erows=[]
for size in ('96','192','768'):
 group=S['efficiency'][size]
 for name in ('EFF02','EFF05','EFF06'):
    r=group[name]
    erows.append((size,name,pretty(r['f1']),f(r['line']['mean']),f(r['infill']['mean']),
                  '/'.join(f(v['mean']) for v in r['recall']),f(r['fa']['mean']),f(r['fr']['mean']),
                  f(r['cost']['mean']),f(r['within_subset_optimizer_range'])))
evidence=[]
for size in ('96','192','768'):
 g=S['efficiency'][size]
 evidence.append((size,effect(g['delta']),', '.join(f"{v['mean']:+.3f}" for v in g['delta_by_subset'].values())))
put('DATA_EFFICIENCY',"""
# Data-efficiency screen

Nested stratified pools of 48, 96, 192, 384, 768 and 1,536 distinct real images are recorded. The evaluated budgets are 96, 192 and 768. Each crosses three frozen subset-selection seeds with two paired optimizer seeds. EFF02 is real plus official synthetic, EFF05 adds generated categorical data alongside official synthetic, and EFF06 adds valid generated width supervision to EFF05. Each 150-update condition keeps the same eligible real pool at its size. EFF05/EFF06 draw hashes match exactly. EFF02 uses a larger real share because it has two sources. Repeated exposures are not counted as independent images.

"""+tab(['Real pool','Arm','Macro F1 ± SD','Line F1','Infill F1','Good/Under/Over recall','False acceptance',
          'False rejection','Seconds','Mean within-subset seed range'],erows)+"""

The seed-range column summarizes optimizer variability within each subset. The next table separates the subset means of the paired contrast from between-run variation. Subsets come from the same real training pool and share images with one another. The descriptive mixed-seed t interval does not estimate between-run variation.

"""+tab(['Budget','Width minus matched categorical [descriptive interval]','Paired mean within each subset seed'],evidence)+"""

The additional 48, 384 and 1,536 budgets remain frozen but untrained in this screen. Establishing label efficiency requires a consistent benefit at multiple budgets and sufficient run-level replication. The provisional numbers are suitable for choosing a later study design. """+plot('data_efficiency.png'))
put('PATTERN_SPECIFIC_GEOMETRY',"""
# Pattern-specific geometry

F01 categorical, F02 width, F03 infill coverage, F04 combined width/coverage, F05 specialist classifiers, F06 specialist classifiers plus geometry, F07 shared classifier and pattern-specific auxiliary heads. Three paired optimizer seeds use identical images, draws and updates. F05 and F06 consume known printing pattern at inference. F07 needs pattern during training only. Pattern labels come from the official folders and authored simulator; real deployment would need verified print-program availability or a validated pattern predictor.

"""+tab(columns,[armrow(f'F0{i}') for i in range(1,8)])+'\n'+tab(
 ['Arm','Real line F1','Real infill F1'],
 [(f'F0{i}',score(f'F0{i}','evaluation_line'),score(f'F0{i}','evaluation_infill')) for i in range(1,8)])+"""

The only infill target is projected local coverage. It does not carry pass age and can be nonmonotone in emitter scale. Width eligibility follows the independent line checks. The three seed differences and corresponding error tradeoffs are descriptive. Added experimental heads remain exploratory.
""")
vrows=[]
for name in ['G01','G02','G03','G04','G05']:
    g={k:r for k,r in mask.items() if k.startswith(name+'_')}
    vrows.append((name,score(name),score(name,'new_base'),f(np.mean([v['iou_projected'] for v in g.values()])) if g else '—',
                 f(np.mean([v['iou_visible'] for v in g.values()])) if g else '—',
                 f(np.mean([v['foreground'] for v in g.values()])) if g else '—'))
put('VISIBILITY_SUPERVISION',f"""
# Visibility-aware supervision

G01 categorical, G02 projected mask, G03 optical Cryptomatte, G04 geometry-shuffled projected mask and G05 width were compared on identical image draws. G02/G03/G04 share the same 10 base-view fit states with matched projected and validated optical masks. G05 uses the width-eligible subset of that optical set. This restriction preserves valid line measurements while reducing available targets. Mask objectives use equal BCE and soft Dice at 0.1 auxiliary weight. The shuffled targets permute training geometry IDs. No real mask enters training.

The new held simulation adds {j['visibility_accepted']} validated optical targets without increasing fit-label count. The independent optical check compares each trained mask head with both targets on those same held base frames.

"""+tab(['Arm','New real F1','New path F1','New projected IoU','New optical IoU','Predicted foreground'],vrows)+"""

Sparse masks and low IoU limit mechanistic claims. Classification changes do not demonstrate optical segmentation as the cause. These are simulated labels and comparisons. Real segmentation accuracy remains unmeasured.
""")
terms=['B01','B02','D05','D06','D05weighted']
rrows=[]
for name in terms:
 units=[r for r in risk if r['code']==name]
 for n,targ in enumerate((.05,.10,.20)):
    rrows.append((name,targ,f(np.mean([r['fr_targets'][n]['calibration']['false_rejection'] for r in units])),
                  f(np.mean([r['fr_targets'][n]['evaluation']['false_rejection'] for r in units])),
                  f(np.mean([r['fr_targets'][n]['evaluation']['false_acceptance'] for r in units])),
                  f(np.mean([r['auc'] for r in units])),f(np.mean([r['ap'] for r in units]))))
rindex={(r['code'],r['seed']):r for r in risk}
matched=[]
for a,b in [('B01','B02'),('D05','D06'),('D05weighted','D06')]:
 for n,targ in enumerate((.05,.1,.2)):
    pairs=[]
    for s in (42,43,44,45,46):
        x,y=(rindex[k,s]['fr_targets'][n]['evaluation'] for k in (a,b))
        if abs(x['false_rejection']-y['false_rejection'])<=.03:
            pairs.append(y['false_acceptance']-x['false_acceptance'])
    matched.append((a+'→'+b,targ,len(pairs),f(float(np.mean(pairs))) if pairs else '—'))
put('RISK_AWARE_EVALUATION',"""
# Risk-aware evaluation

Calibration and evaluation use 300 and 600 real images respectively, drawn from the official train folder outside the entire Phase 3 7,200-image fit/development assignment. They are mutually disjoint by ID and selected file/pixel hash. Each is balanced across pattern and label. The 150-update checkpoint rule is fixed, and these evaluation images do not select heads or epochs. Printing-run independence remains unknown.

Good acceptance uses its softmax score and a threshold frozen on the calibration set. False acceptance is the fraction of defective examples accepted as Good, and false rejection is the fraction of Good examples rejected. Good→Over and Good→Under remain separate multiclass diagnostics. Calibration quantiles target false rejection of 5%, 10% and 20%. Evaluation deviations are shown explicitly. A parallel calibration calculation targets defect recall of 80%, 90% and 95%. Relative false-acceptance costs 1, 2, 5 and 10 choose the minimum weighted sum of the two calibration error rates, then transfer that threshold to evaluation. The apparent reference false-rejection transfer curve is an operating-point calibration plot, and does not claim softmax probability calibration.

"""+tab(['Arm','FR target','Calibration FR','Evaluation FR','Evaluation false acceptance','ROC AUC','Defective AP'],rrows)+"""

For the paired diagnostic below, keep same-seed arms only if achieved evaluation false rejection differs by at most three percentage points. This is a comparability check applied after thresholds were frozen. It does not tune thresholds or constitute an exact operating-point match. The last comparison tests a standard categorical model with defective class weighting and a separate calibrated threshold.

"""+tab(['Pair','FR target','Comparable seed pairs','Mean candidate−control false acceptance'],matched)+
'\n\n'+plot('risk_operating_curves.png')+' · '+plot('cost_operating_curves.png'))
put('UNCERTAINTY_CALIBRATION',f"""
# Uncertainty and calibration

The probability-calibration extension was conditional on sufficient geometry replication. The gate required a positive five-seed real mean, at least four positive new pairs, and a positive correct-target difference against the global shuffle, class/pattern shuffle and class mean controls. The result was **{'pass' if S['calibration_gate_passed'] else 'fail'}**. Exact new-seed replication had {sel_new['positive']} positive pairs out of five.

Decision-threshold calibration is complete under H. Probability calibration, MC dropout and selective-prediction comparison remain postponed because the stability/specificity gate did not establish a dependable candidate. No probability calibration guarantees or real-run uncertainty claims follow from the provisional cohorts.
""")
put('INDEPENDENT_VALIDATION',f"""
# Independent simulation validation

Four newly authored routes include a different straight line orientation, an arc, and parallel tracks with altered spacing and orientation. They use fresh bakes with constant and rising/falling step conditions. The frozen primary held simulation has **{j['images']} renders, {j['geometry']} unique geometry hashes and {j['bakes']} bakes**. No exact mesh identity matched Phase 3 or Phase 4. Base, held palette and +15% focal-length interventions reuse verified world geometry. Palette preserves the ray buffer whereas zoom changes its image projection. Geometry/image conditions are tracked separately. The snapshot was frozen before the new confirmation. The parallel-wide falling-step bake completed after the snapshot and is excluded in full. It had no exposure to fitting. The 19 included bakes keep their sampling groups together.

The existing 48-case reviewer sheets were checked and are blank. No human labels were added. Run IDs were not recovered. The detailed institutional acquisition and grouped protocol and the unsent author draft are attached. No official-test results were opened for selection.

[New trajectory montage](../figures/independent_paths.jpg) · [Real acquisition protocol](REAL_ACQUISITION_PROTOCOL.md) · [Author request for review](AUTHOR_DATA_REQUEST_DRAFT.md)
""")
put('METHODOLOGY_DECISION',f"""
# Candidate methodology decision

**Do not advance privileged width supervision as the primary research contribution under the tested protocol.** Retain simulation-derived geometry as a verifiable measurement tool and a conditional research hypothesis.

| Decision criterion | Evidence |
|---|---|
| Stable real improvement across new seeds | Mean {sel_new['mean']:+.3f}, {sel_new['positive']}/5 positive. The previous three-seed lift did not reproduce. |
| Correct image-specific geometry beats alternative targets | Correct width vs shuffled {C['B03→B02']['evaluation']['mean']:+.3f}, vs class/pattern shuffle {C['B04→B02']['evaluation']['mean']:+.3f} and vs conditional mean {C['B05→B02']['evaluation']['mean']:+.3f}. The controls leave no robust specificity advantage. |
| Added benefit beyond official synthetic | D06 minus D05 {effect(C['D05→D06']['evaluation'])}. The geometry addition is not a stable improvement. |
| Data efficiency | Matched width increments by budget: {', '.join(f'{k} images {v["delta"]["mean"]:+.3f}' for k,v in S['efficiency'].items())}. No robust replacement of larger real training pools was established. |
| Risk benefit at matched false rejection | Compare achieved matched points, including categorical class weighting. Rejection and acceptance trade off. No consistent risk advantage has been established. |
| Robustness beyond a single path and palette | New bake geometry and magnification controlled measurements are valid. The multi-route and palette comparisons show cohort dependence. Better synthetic geometry measurement does not by itself establish real classifier benefit. |
| Calibrated selective prediction | Conditional experiment postponed. The stability/specificity gate failed. |

Pattern-specific coverage remains an exploratory alternative. Its validation requires run-matched real labels and a study that distinguishes geometry and print pattern from commanded class. Keep ordinary pretrained classification with official-synthetic augmentation as the reference. Priority is recovery or collection of independent real runs and genuine annotations, before enlarging the architecture or promoting a learning contribution.
""")
put('MASTER_PHASE5_REPORT',f"""
# Master Phase 5 report

Phase 5 ran {S['train_runs']} learning runs excluding smoke tests, with {S['model_wall_seconds']/3600:.2f} hours of summed timed run stages across overlapping jobs. The reference is pretrained ResNet18 at fixed exposures and matched initialization. The official test remains reserved and previous assets were preserved.

- **A and B.** Exact old-seed replay found the previous lift. Five new seeds gave width real macro F1 difference {effect(sel_new)}. Specificity controls used identical draws and initial states. Measured width failed to show a reliable advantage beyond the controls.
- **C and J.** Harmonized projected widths and explicit bore projection were tested on {Z['zoom_pairs']} zoom pairs. The bore ratio was far more stable than apparent pixel width. {j['bakes']} new bakes and four authored path families were held and sealed before confirmation.
- **D and E.** Correct geometry did not establish incremental real improvement beyond the fixed real and official synthetic pool. Multiple nested budget comparisons and exact exposure traces are retained.
- **F and G.** Pattern-specific heads and supervision, projected/visible/shuffled masks and scalar width were compared with a shared reference. New visible masks expand held validation. Sparse fit targets and real-label availability limit conclusions.
- **H and I.** Risk thresholds came from 300 calibration images separate from 600 evaluation images. The selective-probability experiment was postponed after the stability and specificity gate failed.
- **K and L.** Reviewers remain unfilled, the author request is unsent and the official test was untouched. The present evidence does not support a primary privileged-geometry classifier contribution.

## Output index

- [Replication](REPLICATION_AND_STABILITY.md), [specificity](GEOMETRY_SPECIFICITY_CONTROLS.md), [target validity](GEOMETRY_TARGET_VALIDATION.md)
- [Sources](COMPLEMENTARY_DATA_SOURCES.md), [data efficiency](DATA_EFFICIENCY.md), [pattern supervision](PATTERN_SPECIFIC_GEOMETRY.md)
- [Visibility](VISIBILITY_SUPERVISION.md), [risk](RISK_AWARE_EVALUATION.md), [calibration limits](UNCERTAINTY_CALIBRATION.md)
- [Independent simulation and human input](INDEPENDENT_VALIDATION.md), [decision](METHODOLOGY_DECISION.md), [executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)
- [Reproduction](../scripts/REPRODUCE.md), [figures](../figures/), [frozen manifests](../manifests/), [metrics](../results/)
""")
put('EXECUTIVE_SUMMARY_FOR_CHATGPT',f"""
# Executive summary for ChatGPT

Phase 5 does not establish privileged width supervision as a reproducible real-image classification contribution. The exact Phase 4 six-arm dependency (E01/E02 across seeds 42–44) replicated, but five new seeds had mean real difference {sel_new['mean']:+.3f} with {sel_new['positive']}/5 positive pairs. Correct image-specific width showed no reliable superiority over controls on the new provisional real evaluation. D06 minus matched D05 was {C['D05→D06']['evaluation']['mean']:+.3f} macro F1. Nested real-pool results are reported at 96, 192 and 768 images, with optimizer and subset variation separated.

Blender bore projection plus harmonized width preserved the projected width/bore ratio under magnification (median absolute ratio deviation {Z['ratio_abs_change_median']*100:.1f}% across {Z['zoom_pairs']} pairs). The frozen independent simulation adds {j['geometry']} distinct meshes and measured optical targets. This validates a useful measurement principle under controlled renders. Real calibration and human geometry labels are still absent.

Risk thresholds used a separate 300-image calibration cohort and a 600-image provisional evaluation cohort, with matched-rate and weighted-class controls. Probability calibration was postponed under the unmet evidence gate. No neural-network architecture was selected, no official test was used, and the author request remains unsent. The recommendation is to retain the conventional pretrained reference and collect independent real runs before advancing geometry-supervised learning as the contribution.
""")
print('All Phase 5 reports written')
