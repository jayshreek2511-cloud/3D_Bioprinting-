"""Write the Phase 8B reports and audit figures from completed artifacts."""
from collections import defaultdict
from statistics import mean, median
import numpy as np
from train import R,CFG,table
from lock import load
from analysis import CONTRASTS

S=load(R/'results/statistics.json')
D=load(R/'results/diagnostics.json')
C=load(R/'configs/selection.json')
LOCK=load(R/'manifests/evaluation_lock.json')
smoke=load(R/'results/smoke_audit.json')
if C['fusion_gate']:
    smoke.update(load(R/'results/fusion_smoke_audit.json'))
cost=load(R/'results/cost_benchmark.json')
runmetrics=table(R/'results/locked_metrics.csv')
training=table(R/'results/training_histories.csv')
full=S['views']['full']
p=full['paired']
selected=C['attention']
static=C['static']
same='attention_minus_static_fine' if selected=='M03' else 'attention_minus_static_coarse'

def report(name,text):
    (R/f'{name}.md').write_text(text.strip()+'\n',encoding='utf-8')

def md(header,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [header,['---']*len(header),*rows])

def pct(x):
    return f'{float(x)*100:.2f}%'

def n(x):
    return f'{float(x):.3f}'

def delta(r):
    return f"{100*r['mean']:+.2f}"

def limits(z):
    return f"[{100*z[0]:+.2f}, {100*z[1]:+.2f}]"

def paired_table(columns,group):
    return md(['Contrast','Endpoint','Seed 51','Seed 52','Seed 53','Mean pp','Seed interval','Image interval'],[
      [name.replace('_',' '),k,*[f'{100*v:+.2f}' for v in r[k]['seeds']],delta(r[k]),limits(r[k]['seed_interval']),
       limits(r[k]['fixed_seed_image_interval']) if 'fixed_seed_image_interval' in r[k] else '—']
      for name,r in group.items() for k in columns])

def records(arm):
    return [S['run_evaluation'][f'{arm}_82001_2000_{s}'] for s in CFG['primary_seed']]

def m(arm,k,f):
    return mean(r[k][f] for r in records(arm))

def count_hits(name,left,right):
    return sum(x>0 for x in name[left][right]['seeds'])

primary=CFG['models']
overall=sorted(primary,key=lambda x:full['by_arm'][x]['all'],reverse=True)
infill=sorted(primary,key=lambda x:full['by_arm'][x]['infill'],reverse=True)
fusion=['F01','F02'] if C['fusion_gate'] else []
labels={
 'fine_minus_coarse_attention':'Fine vs coarse attention',
 'fine_minus_coarse_static':'Fine vs coarse static',
 'attention_minus_static_fine':'Fine attention vs static',
 'attention_minus_static_coarse':'Coarse attention vs static',
 'fine_attention_minus_pool':'Fine attention vs pooled Layer3',
 'fine_attention_minus_R18':'Fine attention vs full ResNet18',
 'grid_by_mixer_interaction':'Grid × mixer interaction'
}
result_bits=[]
for key in ('fine_minus_coarse_attention','fine_minus_coarse_static','attention_minus_static_fine','attention_minus_static_coarse','fine_attention_minus_R18'):
    q=p[key]
    result_bits.append(f"{labels[key]} changed overall macro F1 by {delta(q['all'])} points and infill macro F1 by {delta(q['infill'])} points.")

report('MODEL_IMPLEMENTATION_AUDIT',f'''
# Model implementation audit

All arms start from the checksum-verified torchvision ImageNet ResNet18. The controlled CNN stem through Layer3 outputs B × 256 × 14 × 14 on 224 px RGB. R18 additionally runs Layer4, producing B × 512 × 7 × 7. The controlled global pooled reference M01 has a 256→3 readout. M02 and M04 derive 16 tokens from adaptive average pooling of the Layer3 map to 4 × 4. M03 and M05 preserve its 196 native tokens. There is no fine-grid upsampling. For spatial heads, row-major flattening is followed by 256→128 projection and a learned absolute position table, pre-LayerNorm, a token mixer, residual dropout, shared-design 128→256→128 GELU FFN, token mean and a 128→3 classifier.

| Model | Grid | Mixer input and output | Cross-position operation |
| --- | --- | --- | --- |
| M01 | Native then pooled | B × 256 | Global mean without a learned spatial mixer |
| M02 | 4 × 4 | B × 16 × 128 | Four-head content-dependent attention |
| M03 | 14 × 14 | B × 196 × 128 | Four-head content-dependent attention |
| M04 | 4 × 4 | B × 16 × 128 | Four learned separable row/column maps shared across input images |
| M05 | 14 × 14 | B × 196 × 128 | Four learned separable row/column maps shared across input images |
| R18 | 7 × 7 Layer4 then pooled | B × 512 | Full standard CNN reference |
| F01/F02 | Dual grid with shared head | B × 16 × 128 and B × 196 × 128 | Attention/static respectively, average both summaries before a common readout |

Each static branch uses fixed learned position mixing and a separate position-wise channel MLP to match active capacity. Separable mixing and the extra pointwise block are residual functional differences. Attention also uses internal probability dropout. All spatial arms use the same external residual dropout and FFN dropout settings. Within a grid, the common head portions are initialized identically at a given seed. Fine versus coarse changes the number of learned positions and both token count and mixing span. Both derive from the same spatial CNN map.

Smoke tests checked row-major token order, learned-position tensor dimensions and gradient presence, attention shape B × 4 × N × N, downstream sensitivity to a perturbation at an earlier token for the static mixers, finite forward/backward and active stem gradients, shared pretrained stem fingerprint, checkpoint round-trip and reproducible draw manifests. During training the lock verified equal draw hashes across arms for each pool, budget and optimizer seed. The two matched same-grid head parameter differences were 128 and 26. Counts, time and compute are in the computational report.

[Architecture paths](figures/architecture_paths.png) · [Training and smoke code](scripts/train.py)
''')

report('SPATIAL_RESOLUTION_RESULTS',f'''
# Spatial resolution results

The primary comparison used 2,000 fit images, including 1,000 real and 1,000 official synthetic, from subset 82001. Every arm used the native input, identical sampled order, fixed 360-update endpoint and three optimizer seeds. Validation used a separate 600 images. The locked comparison used all 2,000 real evaluation images and did not change model selection.

{md(['Arm','Overall macro F1','Line macro F1','Infill macro F1','Overall accuracy','Defects accepted as Good'],[
[a,*[n(full['by_arm'][a][k]) for k in ('all','line','infill')],pct(m(a,'all','accuracy')),pct(m(a,'all','defect_accept'))] for a in primary])}

{paired_table(('all','line','infill'),{k:p[k] for k in ('fine_minus_coarse_attention','fine_minus_coarse_static','grid_by_mixer_interaction')})}

{result_bits[0]} {result_bits[1]} The interaction subtracts the static fine-minus-coarse effect from the attention fine-minus-coarse effect. A positive interaction does not by itself imply that fine attention improves either primary outcome. Paired seed intervals use a descriptive three-seed t interval. Image intervals use 500 paired stratified resamples at the fixed checkpoints, preserving the pattern/class weights. They do not cover printing-run variation or account for a family of exploratory endpoints.

## Validation convergence at equal horizon

{md(['Arm','Validation overall F1 at 120','240','360','Seeds with best observed overall F1 at 360'],[
(a,*[n(mean(float(r['validation_all']) for r in training if r['model']==a and r['pool']=='82001' and r['budget']=='2000' and int(r['update'])==u)) for u in CFG['validation_updates']],
sum(max([r for r in training if r['model']==a and r['pool']=='82001' and r['budget']=='2000' and r['seed']==str(s)],key=lambda r:float(r['validation_all']))['update']=='360' for s in CFG['primary_seed']))
for a in primary])}

The observed within-horizon maxima describe convergence and were not selected for test inference. All arms received the same update budget, even if their validation curves differed. No architecture-specific extended fits or separate hyperparameter searches were executed. These data do not establish relative asymptotic performance.

[Validation curve](figures/validation_convergence.png) · [Paired primary effects](figures/primary_effects.png) · [All confusion matrices and metrics](results/statistics.json)
''')

report('ATTENTION_SPECIFICITY_RESULTS',f'''
# Attention specificity

The true spatial control retains the same token grid, positions, feed-forward design and classifier pooling as its attention counterpart. It mixes positions with fixed learned row and column weights and includes a channel-only capacity match. This resolves the main limitation of the Phase 4 pooled MLP control. The result concerns this particular static separable mechanism and matched training schedule.

{paired_table(('all','infill','line','defect_accept'),{k:p[k] for k in ('attention_minus_static_fine','attention_minus_static_coarse','fine_attention_minus_pool','fine_attention_minus_R18')})}

{result_bits[2]} {result_bits[3]} {result_bits[4]} Validation selected {selected} for the efficiency and diagnostic studies. Selection used infill macro F1 at the fixed final checkpoint and did not depend on locked evaluation. Positive effects at one grid or one endpoint should be interpreted with the pattern-specific and directed-error tradeoffs.
''')

report('PATTERN_SPECIFIC_RESULTS',f'''
# Pattern-specific results

The preference for infill was motivated by retrospective Phase 8A evidence. That replay found three positive infill pairs from a 4 × 4 head versus pooling and a pooled MLP. Its overall comparison was inconclusive. Phase 8B uses a separate roster and is the predeclared follow-up. Evaluation contains 1,000 line and 1,000 infill images and 333–334 per nominal class within pattern.

{md(['Arm','Pattern','Good F1','Under F1','Over F1','Good→Over','Defective→Good','Good→defect'],[
(a,k,*[n(mean(r[k]['class_f1'][j] for r in records(a))) for j in range(3)],
 *[pct(m(a,k,f)) for f in ('good_to_over','defect_accept','good_flag')]) for a in primary for k in ('line','infill')])}

{paired_table(('infill_minus_line',),p)}

The interaction is the infill treatment effect minus the line treatment effect. It can be positive because line declines, so examine both absolute slices. All directed-error denominators use the relevant nominal class populations. The release lacks independent acquisition identifiers and human-observed labels. Neither the pattern gap nor a change in the gap identifies ambiguity, material overlap or physical quality as the cause.
''')

eff=[]
for budget,models in S['efficiency'].items():
    for a,v in models.items():
        eff.append([budget,int(budget)//2,int(budget)//2,a,*[n(v[k]['mean']) for k in ('all','line','infill')],
                     n(v['infill']['subset_mean_sd']),n(v['infill']['optimizer_sd_mean'])])
diffs=[]
for budget,items in S['efficiency_paired'].items():
    for control,v in items.items():
        diffs.append([budget,control,*[f'{100*x:+.2f}' for x in v['infill']],f"{100*mean(v['infill']):+.2f}"])
eff_gates={}
for ctl in (static,'R18'):
    positive=[all(d>0 for d in S['efficiency_paired'][str(b)][ctl]['infill']) for b in CFG['efficiency_budgets']]
    eff_gates[ctl]=any(a and b for a,b in zip(positive,positive[1:]))
report('DATA_EFFICIENCY_RESULTS',f'''
# Data efficiency

Validation selected {selected}, with {static} as the same-grid static comparator. The new full CNN R18 was run on the identical memberships and draws. Each nested count used three disjoint subset masters and two paired optimizer seeds, reusing the six compatible primary fits. Real and official synthetic were split equally throughout. The update budget remained 360 × 64 presentations. Thus the smallest pool is repeated most often. The comparison is efficiency in unique task-fit images at fixed exposures. External ImageNet pretraining and the validation and calibration rosters are excluded from the task-fit count and must be disclosed alongside it.

{md(['Fit count','Real','Synthetic','Arm','Overall F1','Line F1','Infill F1','Infill between-subset SD','Mean within-subset infill SD'],eff)}

{md(['Fit count',f'{selected} minus','Subset 82001 pp','Subset 82002 pp','Subset 82003 pp','Mean infill pp'],diffs)}

{md([f'{selected} at 2,000 minus control at 4,000','Infill subset effects pp','Mean infill pp'],[
(ctl,', '.join(f'{100*x:+.2f}' for x in v['infill']),f"{100*mean(v['infill']):+.2f}") for ctl,v in S['attention_2000_minus_control_4000'].items()])}

The two-adjacent-budget criterion requiring positive infill effects across all three draws was {'met' if eff_gates[static] else 'unmet'} against {static}, and {'met' if eff_gates['R18'] else 'unmet'} against R18. R18 had the highest mean infill F1 at all four measured budgets. The 2,000-versus-4,000 differences are a practical margin check. They do not establish equivalence from three draws and two optimizer replicates. The curves reflect this balanced real-plus-official-synthetic mixture.

[Learning curves with subset-mean SD](figures/learning_curves.png) · [Full efficiency and per-run results](results/statistics.json)
''')

if C['fusion_gate']:
    report('MULTISCALE_DECISION',f'''
# Multiscale decision

The predeclared validation gate opened. The fine-minus-coarse attention deltas on line were {', '.join(f'{100*x["line"]:+.2f}' for x in C['validation_grid_deltas'])} points, and on infill {', '.join(f'{100*x["infill"]:+.2f}' for x in C['validation_grid_deltas'])}. In two seed pairs the fine grid improved line and lost infill by at least one point. This evidence justifies a small complementary-scale test.

F01 uses the same 128-dimensional attention, projection, position table and channel block across the native and pooled views. F02 uses the same static separable mixing scheme in both paths, resizing its input-independent spatial maps to the coarse grid. The coarse position table is derived by pooling the fine positions. Both heads average the two token summaries before their shared readout. F01 and F02 differ by 26 active parameters. The single-grid controls remain M02 and M03. Equal update counts and sampling are verified.

{paired_table(('all','line','infill'),S['fusion'])}

This dual-grid experiment tests simple fusion with a shared encoder. It does not cover cross-attention between scales. The result does not change the validation-selected model lineup for efficiency, simulation or reliability.
''')
else:
    report('MULTISCALE_DECISION','# Multiscale decision\n\nThe validation gate did not open. No fusion fit was executed.')

report('SIMULATION_ROBUSTNESS',f'''
# Controlled simulation robustness

The Phase 5 frozen snapshot has 107 geometry states and 321 renders from 19 held bakes. Reuse the base, same-geometry held palette, and +15% focal-length zoom images. Bilinear input resizing from the archived 128 px renders to model-compatible 224 px is common to every arm. The resize does not add geometric detail. Evaluate the validation-selected {selected}, its same-grid static control {static}, and full R18 at all three primary seeds.

{md(['Arm','Pattern','Intervention','Image-seed pairs','Base nominal agreement','Intervention agreement','Class flips','Mean JS (nats)','Confidence change pp'],[
(r['model'],r['pattern'],r['intervention'],r['n'],pct(r['baseline_agree']),pct(r['view_agree']),pct(r['flip']),
 f"{r['js']:.4f}",f"{100*r['confidence_delta']:+.2f}") for r in D['simulation']])}

Palette preserves world geometry and image projection. Zoom preserves world geometry and changes the projection. A constant prediction can have low divergence and poor nominal agreement. Image-seed pairs reuse the same underlying meshes, and bake-level results remain separate.

{md(['Model','Seed','Measured geometries','Bakes','Base width/bore vs ordinal score Spearman','Zoom Δ width/bore vs Δ ordinal score Spearman'],[
(r['model'],r['seed'],r['n'],r['bakes'],n(r['spearman_base_ratio_and_ordinal_score']),
 n(r['spearman_zoom_ratio_delta_and_ordinal_delta'])) for r in D['geometry']])}

The ordinal score is P(Over) minus P(Under). The ratio has projection validation on the eligible simulated subset. Spearman values are descriptive, can reflect nominal class or trajectory, and do not establish physical sensitivity. Zoom ratio changes are small and partly reflect measurement/projection error. No new dataset or extended simulation was generated. No claim about actual physical deposition follows from agreement with command class.

[Matched interventions](results/simulator_interventions.csv) · [Bake-level summaries](results/simulator_bake_summary.csv)
''')

q=D['reliability']
report('RELIABILITY_RESULTS',f'''
# Reliability

The 600 real calibration images are separate from the 600 validation and 2,000 evaluation images. After selection, fit a positive scalar temperature per seed by minimizing calibration NLL. Maximum softmax confidence supplies the referral score. ECE uses 10 equal-width bins, Brier uses the summed three-class squared error, and AURC integrates multiclass error over the full retrospective coverage range. Seed ensembles average three class probability vectors. The scaled ensemble averages individually scaled seed probabilities. All ensembles use the new checkpoints trained on the same cohort. Prior ensemble numbers are from different rosters.

{md(['Arm/seed','Treatment','Nominal accuracy','NLL','Brier','ECE','AURC'],[
(k,kind,pct(r[kind]['accuracy']),*[n(r[kind][m]) for m in ('nll','brier','ece','aurc')])
for k,r in q.items() for kind in ('raw','scaled')])}

## Ensemble referral at calibration targets

{md(['Arm','Cal. target','Scale','Eval. coverage','Acted 3-class error','Defects accepted','Good flagged','Good referral','Under referral','Over referral','Line referral','Infill referral'],[
(k,goal,kind,*[pct(v[a]) for a in ('coverage','acted_error','defect_accept','good_flag')],
 *[pct(v['referral_by_class'][a]) for a in ('good','under','over')],*[pct(v['referral_by_pattern'][a]) for a in ('line','infill')])
for k,r in q.items() if k.endswith('/ensemble') for kind in ('raw','scaled')
for goal,v in r[f'{kind}_policy'].items()])}

Defects accepted and Good flagged divide by all examples with their respective nominal status, including referred examples in the denominator. Referral thresholds come from calibration confidence quantiles, so evaluation coverage can differ. Ensemble averaging and temperature scaling affect probability quality and do not supply independent printing-run evidence or operational safety.

[Calibration and risk–coverage curves](figures/reliability_and_risk.png) · [Seed and ensemble operating data](results/diagnostics.json)
''')

def ranking(view,k):
    return ' > '.join(sorted(primary,key=lambda a:view['by_arm'][a][k],reverse=True))
report('LEAKAGE_SENSITIVITY',f'''
# Leakage and robustness sensitivity

All 15,200 train-origin release-file hashes were reverified. New roster IDs, raw hashes, decoded hashes and dHashes are disjoint from tracked original train/Phase 3/Phase 5 history. The inherited Addendum reports document the 30 strict separation comparisons. All three 4,000-image fit pools are mutually disjoint at the recorded file/hash level and each smaller budget is a prefix of its pool. No underlying run or augmentation-parent independence is assumed.

The declared sensitivity filters use the nearest dHash to any image among the common primary 2,000 fit IDs. Every primary arm uses the identical mask. All distances of 3 or less were excluded during original roster construction. Radius 4 and 6 were declared before opening evaluation. The tighter sets may shift composition and imperfectly proxy overlap. Similarity alone cannot recover shared acquisition.

{md(['Cohort','Remaining','Line','Infill','Overall rank','Infill rank'],[
(k,v['remaining'],v['n_by_pattern']['line'],v['n_by_pattern']['infill'],ranking(v,'all'),ranking(v,'infill')) for k,v in S['views'].items()])}

{md(['Filter','Fine vs coarse attention infill pp','Fine vs coarse static infill pp','Fine attention vs static infill pp','Coarse attention vs static infill pp','Fine attention vs R18 infill pp'],[
(k,*[delta(v['paired'][c]['infill']) for c in ('fine_minus_coarse_attention','fine_minus_coarse_static',
'attention_minus_static_fine','attention_minus_static_coarse','fine_attention_minus_R18')]) for k,v in S['views'].items()])}

This sensitivity targets the primary matched run. Learning curves retain the fixed evaluation roster and report training-subset variation. The official test remains reserved.

[Per-image nearest fit hash](results/evaluation_leakage_flags.csv) · [Frozen overlap audit](manifests/overlap_sensitivity.csv)
''')

times={}
for r in training:
    times[r['model'],r['pool'],r['budget'],r['seed']]=(float(r['run_seconds']),float(r['peak_mib']))
total=sum(w[0] for w in times.values())
report('COMPUTATIONAL_COST',f'''
# Computational cost

The execution host had an NVIDIA RTX PRO 4500 Blackwell with 32,623 MiB, approximately 31,547 MiB free before training, and roughly 748 GB free on the workspace drive. The initial 7-hour estimate was a conservative allocation inside the 24 GPU-hour soft budget. The smoke timings indicated a much shorter execution. Training used CUDA bfloat16 autocast, fused Adam, and channels-last model layout. Run time includes training and periodic validation and checkpoint writes. Concurrent fusion/efficiency execution overlaps some timings. The sum is a conservative pipeline-time aggregate and is not an isolated GPU utilization measurement.

{md(['Arm','Trainable params','Head params','Head MAC','CNN convolution MAC','Smoke peak MiB','Training max MiB','Median training s','Warmed batch-64 forward ms'],[
(a,f"{smoke[a]['parameters']:,}",f"{smoke[a]['head_parameters']:,}",f"{smoke[a]['head_macs']:,}",
f"{cost[a]['convolutional_macs']:,}",f"{smoke[a]['peak_gpu_mib']:.1f}",
f"{max(v[1] for k,v in times.items() if k[0]==a):.1f}",
f"{median(v[0] for k,v in times.items() if k[0]==a):.2f}",f"{cost[a]['median_cuda_ms']:.2f}") for a in primary+fusion])}

CNN MACs count convolution only. Head estimates count linear projections, static position mixing or attention products and FFN. Counting a multiply-accumulate as two operations yields approximate FLOPs of twice the combined MACs. Normalization, activations, pooling, optimizer and data transfers are excluded. Warmed inference uses random tensors and CUDA events, with no decoding or host transfer and possible concurrent GPU work. The fine heads widen spatial coverage and head cost. The full CNN has higher parameter count because it retains Layer4.

Completed **{len(times)} fits** for approximately **{total/3600:.3f} hours** of summed pipeline time. No model weights or input images appear in the share archive. Extended architecture-specific convergence fits, cross-scale attention, and extra simulation were outside the planned comparison.
''')

a80=q[f'{selected}/ensemble']['scaled_policy']['0.8']
s80=q[f'{static}/ensemble']['scaled_policy']['0.8']
r80=q['R18/ensemble']['scaled_policy']['0.8']
def palette(model):
    rows=[r for r in D['simulation'] if r['model']==model and r['intervention']=='held_palette']
    return {k:sum(r[k]*r['n'] for r in rows)/sum(r['n'] for r in rows) for k in ('flip','view_agree','js')}
palette_attention,palette_static,palette_r18=[palette(a) for a in (selected,static,'R18')]
def rank_risk(arm):
    return q[f'{arm}/ensemble']['scaled']['curve'][1599]
make_advancement=lambda arm:dict(infill_R18=m(arm,'infill','f1')-m('R18','infill','f1'),
                                 line_R18=m(arm,'line','f1')-m('R18','line','f1'),
                                 defect_R18=m(arm,'all','defect_accept')-m('R18','all','defect_accept'))
cmp=make_advancement(selected)
increases={name:p[name]['infill']['mean'] for name in ('fine_minus_coarse_attention','fine_minus_coarse_static')}
source_note='The directly related cross-material ViT study reports a different task and material setup. Its figures do not supply a paired benchmark.'
report('RESEARCH_SIGNIFICANCE',f'''
# Research significance

| Question | Evidence under the tested protocol |
| --- | --- |
| Does finer spatial resolution help? | Fine-minus-coarse infill was {delta(p['fine_minus_coarse_attention']['infill'])} pp with attention and {delta(p['fine_minus_coarse_static']['infill'])} pp with static mixing. Inspect the line and overall tradeoffs before attributing any gain to resolution. |
| Does adaptive mixing help at fixed resolution? | Attention-minus-static infill was {delta(p['attention_minus_static_fine']['infill'])} pp fine and {delta(p['attention_minus_static_coarse']['infill'])} pp coarse. Different signs or wide intervals constrain a general attention claim. |
| Does attention specifically help infill? | The infill-minus-line attention advantage at the coarse grid was {delta(p['attention_minus_static_coarse']['infill_minus_line'])} pp and at the fine grid {delta(p['attention_minus_static_fine']['infill_minus_line'])} pp. An interaction can arise through harm on line. |
| Data efficiency | The stringent two-adjacent-budget criterion was {'met' if eff_gates[static] else 'not met'} against the same-grid mixer and {'met' if eff_gates['R18'] else 'not met'} against the full CNN. |
| Controlled appearance robustness | Palette flips were {pct(palette_attention['flip'])} for {selected}, {pct(palette_static['flip'])} for {static}, and {pct(palette_r18['flip'])} for R18. Agreement after palette was {pct(palette_attention['view_agree'])}, {pct(palette_static['view_agree'])}, and {pct(palette_r18['view_agree'])}. Agreement and stability jointly constrain the robustness interpretation. |
| Predictive reliability | At the 80% calibration target, scaled ensemble acted multiclass error was {pct(a80['acted_error'])} for {selected}, {pct(s80['acted_error'])} for {static}, and {pct(r80['acted_error'])} for R18. At exactly 80% retrospective coverage the values were {pct(rank_risk(selected))}, {pct(rank_risk(static))}, and {pct(rank_risk('R18'))}. See the full curves and probability metrics. |
| Costs | Head MACs rise with grid size and adaptive attention, while the third-stage controls omit the full CNN's fourth stage. Cost and risk warrant comparison alongside point F1. |

The contribution is a direct, capacity-controlled separation of grid resolution and mixing, with pattern-disaggregated results and nested task-image budgets. Convolutional tokenization and non-attention mixing have precedent. Kelly et al. already reported the source dataset and pattern gap. {source_note} The evidence is within-release and cannot support state of the art, run independence, transfer to unseen bioinks, or claims about actual deposition quality. [Kelly et al.](https://doi.org/10.1002/adfm.202424553) · [Zhang et al.](https://doi.org/10.1016/j.aei.2026.104323) · [CvT](https://arxiv.org/abs/2103.15808) · [MLP-Mixer](https://arxiv.org/abs/2105.01601)
''')
advance=(
    p[same]['infill']['mean']>=.01 and cmp['infill_R18']>=.01
    and cmp['line_R18']>=-.01 and cmp['defect_R18']<=.01
    and p[same]['line']['mean']>=-.01 and p[same]['defect_accept']['mean']<=.01
    and count_hits(p,same,'infill')>=2
    and sum(x>0 for x in S['efficiency_paired']['2000'][static]['infill'])>=2
    and sum(x>0 for x in S['efficiency_paired']['2000']['R18']['infill'])>=2
    and all(v['paired'][same]['infill']['mean']>0 for v in S['views'].values())
)
winner_phrase=('The selected attention arm clears the locked minimum evidence gate.' if advance else
               'Do not advance a Transformer architecture on the current evidence.')
reference_phrase=(f"Among the six primary arms, {overall[0]} led on both overall and infill macro F1."
                  if overall[0]==infill[0] else
                  f"Among the six primary arms, {overall[0]} led overall and {infill[0]} led on infill macro F1.")
report('METHODOLOGY_DECISION',f'''
# Methodology decision

**{winner_phrase}** {reference_phrase} The conventional full pretrained R18 remains the external comparison reference. {selected} was selected for diagnostic comparison by validation only, and this label did not authorize adoption.

Relative to R18, {selected} changed mean infill F1 by {100*cmp['infill_R18']:+.2f} points, line F1 by {100*cmp['line_R18']:+.2f} points, and nominal defective→Good rate by {100*cmp['defect_R18']:+.2f} points. Against the same-grid mixer the mean infill effect was {delta(p[same]['infill'])} points. The adoption criteria require practical improvement against both controls, seed and subset reproducibility, limited line and directed-error harm, and stability to predeclared filtering. Computation, calibration and simulated sensitivities inform adoption but do not change the controlled significance test.

Neither the earlier pooled MLP nor the fact that one attention head performed well in a subgroup supplies evidence of a general architectural advantage. The comparison supports reporting resolution and mixing effects as originally defined, with negative results and intervals. Retain the reference and keep independent printing-run claims open. The reserved test was not accessed.
''')
report('EXECUTIVE_SUMMARY_FOR_CHATGPT',f'''
# Phase 8B executive summary

{winner_phrase} Phase 8B ran {len(times)} checkpoint fits under matched draw and final-update locks. {reference_phrase} Locked evaluation contained 2,000 real release-train images, with separate 600-image validation and calibration rosters. Printing-run and augmentation ancestry remain unverified.

{result_bits[0]} {result_bits[1]} {result_bits[2]} {result_bits[3]} The Phase 4 infill finding motivated the hypothesis before this evaluation. Validation selected {selected} plus {static} and the full CNN for the three-draw efficiency curve and diagnostics. {'The gate opened and both multiscale controls ran.' if fusion else 'The fusion gate stayed closed.'} Official test usage was zero.
''')

links=[('Implementation','MODEL_IMPLEMENTATION_AUDIT'),('Spatial resolution','SPATIAL_RESOLUTION_RESULTS'),
       ('Attention specificity','ATTENTION_SPECIFICITY_RESULTS'),('Patterns','PATTERN_SPECIFIC_RESULTS'),
       ('Data efficiency','DATA_EFFICIENCY_RESULTS'),('Fusion','MULTISCALE_DECISION'),('Held simulation','SIMULATION_ROBUSTNESS'),
       ('Reliability','RELIABILITY_RESULTS'),('Leakage sensitivity','LEAKAGE_SENSITIVITY'),('Compute','COMPUTATIONAL_COST'),
       ('Significance','RESEARCH_SIGNIFICANCE'),('Decision','METHODOLOGY_DECISION'),('Executive summary','EXECUTIVE_SUMMARY_FOR_CHATGPT')]
index='\n'.join(f'- [{title}]({f}.md)' for title,f in links)
report('MASTER_PHASE8B_REPORT',f'''
# Master Phase 8B report

**{winner_phrase}** {reference_phrase}

{md(['Primary arm','Overall real macro F1','Real line','Real infill'],[
(a,*[n(full['by_arm'][a][k]) for k in ('all','line','infill')]) for a in primary])}

The 4 × 4 and 14 × 14 comparisons originate from one pretrained ResNet18 Layer3 map. {result_bits[0]} {result_bits[1]} {result_bits[2]} {result_bits[3]} Held evaluation was opened once checkpoints, paired draws, endpoints, thresholds, estimators and inputs were fingerprinted. The historical official test was untouched.

The study completed {len(times)} fits, including the six primary models, three subset draws across four efficiency budgets for the validation-selected trio, and {'the validation-gated fusion comparison' if fusion else 'no fusion because the gate did not open'}. No new physical print or human annotation results were generated. Independent real printing runs are unverified.

[Frozen protocol](FROZEN_EXPERIMENT_PROTOCOL.md) · [Progress and deferred work](PHASE8B_PROGRESS.md)

{index}
''')

def architecture_picture():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(11,4.6),layout='constrained')
    ax.set(xlim=(0,11),ylim=(0,6))
    ax.axis('off')
    ax.set_title('Phase 8B model paths',loc='left',weight='bold')
    def box(x,y,s,color):
        ax.add_patch(FancyBboxPatch((x,y),2.15,.63,boxstyle='round,pad=.04',facecolor=color,edgecolor='#43525c'))
        ax.text(x+1.075,y+.315,s,ha='center',va='center',fontsize=8.4)
    def arrow(a,b,c,d):
        ax.annotate('',(c,d),(a,b),arrowprops={'arrowstyle':'->','color':'#43525c'})
    for x,s in ((.15,'224 px RGB'),(2.8,'Shared ResNet18 Layer3\n256 × 14 × 14')):
        box(x,2.4,s,'#e3eff8')
    arrow(2.31,2.72,2.78,2.72)
    nodes=[(4.7,'M01 Global mean','Linear readout'),(3.7,'4 × 4 adaptive pool','M02 Attention / M04 Static'),
           (2.7,'14 × 14 native grid','M03 Attention / M05 Static'),(1.7,'Both grids, shared weights','F01 Attention / F02 Static'),
           (.7,'R18 Layer4, 512 × 7 × 7','Global mean and linear')]
    for y,a,b in nodes:
        box(5.6,y,a,'#e9e3f5')
        box(8.45,y,b,'#e9f0e3')
        arrow(4.97,2.72,5.57,y+.31)
        arrow(7.77,y+.31,8.4,y+.31)
    fig.savefig(R/'figures/architecture_paths.png',dpi=160)
    plt.close(fig)

architecture_picture()
def effect_picture():
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained',sharey=True)
    for ax,endpoint in zip(axes,('all','infill')):
        for i,(key,row) in enumerate(p.items()):
            effect=row[endpoint]
            for source,color,dy,lw in [('seed_interval','#657682',-.07,1.25),
                                        ('fixed_seed_image_interval','#296474',.07,3)]:
                lo,hi=np.array(effect[source])*100
                ax.hlines(i+dy,lo,hi,color=color,linewidth=lw,label=source.replace('_',' ') if i==0 else None)
            ax.plot(effect['mean']*100,i,'o',color='#172e38',ms=4)
        ax.axvline(0,ls=':',color='#646464')
        ax.set(xlabel='Candidate minus control (percentage points)',title='Overall real' if endpoint=='all' else 'Real infill')
        ax.set_yticks(range(len(p)),[labels[k] for k in p])
    axes[0].invert_yaxis()
    axes[1].legend(fontsize=7)
    fig.savefig(R/'figures/primary_effects.png',dpi=160)
    plt.close(fig)
effect_picture()
print('Completed Phase 8B report set')
