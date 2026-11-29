"""Write the Phase 8C study and decision reports from deterministic result exports."""
from collections import defaultdict
from statistics import mean,median
import numpy as np
from metrics import R,load,tab

Q=load(R/'results/study.json')
cfg=load(R/'configs/protocol.json')
selection=load(R/'configs/selection.json')
recipes=load(R/'configs/recipes.json')
lock=load(R/'configs/lock.json')
cost=load(R/'results/benchmark.json')
hist=tab(R/'results/training_histories.csv')
models=list(recipes)
matched=Q['matched']
valbest=matched['best']
diag=Q['diagnostics']
eff=Q['efficiency']
challenger=selection['efficiency'][-1]

def report(name,txt):
    (R/f'{name}.md').write_text(txt.strip()+'\n',encoding='utf-8')

def md(header,rows):
    return '\n'.join('| '+' | '.join(map(str,x))+' |' for x in [header,['---']*len(header),*rows])

def f(x):return f'{float(x):.3f}'
def pct(x):return f'{100*x:.1f}%'
def pp(x):return f'{100*x:+.2f}'
def pp_ci(x):return '['+', '.join(pp(t) for t in x)+']'
def v(a,k='all',h='best',metric='f1'):
    return matched[str(h)][a]['means'][k][metric]

def rowset(a):
    return [r for r in hist if r['model']==a and r['recipe']==recipes[a] and r['pool']=='82001' and r['budget']=='2000']

def val(a,step,k):
    return mean(float(r[k]) for r in rowset(a) if int(r['step'])==step)

def delta_table(h,base,arms):
    return [[a,k,*[pp(z) for z in r['deltas']],pp(r['mean']),pp_ci(r['interval'])]
       for a in arms if a!=base for k,r in matched[str(h)][a]['paired'][base].items()]

def valpoint(a,seed,u,point):
    return next(float(r[point]) for r in rowset(a) if int(r['seed'])==seed and int(r['step'])==u)

def selected_steps(a):
    return [lock['best'][f'{a}_{recipes[a]}_82001_2000_{s}'] for s in cfg['seeds']]

report('CONVERGENCE_RESULTS',f'''
# Convergence results

## Compatible Phase 8B replay

{md(['Arm','Seed','Validation argmax matches out of 600','Maximum absolute logit delta'],[
(r['model'],r['seed'],r['matches'],r['max_logit_delta']) for r in tab(R/'results/replay_parity.csv')])}

The replays restored the archived 360-update Adam protocol, matching draw hashes, BF16, learning rate 0.0003 and the original final validation images. The new convergence experiment uses AdamW. Therefore an improvement against the historical replay can reflect both schedule duration and optimizer recipe. Within-fit 1,440 minus 360 contrasts isolate additional updates under the same chosen recipe.

## Small comparable recipe screen

Each architecture received two seed-51 AdamW runs, then the winning recipe ran with seeds 52 and 53. Recipe a used LR 0.0001 and weight decay 0.01. Recipe b used LR 0.0003 and weight decay 0.03. Maximum validation macro F1 among 360, 720 and 1,440 updates selected the recipe. Seed 51 contributed to selection. This is shared bounded tuning rather than architecture-specific recipe optimization.

{md(['Arm','Seed-51 best val F1 recipe a','Recipe b','Chosen','Mean val F1 at 360','720','1,440','Per-seed selected steps'],[
(a,*[f(max(float(r['all']) for r in hist if r['model']==a and r['pool']=='82001' and r['budget']=='2000'
          and r['seed']=='51' and r['recipe']==h and int(r['step'])<=1440)) for h in ('a','b')],recipes[a],
 *[f(val(a,s,'all')) for s in cfg['horizons']],', '.join(map(str,selected_steps(a)))) for a in models])}

## Additional updates and stopping

{md(['Arm','Val. 720→1,440 overall gain by seed pp','Extension triggered','Last update by seed','Eval. 360→1,440 overall pp','Infill pp'],[
(a,', '.join(pp(x) for x in selection['gates'][a]['validation_gains']),selection['gates'][a]['extended'],
 ', '.join(str(max(int(r['step']) for r in rowset(a) if int(r['seed'])==s)) for s in cfg['seeds']),
 pp(Q['convergence'][a]['all']['mean']),pp(Q['convergence'][a]['infill']['mean'])) for a in models])}

The 2,880 cap was conditional. Where extension triggered, validation established early stopping every 360 updates with patience two against the prior best. The validation-selected result independently uses the highest sampled overall validation F1 per seed. Some architectures improve past 360 or select earlier checkpoints. Longer fits did not use the exposed evaluation to decide when to stop. Matched-update and selected comparisons answer different questions.

[Validation convergence curves](figures/convergence.png) · [All validation histories](results/training_histories.csv)
''')

report('PRETRAINED_ARCHITECTURE_COMPARISON',f'''
# Pretrained architecture comparison

The common 2,000 fit images are 1,000 real and 1,000 official synthetic, with each domain evenly split by line and infill. Draw order is matched within seed, and fixed image preprocessing emits 224 px ImageNet-normalized inputs. Mean results use three optimization seeds. The real 2,000-image cohort was previously opened in Phase 8B and all comparisons are exposed development evidence. It remains disjoint from selected training, validation and calibration file hashes.

{md(['Horizon','Arm','Overall macro F1','Line macro F1','Infill macro F1','Accuracy','Defective→Good','Good→defect'],[
(h,a,*[f(v(a,k,h)) for k in ('all','line','infill')],pct(v(a,h=h,metric='accuracy')),
 pct(v(a,h=h,metric='defect_accept')),pct(v(a,h=h,metric='good_flag'))) for h in (*cfg['horizons'],'best') for a in models])}

## Paired contrasts at the validation-selected checkpoints

{md(['Arm versus R18','Slice','Seed 51 pp','Seed 52 pp','Seed 53 pp','Mean pp','95% seed interval'],delta_table('best','R18',models))}

Each interval is descriptive across three paired optimization seeds on this one image split. Checkpoint selection uses the separate validation set, so the difference can include different training durations. Paired matched-update effects at every horizon, the per-class confusion matrices, precision, recall and F1, and directed errors are retained in the machine-readable outputs. Run and augmentation parents are unresolved. The intervals do not establish independent printing-run performance.

[Per-checkpoint results and paired comparisons](results/study.json) · [Metrics ledger](results/cohort_metrics.csv)
''')

def run_cost(a,field):
    return [float(next(r[field] for r in rowset(a) if int(r['seed'])==s)) for s in cfg['seeds']]

report('COMPACT_MODEL_COMPARISON',f'''
# Compact-model comparison

MobileNetV3-Large, DeiT-Tiny and M02 share the image budget and target. Their parameter, MAC and latency rankings need not agree. Retain R18 and Swin in the table to anchor scale and compute. The accuracy endpoints use validation-selected checkpoints.

{md(['Arm','Overall F1','Infill F1','Trainable params','Approx. MACs/image','Max allocated MiB','Median full fit s',
      'GPU b1 ms','E2E b1 ms','GPU b64 ms','E2E b64 ms'],[
(a,f(v(a)),f(v(a,'infill')),f"{cost[a]['params']:,}",f"{cost[a]['macs']:,}",f"{max(run_cost(a,'peak_mib')):.0f}",
 f"{median(run_cost(a,'seconds')):.1f}",*[f"{cost[a][str(b)][key]:.2f}" for b in (1,64) for key in ('gpu_ms','end_to_end_ms')])
 for a in models])}

MAC counts include convolutions, linear layers and estimated attention products. They exclude nonlinearities, normalization, pooling, preprocessing and some tensor movement. GPU times are median CUDA-event forward measurements on warmed, preprocessed CUDA tensors after 12 warm-ups. End-to-end times include local JPEG decoding, native-shape validation, RGB normalization, transfer, forward and copying logits to host. They exclude acquisition and scheduling and apply to this workstation. Fit time includes validation and checkpoint writes and the duration selected for extension where applicable. The archived peak training allocator values include resident data. The benchmark JSON also records incremental allocation above the warmed forward baseline for batches 1 and 64.

{md(['Arm versus Mobile','Slice','Seed 51 pp','Seed 52 pp','Seed 53 pp','Mean pp','95% seed interval'],
    delta_table('best','Mobile',[a for a in ('DeiT','M02') if a in models])) if 'Mobile' in models else 'The lightweight CNN was unavailable.'}

A compressive choice requires a practical latency or storage constraint and a tolerance for F1 and defect-acceptance deltas. The compact models have fewer parameters than R18. Their compute profiles should be interpreted using measured latency and memory alongside that fact. No deployment hardware or predictive-safety claim follows from the timing.

[Accuracy versus latency](figures/compute_tradeoff.png) · [Raw benchmark summaries](results/benchmark.json)
''')

effrows=[]
for b,models_at_budget in eff.items():
    for a in selection['efficiency']:
        result=models_at_budget[a]
        effrows.append([b,int(b)//2,int(b)//2,a,*[f(result[k]['mean']) for k in ('all','line','infill')],
                    f(result['infill']['subset_sd']),f(result['infill']['optimizer_sd'])])
report('DATA_EFFICIENCY_RESULTS',f'''
# Data efficiency

The validation rule selected **{challenger}** as the named challenger. R18 and the challenger use fixed 1,440-update checkpoints, three independent image-membership draws and two paired optimizer seeds per draw. The draws are file/hash-disjoint masters from one release. Windows of 500, 1,000, 2,000 and 4,000 are nested within each draw. They are not independent acquisitions. The compatible primary fits were reused. The same real evaluation images are used across budgets for comparability.

{md(['Fit total','Real labels in fit','Synthetic labels in fit','Arm','Overall F1','Line F1','Infill F1','Infill subset-mean SD',
 'Infill average within-subset optimizer SD'],effrows)}

{md(['Fit size','Slice','Subset 82001 pp','Subset 82002 pp','Subset 82003 pp','Mean pp','95% subset interval'],[
(b,k,*[pp(j) for j in x['deltas']],pp(x['mean']),pp_ci(x['interval']))
 for b,a in eff.items() for k,x in a.get('paired_difference',{}).items()])}

Effects are challenger minus R18 with two optimizer seeds averaged inside each subset. The descriptive intervals do not cover printing-run or pretraining variation. This is a comparison at matched real counts **and** matched synthetic counts. Fixed updates mean small pools are recycled more often. An isolated win does not demonstrate lower task image requirements. An operational real-label savings claim would additionally need varying real and synthetic budgets independently and a prespecified matched-performance threshold. Phase 8B showed small-budget infill gains for coarse attention against its matched static head at 500 and 1,000 images, while full R18 led mean infill at all four budgets. Phase 8C tests a pretrained-system or compact-system comparison, not a new attention-versus-static control.

[Learning curves](figures/efficiency.png)
''')

report('RELIABILITY_RESULTS',f'''
# Reliability and held simulation robustness

The diagnostic arms were frozen on validation as {', '.join(lock['diagnostics_models'])}. Temperature scaling fits one positive scalar per seed on the separate 600-image calibration cohort by minimizing NLL. Ensembles average three probability vectors, individually temperature-scaled for the calibrated ensemble. The same 2,000 previously exposed real images are scored for each arm. Nominal accuracy, per-class precision, recall, F1, and confusion matrices are provided at the checkpoint level and for scaled ensembles. ECE uses 10 equal-width confidence bins. Brier averages the summed three-class squared error.

{md(['Arm/seed','Probability setting','NLL','Brier','ECE','Risk–coverage area'],[
(a,k,*[f(g[k][z]) for z in ('nll','brier','ece','aurc')]) for a,g in diag.items() for k in ('raw','scaled')])}

{md(['Ensemble','Calibration target','Evaluation coverage','Acted nominal error','Defects accepted','Good flagged',
     'Good referral','Under referral','Over referral','Line referral','Infill referral'],[
(a,b,*[pct(q[k]) for k in ('coverage','acted_error','defect_accept','good_flag')],
 *[pct(q['referral_class'][k]) for k in ('good','under','over')],*[pct(q['referral_pattern'][k]) for k in ('line','infill')])
 for a,z in diag.items() if a.endswith('/ensemble') for b,q in z['policy'].items()])}

The confidence threshold is fixed at the calibration quantile for each target. Targets and achieved coverage can differ. Directed rates divide by all nominal examples of the relevant class or defect status, including referred cases. The risk–coverage traces also give retrospective comparison at identical ranks.

## Matched Blender views

The original held assets provide 107 geometry states from 19 bakes, each with base, palette and zoom views. All models use the same bilinear resize from the 128 px source renders to 224 px. Palette changes appearance under the same projection. Zoom changes the projected view of the same geometry. Group paired views by state within bake. Image-seed pairs share states and do not multiply the independent simulation sample count.

{md(['Model','Pattern','Intervention','Image-seed pairs','Base agreement','View agreement','Class flips','JS divergence','Confidence pp'],[
(r['model'],r['pattern'],r['intervention'],r['n'],pct(r['base_agreement']),pct(r['agreement']),pct(r['flip']),
 f(r['js']),pp(r['conf_delta'])) for r in Q['simulation']])}

Agreement refers to nominal simulator commands. Low flip rate may instead reflect stable incorrect decisions. No inference about physical material deposition, operational safety or independent real-world shift follows from these renders.

[Calibration and risk–coverage curves](figures/reliability.png) · [Per-state intervention pairs](results/simulator_pairs.csv)
''')

def subset_delta(a,budget,k):
    x=eff[str(budget)].get('paired_difference',{}).get(k)
    return x['deltas'] if a==challenger and x else []

can_advance={}
for a in models:
    if a=='R18':continue
    d=valbest[a]['paired']['R18']
    accept=v(a,metric='defect_accept')-v('R18',metric='defect_accept')
    compatible=sum(g>=0 and i>=0 for g,i in zip(subset_delta(a,2000,'all'),subset_delta(a,2000,'infill')))
    can_advance[a]=d['all']['mean']>=.01 and d['infill']['mean']>=.01 and d['line']['mean']>=-.01 and accept<=.01 and all(
        sum(x>0 for x in d[k]['deltas'])>=2 for k in ('all','infill')) and compatible>=2
promoted=[a for a,x in can_advance.items() if x]
lead=max(models,key=v)
infill_lead=max(models,key=lambda a:v(a,'infill'))
if promoted:
    leadgate=max(promoted,key=v)
    decision=f'{leadgate} cleared the practical classification and subset gates on the exposed cohort. Keep R18 as the reporting benchmark and weigh the measured compute and reliability trade-off before external deployment.'
else:
    decision='Retain full pretrained ResNet18 and its ensemble-confidence reliability policy as the reference. No alternative cleared the combined performance, seed, subset and directed-risk gates.'

contrast=[]
for a in ('DeiT','Swin','Mobile','M02'):
    if a in models:
        diff=valbest[a]['paired']['R18']
        contrast.append([a,*[pp(diff[k]['mean']) for k in ('all','line','infill')],pp(v(a,metric='defect_accept')-v('R18',metric='defect_accept')),
                         can_advance[a]])
compact_text=' '.join(f'{a} differed from Mobile by {pp(valbest[a]["paired"]["Mobile"]["all"]["mean"])} overall points and '
                     f'{pp(valbest[a]["paired"]["Mobile"]["infill"]["mean"])} infill points. '
                     f'It led Mobile on {sum(x>0 for x in valbest[a]["paired"]["Mobile"]["all"]["deltas"])}/3 overall seed pairs.'
                      for a in ('DeiT','M02') if a in models and 'Mobile' in models)
eff_text=' '.join(f'{b}: {pp(x["paired_difference"]["infill"]["mean"])} points.'
                  for b,x in eff.items() if 'paired_difference' in x)
pretrained_text=' '.join(
    f'{a} changed overall F1 by {pp(valbest[a]["paired"]["R18"]["all"]["mean"])} pp and infill by '
    f'{pp(valbest[a]["paired"]["R18"]["infill"]["mean"])} pp versus R18. '
    f'Overall improved on {sum(x>0 for x in valbest[a]["paired"]["R18"]["all"]["deltas"])}/3 paired seeds.'
    for a in ('DeiT','Swin') if a in models)
convergence_text=' '.join(
    f'{a} vs R18 changed from {pp(v(a,h=360)-v("R18",h=360))} pp at 360 to '
    f'{pp(v(a,h=1440)-v("R18",h=1440))} pp at 1,440 on overall F1.'
    for a in ('M02','DeiT','Swin') if a in models)
subset_text=(f'{challenger} led R18 on infill in {sum(x>0 for x in subset_delta(challenger,2000,"infill"))}/3 '
             'subset draws at 2,000 images and 1,440 matched updates.')
compute_text=(f'At batch 1, {challenger} used {cost[challenger]["1"]["gpu_ms"]:.2f} ms of warmed GPU time '
              f'and {cost[challenger]["1"]["end_to_end_ms"]:.2f} ms end to end, versus '
              f'{cost["R18"]["1"]["gpu_ms"]:.2f} and {cost["R18"]["1"]["end_to_end_ms"]:.2f} ms for R18.')
report('FINAL_ARCHITECTURE_DECISION',f'''
# Final architecture decision

**{decision}** {lead} led mean overall F1 and {infill_lead} led mean infill F1 at the validation-selected checkpoints. These comparisons use a previously exposed development cohort.

{md(['Arm versus R18','Overall pp','Line pp','Infill pp','Defective→Good pp','Passes advancement gate'],contrast)}

1. **Fully pretrained Transformers.** {pretrained_text} The practical criteria and seed intervals are in the architecture comparison.
2. **Compact models.** {compact_text} Interpret these results alongside measured batch-1 and batch-64 latency and peak memory. Parameter count alone is insufficient.
3. **Longer training.** {convergence_text} This shows whether the relative ranking depended on duration under the chosen recipes. Phase 8C compares pretrained systems and does not isolate the Phase 8B attention-versus-static effect.
4. **Image efficiency.** For {challenger} versus R18 the infill effects at matched image budgets were {eff_text} The same real-count and synthetic-count pairing supports this mixture only.
5. **Consistency.** {subset_text} The gate also requires gains under paired seeds and limits directed-risk harm.
6. **Practical compute.** {compute_text} The additional batch-64 and memory measurements bound the hardware trade-off. No deployment-side latency requirement was supplied.

No further architecture search was launched. Provenance remains unresolved. No official test images were opened.
''')

report('PUBLICATION_SIGNIFICANCE',f'''
# Publication significance

| Question | Phase 8A and 8B evidence | Phase 8C interpretation |
| --- | --- | --- |
| Attention versus static mixing | Phase 8A found that the earlier MLP pooled before mixing. Phase 8B matched grids and capacity and found no primary infill gain from attention. | Retain the Phase 8B comparison as the direct experimental contribution. Phase 8C's pretrained arms do not isolate adaptive mixing. |
| Spatial detail | The 14 × 14 versus 4 × 4 intervention originated from one Layer3 tensor. Mean infill effects were −0.34 pp with attention and +0.15 with static mixing. | Phase 8C holds the earlier coarse M02 design and tests convergence and transfer. It does not retest the grid intervention. |
| Image efficiency | Phase 8B M02 beat coarse static for infill on all three draws at 500 and 1,000 images, while full R18 led every budget on mean infill. | Matched 1,440-update curves compare {challenger} and R18 at matched real and synthetic counts. A different result may reflect pretraining and recipe, rather than attention alone. |
| Compact trade-offs | M02's parameter advantage was verified. | Measured batch-1 and batch-64 GPU and end-to-end latency, F1 and peak memory expose the actual trade-off. Hardware-specific measurements are distinct from architecture-size claims. |
| Pattern limitations | The historical 4 × 4 Transformer gained on infill in all three pairs against pooled controls. Phase 8B did not reproduce the gain against same-grid controls. | Line and infill, directional errors and seed differences remain separate outcomes. Classification uses nominal command-region labels. |
| Predictive reliability | Prior phases established comparative nominal selective behavior and separate calibration. | Temperature scaling and ensembling are existing methods. Their measured benefits or harms here relate to shared labels and workloads on the exposed roster. |
| Controlled simulation | Held mesh pairs support controlled palette and zoom tests. | Added comparisons across pretrained systems without new simulated data or human-observed physical labels. |

The manuscript's strongest claim is the matched comparative experiment on resolution, mixing and training budget combined with reliability and explicit provenance limits. Novel architecture families and calibration methods were not introduced. Kelly et al. provide the source task and architecture precedent, while Zhang et al. report Transformer-based cross-material monitoring under a different protocol. Their claims and metrics do not permit direct state-of-the-art comparisons. DeiT, Swin and MobileNetV3 are established approaches, and temperature scaling is a standard calibration baseline. Novelty for the exact empirical comparison remains unverified. [Kelly et al.](https://doi.org/10.1002/adfm.202424553) · [Zhang et al.](https://doi.org/10.1016/j.aei.2026.104323) · [DeiT](https://proceedings.mlr.press/v139/touvron21a.html) · [Swin](https://arxiv.org/abs/2103.14030) · [MobileNetV3](https://arxiv.org/abs/1905.02244) · [Calibration](https://proceedings.mlr.press/v70/guo17a.html)

There is no evidence of independent printing-run generalization, physical ground-truth extrusion labels, human ambiguity rates, or operational safety. Report pretraining, duplicate-screening and source exposure limits. A finding can be useful with a bounded empirical scope even if the best method remains conventional.
''')

unique_runs={(r['model'],r['recipe'],r['pool'],r['budget'],r['seed']):float(r['seconds']) for r in hist}
total=sum(unique_runs.values())
report('EXECUTIVE_SUMMARY_FOR_CHATGPT',f'''
# Phase 8C executive summary

{decision} Across validation-selected checkpoints, {lead} scored highest on overall F1 at {f(v(lead))} and {infill_lead} scored highest on infill at {f(v(infill_lead,'infill'))}. R18 scored {f(v('R18'))} overall and {f(v('R18','infill'))} infill. The six Phase 8B Adam replays reproduced all validation logits exactly. The new AdamW recipes were selected by two equal-budget seed-51 screens. Primary comparisons use 360, 720 and 1,440 matched updates, with validation-gated extension and separate validation-selected results.

{challenger} and R18 were compared at four task-image budgets, three disjoint subset draws and two optimizer seeds. Confidence and temperature scaling used the 600-image calibration set. Held palette and zoom reused 107 geometries. Inference timing separates rounded warmed GPU and end-to-end measurements. The official test remained reserved and the test of physical/run-level generalization is still out of scope. This was the final bounded architecture investigation.
''')

names=[('Pretraining audit','PRETRAINING_AUDIT'),('Convergence','CONVERGENCE_RESULTS'),
       ('Matched pretrained comparison','PRETRAINED_ARCHITECTURE_COMPARISON'),('Compact models','COMPACT_MODEL_COMPARISON'),
       ('Data efficiency','DATA_EFFICIENCY_RESULTS'),('Reliability and Blender interventions','RELIABILITY_RESULTS'),
       ('Final architecture decision','FINAL_ARCHITECTURE_DECISION'),('Publication significance','PUBLICATION_SIGNIFICANCE'),
       ('Executive handoff','EXECUTIVE_SUMMARY_FOR_CHATGPT')]
idx='\n'.join(f'- [{a}]({b}.md)' for a,b in names)
report('MASTER_PHASE8C_REPORT',f'''
# Master Phase 8C report

**{decision}**

{md(['Arm','Selected recipe','Selected updates by seed','Overall F1','Line F1','Infill F1'],[
(a,recipes[a],', '.join(map(str,selected_steps(a))),*[f(v(a,k)) for k in ('all','line','infill')]) for a in models])}

Results are three-seed means on the 2,000 real images previously opened in Phase 8B. Use them as exposed development comparisons. Phase 8C matched data order at 360, 720 and 1,440 steps, separated validation-based convergence, and measured compact-model costs. The analysis used separate 600-image validation and calibration partitions. The official reserved test was untouched. Available weights passed strict verification, and no architecture was silently substituted.

There are {len(unique_runs)} fit histories including compatible replays, the two-recipe screens and paired efficiency fits. Summed timed pipelines were approximately {total/3600:.3f} hours against the 12 GPU-hour soft budget. These times include validation and checkpoint writes. Initial DNS failures were recovered through the authorized weight download. The study requires no physical printer or reviewers, and does not establish printing-run generalization.

[Frozen protocol](FROZEN_PROTOCOL.md) · [Progress](PHASE8C_PROGRESS.md)

{idx}
''')

def compute_plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    for ax,k in zip(axs,('all','infill')):
        for a in models:
            xx=cost[a]['1']['end_to_end_ms']
            yy=v(a,k)
            ax.scatter(xx,yy,s=42)
            ax.annotate(a,(xx,yy),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set(xlabel='Batch-1 end-to-end latency (ms)',ylabel='Nominal macro F1',
               title='Overall real' if k=='all' else 'Real infill')
        ax.margins(.22,.2)
    fig.savefig(R/'figures/compute_tradeoff.png',dpi=160)
    plt.close(fig)
compute_plot()
print('Phase 8C reports complete')
