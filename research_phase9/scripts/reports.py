"""Create Phase 9 reports from frozen results."""
from statistics import median
import numpy as np
from analysis import R,j,csv_read
E=j('results/eligibility.json');P=j('results/compute_pilot.json');T=j('results/estimates.json')
A=j('results/adaptive.json')['policies'];L=j('results/latency.json');F=j('results/pareto.json')
S=j('results/study.json');LOCK=j('configs/evaluation_lock.json');C=j('configs/protocol.json')
models=list(C['models']);scale=S['scaling'];budgets=list(scale);largest=str(LOCK['largest_complete'])
source=S['source'];held=S['simulation'];rel=S['reliability']
def report(name,body):
    (R/f'{name}.md').write_text(body.strip()+'\n',encoding='utf-8')
def md(h,body):
    return '\n'.join('| '+' | '.join(map(str,x))+' |' for x in [h,['---']*len(h),*body])
def f(x):return f'{float(x):.3f}'
def pct(x):return f'{100*x:.1f}%'
def pp(x):return f'{100*x:+.2f}'
def points(d):return pp(d['mean'])+' ['+', '.join(pp(x) for x in d['interval'])+']'
def number(v):return f'{int(v):,}'
def outcome(a,b,k='all',metric='f1',mode='selected'):
    return scale[b][mode]['by_model'][a][k][metric]
def tri(a,b,mode='selected'):
    return [f(outcome(a,b,k,mode=mode)) for k in ('all','line','infill')]
def strongest(b):
    return max(('R18','Mobile'),key=lambda a:outcome(a,b))
def fit_rows(a,n):
    return [v for k,v in LOCK['runs'].items() if k.startswith(f'{a}_scale_{n}_')]

report('FULL_DATASET_ELIGIBILITY_AUDIT',f'''
# Full dataset eligibility audit

{md(['Stage','Files'],[
('Official train release',number(E['counts']['official_train'])),
('Excluded protected ID or exact content',number(E['counts']['protected_exact'])),
('Additional known exact-group records removed',number(E['counts']['known_exact_group'])),
('Unreadable under earlier complete decode audit',number(E['counts'].get('unreadable',0))),
('Eligible',number(E['eligible']))])}

The full archived manifest was processed in a train-only pass. Protected sets include tracked validation, calibration and development rosters plus a conservative exclusion of the entire original project train subset. Matching uses ID, raw SHA and decoded SHA. Train IDs flagged in the prior release-level exact-group audit were removed, including documented cross-reserved groups. Readability comes from the complete earlier decode census. Files opened for Phase 9 fitting were checked against their stored SHA and decoded. The official test was not opened.

{md(['Source','Pattern','Nominal label','Eligible','Natural share'],[
[*key.split('/'),number(n),pct(n/E['eligible'])] for key,n in E['natural_strata'].items()])}

B01 retains all {E['archived_4k_retained']:,} ranked Phase 8C subset-82001 images. B02–B05 are master prefixes balanced over domain, pattern and nominal class to rounding. The full B06 catalogue is a superset with natural frequencies and a different composition. The release consists of processed and augmented images. Exact and perceptual checks cannot resolve printing runs or augmentation parents.

[Composition ledger](results/composition.csv) · [Nested roster](manifests/nested_balanced.csv.gz) · [Ordered full-catalogue IDs](manifests/full_eligible_ids.csv.gz)
''')

fit_seconds=sum(v['seconds'] for v in LOCK['runs'].values() if not v['archive'])
report('COMPUTE_FEASIBILITY_REPORT',f'''
# Compute feasibility

The pre-fit pilot used {P['gpu']} with {P['gpu_total']/2**30:.1f} GiB VRAM and {P['gpu_free']/2**30:.1f} GiB free, {P['ram_total']/2**30:.1f} GiB host RAM, {P['ram_available']/2**30:.1f} GiB free and {P['free_disk']/2**30:.1f} GiB free storage. PyTorch {P['torch']} used CUDA {P['cuda']}. The first pilot failed on an optimizer keyword and was corrected before fits.

The pilot decoded and hash-verified {P['jpeg_sha_images_per_s']:.0f} JPEG files/s. Contiguous upload measured {P['upload_images_per_s']:.0f} images/s. Native uint8 arrays avoid repeated JPEG decode. Balanced prefixes are cached and placed in GPU memory. A full-catalogue array needs {T['full']['cached_bytes']/2**30:.1f} GiB and exceeds free VRAM and RAM. The separate full stage uses disk-backed minibatches and incurs CPU/disk staging. Its pilot estimate is a lower bound.

{md(['Budget','Updates','Decoded cache GiB','Pilot JPEG seconds','R18 three-seed GPU h','Mobile GPU h','Swin GPU h'],[
(b,v['steps'][-1],f(v['cached_bytes']/2**30),f(v['read_sha_decode_seconds']),
 *[f(v['gpu_h_by_architecture_3seeds'][a]) for a in models]) for b,v in T.items() if b!='source'])}

The source-study estimate was {T['source']['gpu_hours_total']:.3f} GPU-hours. New completed fit pipelines sum to {fit_seconds/3600:.3f} wall-clock hours including validation and serialization. The soft allocation was 24 GPU-hours. Periodic snapshots record model, optimizer, RNGs, data order, elapsed time, accumulated loss and update. The resume path preserves the prior generation on stages started with the hardened runner. The exact continuation commands remain available.

[Resource pilot](results/compute_pilot.json) · [Forecast ledger](results/estimates.json) · [Resume commands](scripts/REPRODUCE.md)
''')

all_rows=[];contrasts=[]
for b,rs in scale.items():
    for mode,entry in rs.items():
        for a in models:
            all_rows.append([b,mode,a,*tri(a,b,mode),pct(outcome(a,b,metric='accuracy',mode=mode)),
                           pct(outcome(a,b,metric='defect_accept',mode=mode)),pct(outcome(a,b,metric='good_flag',mode=mode))])
        if mode=='selected':
            for a,pair in entry['paired'].items():
                for k,v in pair.items():contrasts.append([b,a,k,*[pp(x) for x in v['deltas']],points(v)])
report('ARCHITECTURE_SCALING_RESULTS',f'''
# Architecture scaling

Validation chose checkpoints on a disjoint 600-image cohort. Every locked checkpoint scores the exposed 2,000-image cohort. The three seeds share the same memberships and update-level order at each budget. AdamW uses the inherited Phase 8C recipes. Four compatible Phase 8C R18/Swin 4K fits were reused and new runs completed the 4K comparison.

{md(['Fit images','Matched step or selected','Arm','Overall F1','Line F1','Infill F1','Accuracy','Defective→Good','Good→defect'],all_rows)}

{md(['Fit count','Swin minus','Nominal slice','Seed 51 pp','Seed 52 pp','Seed 53 pp','Mean pp [95% seed interval]'],contrasts)}

Paired intervals describe optimizer-seed variation at fixed image IDs. They do not include printing-run variation. Per-class precision, recall and F1 and full confusion matrices are exported. Matched-step comparisons hold total exposures fixed. Validation-selected comparisons may choose different horizons. At fixed updates, changing fit budgets also changes repetitions.

## Duplicate-sensitive checks

{md(['Fit images','Exclude dHash radius','Remaining','Line','Infill','Overall F1 ordering'],[
(n,q,data['n'],data['cohorts']['line'],data['cohorts']['infill'],
 ' > '.join(sorted(data['by_model'],key=lambda a:data['by_model'][a]['all'],reverse=True)) if 'by_model' in data else 'too sparse')
for n,sets in S['duplicate_sensitivity'].items() for q,data in sets.items()])}

Each fit budget uses an identical retained evaluation mask across architectures. A shared hash proximity does not prove shared acquisition. Thresholds were fixed before scoring the new fits. The official test stayed untouched.

[Scaling figure](figures/scaling.png) · [Paired effect intervals](figures/scaling_effects.png) · [Per-class metrics](results/cohort_metrics.csv)
''')

rc={'real3':(3000,0),'real6':(6000,0),'mixed6':(3000,3000),'syn9':(3000,6000),'real9':(6000,3000)}
src=[];effects=[]
for a in ('R18','Swin'):
    for k,v in source[a]['arms'].items():
        src.append([a,k,*rc[k],*[f(v[z]['mean']) for z in ('all','line','infill')],
                     ', '.join(f(x) for x in v['infill']['subset_means'])])
    for label,v in source[a]['contrasts'].items():
        effects.append([a,label,pp(np.mean(v['all'])),*[pp(np.mean(t)) for t in v['infill']],pp(np.mean(v['infill']))])
a_equiv=source['Swin']['arms']['mixed6']['infill']['mean']-source['R18']['arms']['real6']['infill']['mean']
b_equiv=source['Swin']['arms']['real3']['infill']['mean']-source['R18']['arms']['real6']['infill']['mean']
report('REAL_SYNTHETIC_DATA_EFFICIENCY',f'''
# Real and official synthetic efficiency

R18 and Swin use 720 updates on two file-disjoint subset masters and two paired seeds each. Class and pattern are balanced per source. The 3K source pools are nested in their 6K counterparts.

{md(['Model','Arm','Real','Synthetic','Overall F1','Line F1','Infill F1','Infill by subset draw'],src)}

{md(['Model','Contrast','Overall mean pp','Infill draw 1 pp','Infill draw 2 pp','Infill mean pp'],effects)}

The equal-total comparison substitutes 3K official synthetic for 3K real. The other rows vary one source while holding the other fixed. Source-specific exposure counts differ with the mixture because total updates match. These are descriptive comparisons of within-release source counts.

Swin with 3K real plus 3K synthetic differed from R18 with 6K real only by **{pp(a_equiv)} points** on infill F1. Swin with 3K real only differed by **{pp(b_equiv)} points**. These point estimates do not establish a real-label equivalence margin or reduced independent acquisition needs.
''')

cost=[]
for b in budgets:
    for a in models:
        r=fit_rows(a,b)
        chosen=sorted(r,key=lambda x:x['seed'])
        cost.append([b,a,', '.join(str(v['selection']) for v in chosen),
                     ', '.join(number(min(int(b),v['selection']*64)) for v in chosen),
                     f(median(v['seconds'] for v in r)),f(max(v['peak_mib'] for v in r))])
previous=j('configs/phase8c_benchmark.json')
report('CONVERGENCE_AND_COMPUTATIONAL_COST',f'''
# Convergence and computational cost

{md(['Fit roster','Arm','Validation-selected steps (51/52/53)','Unique images reached at selected steps','Median fit seconds','Max allocated MiB'],cost)}

The 100K roster completes its first pass after 1,563 fixed minibatches. A checkpoint at 1,440 updates has seen 92,160 unique images, and 720 sees 46,080. The 2,160-update comparison covers all 100K. Fit times include validation and checkpointing. Four compatible 4K records retain Phase 8C timing. The inherited recipes use no additional per-architecture search. The 2,000 previously exposed images had no role in selection.

{md(['Arm','Fitted parameters','MACs/image','Measured standalone mean e2e b1 ms','Median b1 ms','P95 ms'],[
(a,number(previous[a]['params']),number(previous[a]['macs']),f(L[a]['mean_ms']),f(L[a]['median_ms']),f(L[a]['p95_ms'])) for a in models])}

MACs and parameter counts come from verified Phase 8C architecture measures. Phase 9 timing uses the archived-checkpoint panel with identical architecture operators. It includes decode, normalization, transfer and host synchronization on this workstation.
''')

route_rows=[];controls=[]
for a,r in A.items():
    k=r['metrics']
    if r['type'] in ('standalone','cascade','routing_sensitivity','ensemble'):
        route_rows.append([a,r['type'],pct(r['escalation']),f(k['all']['f1']),f(k['infill']['f1']),pct(k['all']['defect_accept']),
                 r['corrected'],r['worsened'],*[pct(r['class_escalation'][z]) for z in ('good','under','over')],
                 *[pct(r['pattern_escalation'][z]) for z in ('line','infill')]])
    elif r['type']=='oracle':
        base=a.split('_')[0];target=a.rsplit('_',1)[1]
        rr=A[f'{base}_random_{target}']['replicates']['all']
        controls.append([base,target,pct(r['escalation']),*[f(x) for x in rr],f(k['all']['f1']),f(k['infill']['f1'])])

report('ADAPTIVE_INFERENCE_RESULTS',f'''
# Adaptive CNN–Transformer inference

Use compatible seed-51 Phase 8C validation-selected checkpoints before fitting Phase 9 models. Every arm used the same 2,000 fit IDs, validation roster and development images. Existing archived predictions were reused. Mobile's missing calibration logits were recovered from its verified checkpoint. Positive scalar temperatures use 600 separate real calibration images. For each CNN and escalation target, confidence, entropy and margin thresholds are selected on calibration only. Select the signal by calibration macro F1. Every signal and achieved evaluation escalation is shown.

{md(['Policy','Type','Achieved route','Overall F1','Infill F1','Defects→Good','Corrected','New errors',
      'Good route','Under route','Over route','Line route','Infill route'],route_rows)}

Escalation replaces the CNN probability vector with Swin's vector. Standalone ensembles average both calibrated vectors. Corrected and new errors are relative to the first CNN's original class on escalated images.

{md(['First model','Target %','Matched achieved rate','Random p2.5 F1','Random median','Random p97.5','Oracle overall F1','Oracle infill F1'],controls)}

The random summary uses 100 seeded masks per target at the selected route's achieved count. The label-informed oracle prioritizes correctable errors and provides a bound on attainable accuracy given the two model predictions and route count. Its macro F1 is descriptive and need not be the F1 optimum. The oracle is unavailable at inference. Detailed per-image probabilities and outcomes are retained.

[Routing predictions](results/routing_predictions.csv.gz) · [Accuracy and latency](ACCURACY_LATENCY_PARETO_ANALYSIS.md)
''')

pareto_rows=[]
for name,v in L.items():
    a=A[name];k=a['metrics']
    pareto_rows.append([name,f(k['all']['f1']),f(k['infill']['f1']),f(v['mean_ms']),f(v['median_ms']),f(v['p95_ms']),
                        pct(v['actual_escalation']),pct(v['routing_agree']),'yes' if name in F['frontier'] else ''])
operating=F['operating_candidates']
adv='; '.join(operating) or 'None'
report('ACCURACY_LATENCY_PARETO_ANALYSIS',f'''
# Accuracy–latency Pareto analysis

Measure actual sequential batch-1 execution for standalone, ensemble, calibration-selected and random policies on 120 images, 20 per nominal pattern/class cell. Randomize policy order per image. Each evaluation decodes once, normalizes, transfers and runs the first network with synchronized host probabilities. Selective policies compute the route on those probabilities and call Swin only for escalated inputs. No oracle timing is reported. F1 refers to the full 2,000-image analysis, while measured latency and realized routing rates refer to the fixed timing panel. Archived and timed routes are compared because the batch execution can change rounding.

{md(['Policy','Overall F1','Infill F1','Mean ms','Median ms','P95 ms','Timed route','Route agreement','Pareto'],pareto_rows)}

The nominal Pareto set maximizes overall macro F1 and minimizes mean latency among measured policies. The practical tolerance screen is descriptive and was articulated after the archived-prediction analysis. It uses 20% mean saving versus Swin, at most 0.5 point overall or infill F1 loss, and at most 1 point extra defective-to-Good errors. It does not change the calibration-selected thresholds or establish noninferiority. Candidate points passing the screen are **{adv.replace(';',' /')}**.

{md(['Selected cascade','Paired 95% image F1 interval vs Swin, overall pp','Infill pp'],[
(k,'['+', '.join(pp(x) for x in v['all'])+']','['+', '.join(pp(x) for x in v['infill'])+']')
for k,v in F['paired_image_intervals'].items()])}

These paired bootstrap intervals condition on the archived checkpoints and fixed evaluated images. The mean latency is useful for throughput comparisons, and the P95 captures escalation overhead and system jitter. Real workloads, drift and unseen printing runs are not covered.

[Measured Pareto plot](figures/accuracy_latency.png) · [Raw individual timings](results/latency_samples.csv)
''')

rel_rows=[]
for tag,v in rel.items():
    for k in ('raw','scaled'):
        rel_rows.append([tag,k,*[f(v[k][m]) for m in ('nll','brier','ece','aurc')]])
cal_rows=[]
for tag,v in rel.items():
    if tag.endswith('ensemble'):
        for target,q in v['referral'].items():
            cal_rows.append([tag,target,*[pct(q[k]) for k in ('coverage','acted_error','defect_accept','good_flag')],
                 *[pct(q['referral_class'][k]) for k in ('good','under','over')],
                 *[pct(q['referral_pattern'][k]) for k in ('line','infill')]])
ar=[]
for a in operating:
    r=A[a]
    x=r['referral']['0.8']
    ar.append([a,*[f(r['reliability'][k]) for k in ('nll','brier','ece','aurc')],
                pct(x['coverage']),pct(x['acted_error']),pct(x['defect_accept']),pct(x['good_flag'])])
report('RELIABILITY_AND_CALIBRATION',f'''
# Reliability and calibration

Fit one positive scalar temperature per checkpoint on the 600-image calibration set. Ensembles average probabilities across seeds. ECE uses ten equal-width bins and Brier uses the summed three-class squared error. Risk–coverage uses the final maximum confidence. Referral decisions lock calibration quantiles. The false rejection/acceptance comparison separately applies Good-probability operating thresholds estimated on calibration Good images.

{md(['Arm','Probability setting','NLL','Brier','ECE','AURC'],rel_rows)}

{md(['Ensemble','Cal. coverage','Eval. coverage','Acted error','Defects accepted','Good flagged',
      'Good referral','Under referral','Over referral','Line referral','Infill referral'],cal_rows)}

{md(['Archived cascade','NLL','Brier','ECE','AURC','Coverage at 80% target','Acted error','Defects accepted','Good flagged'],ar)}

Cohort labels are nominal commands. The denominator for defective acceptance includes all nominal defect images, including referrals. The acceptance/rejection curves do not measure operational harm or independent real-world transfer. See the complete policy results and per-seed data.

[Risk–coverage and false rejection plots](figures/reliability.png) · [Detailed calibration and errors](results/study.json)
''')

def sim_average(arm,budget,view,metric):
    q=[r for r in held if r['model']==arm and str(r['budget'])==budget and r['view']==view]
    return sum(r['n']*r[metric] for r in q)/sum(r['n'] for r in q)
report('ROBUSTNESS_RESULTS',f'''
# Controlled simulation robustness

Reused 107 held geometry states, 19 bakes and their matched base, palette and zoom views. Input resizing is common. Palette preserves the projection of the held mesh. Zoom changes the projection while retaining world geometry. Group results by mesh and bake. Pairs repeat across seeds and do not create independent simulations.

{md(['Model','Budget','Pattern','Intervention','Pairs','Base agreement','View agreement','Class flips','JS divergence','Confidence pp'],[
(v['model'],v['budget'],v['pattern'],v['view'],v['n'],pct(v['base_agreement']),pct(v['agreement']),
 pct(v['flip']),f(v['js']),pp(v['conf_delta'])) for v in held])}

Swin's mean palette flip rate was {pct(sim_average('Swin','10000','held_palette','flip'))} at 10K and {pct(sim_average('Swin',largest,'held_palette','flip'))} at {int(largest)//1000}K. Agreement after the palette change was {pct(sim_average('Swin','10000','held_palette','agreement'))} and {pct(sim_average('Swin',largest,'held_palette','agreement'))}, respectively. Agreement is with the nominal Blender command. Consistency under palette is useful alongside agreement and geometry sensitivity. Differences across training budgets do not validate simulated deposition as physical ground truth.

[Paired interventions with bake IDs](results/simulator_pairs.csv)
''')

strong=strongest(largest)
Fels=scale[largest]['selected']['paired'][strong]
advances=(Fels['all']['mean']>=.01 and Fels['infill']['mean']>=.01
          and min(sum(x>0 for x in Fels[k]['deltas']) for k in ('all','infill'))>=2
          and outcome('Swin',largest,metric='defect_accept')<=outcome(strong,largest,metric='defect_accept')+.01
          and all('by_model' in v and v['by_model']['Swin']['all']>=v['by_model'][strong]['all']
                  for v in S['duplicate_sensitivity'][largest].values()))
perf=f"Swin {'cleared' if advances else 'did not clear'} the large-budget development advancement gate."
rname=min(operating,key=lambda k:L[k]['mean_ms']) if operating else None
routing_note=(f"{rname} is the fastest cascade passing the descriptive tolerance screen. "
              f"It reached {f(A[rname]['metrics']['all']['f1'])} overall F1 "
              f"at {L[rname]['mean_ms']:.2f} ms mean and {L[rname]['p95_ms']:.2f} ms P95, "
              f"compared with {f(A['Swin']['metrics']['all']['f1'])}, {L['Swin']['mean_ms']:.2f} ms and "
              f"{L['Swin']['p95_ms']:.2f} ms for standalone Swin." if rname else
              'No measured cascade cleared the descriptive tolerance screen.')
differences=[(n,strongest(n),pp(scale[n]['selected']['paired'][strongest(n)]['all']['mean']),
              pp(scale[n]['selected']['paired'][strongest(n)]['infill']['mean'])) for n in budgets]
completed=', '.join(f'{int(n)//1000}K' for n in budgets)
missing=[n for n in C['budgets'] if str(n) not in budgets]
gate_notes=[]
for b in (25000,50000):
    if (R/f'configs/gate_{b}.json').exists():
        g=j(f'configs/gate_{b}.json')
        gate_notes.append(f'{b:,}: {g["strong_cnn"]} was the validation comparator, Swin delta {pp(np.mean(g["delta"]))} pp, gate '+('open' if g['advance'] else 'closed')+'.')
scope=('Balanced budgets without completed runs: '+', '.join(number(v) for v in missing)+'. ' if missing else
       'All five balanced budgets were completed. ')
scope+=('The separately reported full natural-mixture training study was completed.' if S['full_natural'] else
        'The full eligible natural-composition roster is materialized. The full natural-mixture fits were deferred to a separate disk-backed run because this stage changes the source and class composition.')
report('FINAL_METHODOLOGY_CANDIDATES',f'''
# Final methodology candidates

**{perf}** The largest completed balanced budget was {number(largest)} images. The strongest CNN was {strong}. Swin minus that CNN was {points(Fels['all'])} points overall and {points(Fels['infill'])} points in infill. Swin's defective-to-Good rate changed by {pp(outcome('Swin',largest,metric='defect_accept')-outcome(strong,largest,metric='defect_accept'))} points. These are comparisons on previously exposed release-train images.

{md(['Balanced budget','Strongest CNN','Swin overall pp','Swin infill pp'],differences)}

**Accuracy-first candidate.** Keep Swin conditional on those fit budgets and sensitivity analyses that show a practical benefit. Keep the strongest standalone CNN at each budget as the comparison reference.

**Latency-first candidate.** ResNet18 has the lowest measured standalone mean latency in the archived-checkpoint panel. MobileNetV3 remains a separate accuracy and compute comparison.

**Adaptive candidate.** {routing_note} Its threshold is a candidate for later controlled evaluation. The policy analysis uses archived 2K checkpoints and cannot establish identical gains for a larger trained model or independent runs.

{scope} {' '.join(gate_notes)} Follow the exact resume commands for a future separately reported study. The official test was reserved. No publication methodology or external deployment was finalized.
''')

report('RESEARCH_NOVELTY_ASSESSMENT',f'''
# Research significance and prior work

| Question | Phase 9 evidence |
| --- | --- |
| Does Swin consistently outperform both CNNs? | {perf} Inspect all paired seeds and the comparator changes across budgets. |
| Does the advantage persist with more fitting images? | Completed balanced budgets are {completed}. The largest-budget overall difference versus the strongest CNN is {points(Fels['all'])} points. |
| Can it use fewer real labels? | Swin 3K real only versus R18 6K real only changed infill by {pp(b_equiv)} points. Source-mix comparisons and two draws do not establish equivalence or reduced acquisition. |
| Does it improve infill and defect acceptance? | Largest-budget infill difference is {points(Fels['infill'])} points. Defect acceptance and Good flag rates must be read with class and pattern metrics. |
| Does accuracy justify compute? | Swin standalone used {L['Swin']['mean_ms']:.2f} ms average versus {L['R18']['mean_ms']:.2f} for R18. The measured differences leave a workload-dependent choice. |
| Can adaptive inference preserve performance and reduce latency? | {routing_note} Paired image uncertainty and tail latency bound the claim. |
| What extends Kelly et al.? | Balanced architecture scaling, source-factor contrasts, actual two-stage routing and matched simulator interventions on the source release. Nominal labels and dependence limits still apply. |

Kelly et al. established CNN-based extrusion assessment and correction on the source task. Zhang et al. already report Transformer-based cross-material monitoring. PRISMNet is prior work on uncertainty-aware bioprinting control. Confidence-triggered computation is established in early-exit networks and black-box model cascades. The contribution here is the controlled comparison and measured trade-off for this extrusion benchmark. The architecture components, uncertainty methods and cascade mechanism are established. Novelty of the exact combination remains unverified. [Kelly et al.](https://doi.org/10.1002/adfm.202424553) · [Zhang et al.](https://doi.org/10.1016/j.aei.2026.104323) · [PRISMNet](https://doi.org/10.1016/j.addma.2026.105185) · [BranchyNet](https://arxiv.org/abs/1709.01686) · [FrugalML](https://proceedings.neurips.cc/paper_files/paper/2020/file/789ba2ae4d335e8a2ad283a3f7effced-Paper.pdf)

Wang et al. already demonstrate accuracy–compute gains for cascades of pretrained CNNs and vision Transformers on image benchmarks. AdaViT adapts computation within a Transformer, while the tested extrusion cascade gates a separate second model. Prior cascade work also shows that uncertainty in the first model and potential improvement from the second can diverge. The error-correction and new-error counts and the matched-rate oracle quantify that distinction here. None of these sources provides a directly paired extrusion benchmark for these results. [Wisdom of Committees](https://arxiv.org/abs/2012.01988) · [AdaViT](https://openaccess.thecvf.com/content/CVPR2022/papers/Meng_AdaViT_Adaptive_Vision_Transformers_for_Efficient_Image_Recognition_CVPR_2022_paper.pdf) · [Confidence-based cascade deferral](https://proceedings.neurips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf)

The report distinguishes measured comparative outcomes, mixed or underpowered source contrasts, and untested physical or deployment claims. It does not claim state of the art or independent printing-run generalization.
''')
report('EXECUTIVE_SUMMARY_FOR_CHATGPT',f'''
# Phase 9 executive handoff

The full train census gave 480,725 eligible files. Completed balanced scaling budgets were {completed}. {perf} At the largest completed budget Swin minus {strong} was {pp(Fels['all']['mean'])} overall and {pp(Fels['infill']['mean'])} infill macro-F1 points. Source-factor experiments compared R18 and Swin across two disjoint draws and two optimizer seeds.

{routing_note} The routes use compatible Phase 8C checkpoints and calibration-only thresholds. Low mean latency does not remove escalation tail cost. Palette and zoom remain controlled simulator diagnostics.

{scope} Keep the historical official test reserved. Previously exposed development images and missing run provenance constrain the claim. No final methodology was selected.
''')
refs=[('Eligibility','FULL_DATASET_ELIGIBILITY_AUDIT'),('Compute feasibility','COMPUTE_FEASIBILITY_REPORT'),
      ('Scaling','ARCHITECTURE_SCALING_RESULTS'),('Source efficiency','REAL_SYNTHETIC_DATA_EFFICIENCY'),
      ('Convergence and cost','CONVERGENCE_AND_COMPUTATIONAL_COST'),('Routing','ADAPTIVE_INFERENCE_RESULTS'),
      ('Measured Pareto trade-off','ACCURACY_LATENCY_PARETO_ANALYSIS'),('Reliability','RELIABILITY_AND_CALIBRATION'),
      ('Simulation robustness','ROBUSTNESS_RESULTS'),('Research significance','RESEARCH_NOVELTY_ASSESSMENT'),
      ('Candidates','FINAL_METHODOLOGY_CANDIDATES'),('Executive handoff','EXECUTIVE_SUMMARY_FOR_CHATGPT')]
links='\n'.join(f'- [{title}]({name}.md)' for title,name in refs)
report('MASTER_PHASE9_REPORT',f'''
# Master Phase 9 report

**{perf}** {routing_note}

{md(['Balanced training budget','Overall macro F1 R18','Mobile','Swin','Infill R18','Mobile','Swin'],[
(n,*[f(outcome(a,n)) for a in models],*[f(outcome(a,n,'infill')) for a in models]) for n in budgets])}

The 480,725 eligible files come from the verified archived train census. Phase 9 completed {len(LOCK['runs'])} fit records including compatible historical 4K runs and source contrasts. The protected evaluation is the 2,000 real images already opened in Phase 8C, with separate validation and calibration. Keep the official test reserved. Run or augmentation-parent independence remains unknown.

{scope}

{md(['Full natural-mixture arm','Overall macro F1','Line','Infill'], [
(a,*[f(q[k]) for k in ('all','line','infill')]) for a,q in S['full_natural'].items()]) if S['full_natural'] else ''}

[Frozen protocol](FROZEN_PROTOCOL.md) · [Progress and deferred experiments](PHASE9_PROGRESS.md)

{links}
''')
print('Phase 9 reports complete')
progress=R/'PHASE9_PROGRESS.md'
finish='## Completed and deferred scope'
log=progress.read_text(encoding='utf-8-sig')
if finish not in log:
    progress.write_text(log.rstrip()+'\n\n'+finish+'\n\n'
        f'- Completed balanced budgets {completed}, the 40 paired source fits, and locked inference for {len(LOCK["entries"])} checkpoints.\n'
        '- Completed archived routing, measured batch-1 latency, calibration and controlled Blender diagnostics.\n'
        f'- {scope}\n'
        '- The official test remained reserved. No final publication methodology was adopted.\n',encoding='utf-8')
