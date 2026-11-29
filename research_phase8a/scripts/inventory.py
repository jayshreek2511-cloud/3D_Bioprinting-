"""Build the experiment inventory, archived subgroup tables, and architecture diagram."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean,stdev
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R=Path(__file__).resolve().parents[1]
W=R.parent
def table(path):
    with path.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,list(rows[0]))
        out.writeheader()
        out.writerows(rows)
def md(header,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [header,['---']*len(header),*rows])
def report(name,text):
    (R/f'{name}.md').write_text(text.strip()+'\n',encoding='utf-8')

root_names=('research_audit','research_pilots','research_trials','research_phase4','research_phase5','research_phase6','research_phase7')
source=[]
for phase,d in enumerate(root_names,1):
    p=W/d
    for f in sorted((p if phase==7 else p/'reports').glob('*.md')):
        desc=f.read_text(encoding='utf-8-sig')
        source.append(dict(phase=phase,report=f.relative_to(W).as_posix(),lines=len(desc.splitlines()),
                           sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
write(R/'manifests/source_report_inventory.csv',source)

names={
 'B01':('Phase 3','Custom CNN','scratch','128','block3','128×16×16',0,'n/a','none',0,0,'n/a','RGB / 255; no block norm','flatten → Dense128 + dropout','4288067','4288067','4288067',.001),
 'B02':('Phase 3','ResNet18 full tune','torchvision ImageNet','128','layer4','512×4×4',0,'n/a','none',0,0,'n/a','ImageNet RGB; BN','global mean → linear','11178051','11178051','11178051',.0003),
 'B03':('Phase 3','DINOv2 ViT-S/14','official LVD-142M','128 → 126','none, patch stem 14×14','384×9×9 (patch grid)',81,384,'learned absolute, bicubic interpolation',6,12,1536,'ImageNet RGB; Pre-LN and final LN','normalized CLS → linear','22057731','1155','1155',.001),
 'B04':('Phase 3','Small CNN + Transformer','scratch','128','block3 + AvgPool2d','64×8×8',64,64,'learned absolute 1×64×64',4,2,128,'RGB / 255; Pre-LN','mean of encoded tokens → linear','113715','113715','113715',.001),
 'H01':('Phase 4','ResNet18 global pooling','torchvision ImageNet','128','layer4','512×4×4',0,'n/a','none',0,0,'n/a','ImageNet RGB; BN','global mean → linear','11258895','11258895','11178051',.0003),
 'H02':('Phase 4','ResNet18 + final Transformer','torchvision ImageNet','128','layer4','512×4×4',16,128,'learned absolute 1×16×128',4,1,256,'ImageNet RGB; BN and Pre-LN','mean of encoded tokens → linear','11459474','11459474','11377091',.0003),
 'H03':('Phase 4','ResNet18 + pooled residual MLP','torchvision ImageNet','128','layer4','512×4×4',0,'128 pooled feature','none',0,0,'512 hidden channel MLP','ImageNet RGB; backbone BN','global mean → projection + residual MLP → linear','11456658','11456658','11374275',.0003),
}
runs=table(R/'results/run_inventory.csv')
metrics=table(R/'results/subgroup_metrics.csv')
pairs=table(R/'results/paired_deltas.csv')
registry=[]
heads=['phase','architecture','pretraining','input_px','feature_layer','feature_map','spatial_tokens','embedding_dim',
       'position','attention_heads','depth','feedforward','normalization','pooling','total_parameters',
       'requires_grad_parameters','active_trainable_parameters','learning_rate']
for arm,v in names.items():
    selected=[r for r in runs if r['arm']==arm]
    registry.append(dict(arm=arm,**dict(zip(heads,v,strict=True)),
        seeds='42 43 44',optimizer='Adam',updates_by_seed=' '.join(x['updates'] for x in selected),
        data='6000 official train fit: 3000 real, 3000 official synthetic; 500 per domain/pattern/class',
        schedule=('6 epoch cap, batch 128, patience 3' if arm.startswith('B') else '360 fixed updates, batch 64, evaluate every 30'),
        checkpoint_selection=('best 1200-image overall development macro F1' if arm.startswith('B') else 'best 600-image real development macro F1'),
        evaluation=('1200 official development images' if arm.startswith('B') else 'same official development; separate Phase 3 authored render cohorts'),
        attention_sequence_length=82 if arm=='B03' else v[6],
        **{f'mean_{k}_macro_f1':mean(float(x['macro_f1']) for x in metrics if x['arm']==arm and x['cohort']==k)
           for k in ('all','real','synthetic','line','infill','real_line','real_infill')}))
write(R/'results/experiment_inventory.csv',registry)
synthetic=[]
for code in ('H01','H02','H03'):
    for seed in (42,43,44):
        blob=json.loads((W/'research_phase4/results'/f'{code}_synthetic_0.1_{seed}.json').read_text())
        for group,x in blob['scores'].items():
            if not group.startswith('p3_'):continue
            cm=x['confusion']
            f1=[2*cm[i][i]/max(1,sum(cm[i])+sum(row[i] for row in cm)) for i in range(3)]
            synthetic.append(dict(arm=code,seed=seed,cohort=group,n=x['n'],macro_f1=x['macro_f1'],
                  good_to_over=x['good_to_over'],defective_to_good=x['defective_to_good'],
                  **{f'{label}_{metric}':values[i] for metric,values in [('f1',f1),('precision',x['precision']),('recall',x['recall'])]
                     for i,label in enumerate(('good','under','over'))}))
write(R/'results/archived_render_metrics.csv',synthetic)
def metric(arm,k,field='macro_f1'):
    vals=[float(r[field]) for r in metrics if r['arm']==arm and r['cohort']==k]
    return f'{mean(vals):.3f}'
def interval(r):
    return f"{100*float(r['mean']):+.2f} [{100*float(r['lower']):+.2f}, {100*float(r['upper']):+.2f}]"
def deltas(a,b,groups,fields):
    return [[r['cohort'],r['metric'],*[f"{100*float(r[s]):+.2f}" for s in ('seed42','seed43','seed44')],interval(r)]
            for r in pairs if r['base']==a and r['candidate']==b and r['cohort'] in groups and r['metric'] in fields]
head=['Cohort','Metric','Seed 42','Seed 43','Seed 44','Mean [95% seed interval]']
report('TRANSFORMER_EXPERIMENT_INVENTORY',f'''
# Transformer experiment inventory

The archive contains two Phase 3 Transformer treatments and one Phase 4 Transformer treatment. Related controls are listed. Searches covered project scripts, configurations, checkpoints, results and phase reports. The public authors' saliency notebook uses CNN attribution methods. Historical attribution images and the Phase 7 ensemble do not add model-level attention experiments. The Phase 5 replay module contains copied H02 and H03 branches. Its executed records are E01/E02 and B–G controls, with no archived Phase 5 H-head fit. Phases 6–7 reuse B06. No confirmed runs used intermediate attention, genuine cross-attention, windowed attention, separate attention pooling, or a non-attention spatial token mixer.

{md(['ID','Backbone / head','Pretraining','Image input','Feature map','Spatial tokens / embed','Heads / depth / FFN'],
[(a,v[1],v[2],v[3],v[5],f'{v[6]} / {v[7]}',f'{v[9]} / {v[10]} / {v[11]}') for a,v in names.items()])}

B03 has 81 spatial tokens plus the CLS token, a 384-dimensional embedding, and pretrained interpolated learned absolute positions. The feature cache stores only final CLS vectors. B04 and H02 use learned absolute positions sized to the training grid, full attention, pre-normalization, dropout 0.1, default Transformer feed-forward ReLU, and post-encoder mean pooling. H03 averages spatially before a channel projection and 128→512→128 residual GELU MLP. It has no operation across spatial tokens. H02 uses a classifier after token mean. H01 is a linear classifier after final global average pooling.

{md(['ID','Total parameters','Requires grad','Active trainable','Adam LR','Updates 42 / 43 / 44'],
[(x['arm'],f"{int(x['total_parameters']):,}",f"{int(x['requires_grad_parameters']):,}",
f"{int(x['active_trainable_parameters']):,}",x['learning_rate'],x['updates_by_seed']) for x in registry])}

H-model totals include unused auxiliary heads left in the shared class. Although registered trainable, they receive no classification gradient. Active H01/H02/H03 heads have 1,539 / 200,579 / 197,763 parameters, plus the common 11,176,512-parameter backbone. B03 archives count only the fitted head. The total includes the verified 22,056,576-parameter frozen encoder. The original B06 is a long-budget single CNN and is the basis of the later ensemble reference.

{md(['ID','Official mixed','Real','Official synthetic','Line mixed','Infill mixed','Real line','Real infill'],[
[a]+[metric(a,k) for k in ('all','real','synthetic','line','infill','real_line','real_infill')] for a in names])}

All fits use the Phase 3 official-train manifest of 6,000 fit images and seeds 42–44. Phase 3 evaluates development macro F1 every epoch, with an epoch cap of six, batch 128 and patience three. Phase 4 H uses batch 64 and 360 fixed updates, selects the best real-development macro F1 at 30-step intervals, and also reports held, authored Phase 3 renders. The H artifact suffix “synthetic” is a generic tag. Samples included equal-sized eligible official real and official synthetic pools. The logged source exposure counts are in the run ledger. H combined-domain and cross-strata official results were reconstructed from compatible inference, since only aggregate cohort JSONs were saved.

The 21-row run ledger records both provenance and per-seed selection checkpoints. The per-class CSV includes F1, precision, recall and directed errors. Archived authored-simulation aggregates are separate from official synthetic classifications. An upstream checksum is recorded in the prior baseline report for each public pretrained weight. H sampler digests are absent from these historical result files. Numerical comparisons never assume unavailable per-draw logs.

[Experiment CSV](results/experiment_inventory.csv) · [Run ledger](results/run_inventory.csv) · [Per-class metrics](results/subgroup_metrics.csv) · [Archived authored-render metrics](results/archived_render_metrics.csv)
''')
report('PATTERN_SPECIFIC_TRANSFORMER_RESULTS',f'''
# Pattern-specific Transformer results

The Phase 3 CSVs supply image IDs and hard predictions. Phase 4 supplied H01–H03 checkpoints and aggregate scores. Phase 8A reconstructed H per-image decisions with archived checkpoints for the same 1,200 official development IDs. All 36 verification checks matched archived confusion matrices across four cohorts and nine checkpoints. No images from the reserved test were evaluated. The authored simulation rows retain their original separate cohorts and are not pooled into real estimates.

The following are candidate-minus-control differences in percentage points. F1 increases and directed error decreases are favorable. Real line and infill each contain 300 images. Intervals are descriptive t intervals over three paired training seeds. They do not estimate run-level uncertainty or adjust for retrospective subgroup comparisons.

## H02 versus H01 global pooling

{md(head,deltas('H01','H02',('real','real_line','real_infill'),('macro_f1','good_to_over','defective_to_good')))}

## H02 versus H03 pooled residual MLP

{md(head,deltas('H03','H02',('real','real_line','real_infill'),('macro_f1','good_to_over','defective_to_good')))}

## Real per-class F1

{md(['Arm','Cohort','Good','Under','Over'],[
[a,k]+[metric(a,k,f'{label}_f1') for label in ('good','under','over')]
for a in ('B01','B02','B03','B04','H01','H02','H03') for k in ('real','real_line','real_infill')])}

The strongest overlooked signal is directional consistency of H02 on real infill, positive in all three seeds against both controls. The descriptive interval clears zero against pooling and spans zero against H03. For real lines, H02 trails pooling in all three seeds. Overall gains are small and coexist with a higher mean defective-to-Good rate. The matched MLP is a pooled control and cannot identify attention as the cause of the infill signal. The real cohort supplied H checkpoint selection, and this subgroup review is retrospective. The result motivates a preregistered infill hypothesis rather than a subgroup superiority claim.

[Paired seed-level CSV, including all class F1 and Phase 3 contrasts](results/paired_deltas.csv) · [Replay verification](results/replay_checks.csv)
''')

def diagram():
    fig,ax=plt.subplots(figsize=(12,5),layout='constrained')
    ax.set_xlim(0,12)
    ax.set_ylim(0,5.4)
    ax.axis('off')
    architectures=[
      ('B04','128 px RGB','CNN + average pool\n64 × 8 × 8','64 × 64 tokens\nlearned positions','2 encoder blocks','Token mean → 3'),
      ('B03','128 → 126 px','14 px patch stem\n9 × 9 patches','81 patches + CLS\n384 dimensions','12 frozen blocks','CLS → 3'),
      ('H02','128 px RGB','ResNet18 layer4\n512 × 4 × 4','16 × 128 tokens\nlearned positions','1 encoder block','Token mean → 3'),
      ('H03','128 px RGB','ResNet18 layer4\n512 × 4 × 4','Global mean\n512 dimensions','Residual channel MLP','Linear → 3'),
      ('H01','128 px RGB','ResNet18 layer4\n512 × 4 × 4','Global mean\n512 dimensions','No spatial head','Linear → 3')]
    for i,(label,*nodes) in enumerate(architectures):
        y=4.68-.96*i
        ax.text(.03,y,label,va='center',weight='bold')
        for j,caption in enumerate(nodes):
            x=.75+2.24*j
            face='#DDECF4' if j<2 else ('#E8E1F5' if label in ('B04','B03','H02') else '#E6EEE4')
            ax.add_patch(FancyBboxPatch((x,y-.30),1.93,.60,boxstyle='round,pad=.04',
                                       facecolor=face,edgecolor='#526271',linewidth=.7))
            ax.text(x+.965,y,caption,ha='center',va='center',fontsize=9)
            if j<4:ax.annotate('',(x+2.21,y),(x+1.98,y),arrowprops=dict(arrowstyle='->',lw=.8,color='#526271'))
    ax.set_title('Verified token and pooling paths at the archived input sizes',loc='left',fontsize=15)
    fig.savefig(R/'figures/architecture_paths.png',dpi=150)
    plt.close(fig)
diagram()

report('MASTER_PHASE8A_REPORT',f'''
# Master Phase 8A report

**The original Transformer suggestion received a preliminary architecture screen and a credible test of one coarse final-layer head.** An intermediate spatial test with a true non-attention token mixer remains open. The three matched H02 versus H01 real-infill gains motivate that limited follow-up. They do not identify the source of the gain.

The audit indexed {len(source)} reports across the previous seven phases, verified 21 historical runs, and reconstructed H predictions from nine saved checkpoints. All 36 matching checks agreed with archived confusion matrices. The implementation trace used lightweight forward passes. No models were trained. The official test stayed reserved.

| Evidence | Implication |
| --- | --- |
| Phase 3 B03 frozen ViT-S/14 and B04 scratch hybrid | Useful screens of two concrete recipes with unmatched pretraining and capacity. |
| Phase 4 H02 versus H01 and H03 | Strongest matched historical comparison. H02 had only 16 final-layer tokens. H03 matches head capacity closely but averages away spatial tokens before its MLP. |
| Real infill | H02 minus H01 +1.74 percentage points across three positive pairs. H02 minus H03 +1.22 points with a seed interval spanning zero. |
| Native 224 px shape test | Both trained hybrid heads reject native-size position grids. DINOv2 handles 224 by interpolation, but its local experiment used 126 px. |
| Dataset and simulation | Feasible controlled within-release and simulator studies. Physical acquisition and human review are not prerequisites for the proposed experiments. |

- [Original project](ORIGINAL_PROJECT_RECONSTRUCTION.md)
- [Experiment inventory](TRANSFORMER_EXPERIMENT_INVENTORY.md)
- [Fairness](ARCHITECTURE_COMPARISON_FAIRNESS.md)
- [Spatial tokenization](SPATIAL_TOKENIZATION_AUDIT.md)
- [Pattern and class evidence](PATTERN_SPECIFIC_TRANSFORMER_RESULTS.md)
- [Candidate architectures](CANDIDATE_ARCHITECTURES.md)
- [Dataset constraints](DATASET_CONSTRAINTS.md)
- [Targeted literature](TARGETED_TRANSFORMER_LITERATURE.md)
- [Proposed experiments](PROPOSED_EXPERIMENTS.md)
- [Research decision](RESEARCH_DIRECTION_DECISION.md)
- [Executive handoff](EXECUTIVE_SUMMARY_FOR_CHATGPT.md)

[Architecture paths](figures/architecture_paths.png) · [Progress](PHASE8A_PROGRESS.md)
''')
print('Inventory, subgroup reports, and architecture diagram written')
