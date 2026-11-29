"""Write detailed report tables from the completed quantitative results."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
S=json.loads((R/'results/aggregate.json').read_text())['controlled']
P=R/'reports'
def mean(g,s='real',m='macro_f1'):
    return g.get('scores',{}).get(s,{}).get(m)
def fmt(obj,digits=3):
    return '—' if obj is None else f"{obj['mean']:.{digits}f}"
def metric(g,s='real',m='macro_f1'):
    return fmt(mean(g,s,m))
def group(code,mix='synthetic',w='0.1'):
    return S[f'{code}|{mix}|{w}|main']
def tab(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join('---' for h in headers)+' |',
                      *['| '+' | '.join(str(item) for item in row)+' |' for row in rows]])
def save(name,content):
    (P/f'{name}.md').write_text(content.strip()+'\n',encoding='utf-8')
def tag(g):
    return str(len(g['seeds']))
def summary_diff(a,b,s='real',m='macro_f1'):
    return f"{mean(a,s,m)['mean']-mean(b,s,m)['mean']:+.3f}"

geo=[]
for mix in ('synthetic','mixed'):
    for n in range(1,8):
        c=f'E0{n}'
        g=group(c,mix)
        tr='trajectory_base'
        aux=next((mean(g,tr,k) for k in ('mask_iou','width_mae_mask_px','coverage_mae_fraction') if mean(g,tr,k)),None)
        auxname=next((name for k,name in [('mask_iou','IoU'),('width_mae_mask_px','width MAE px'),
                      ('coverage_mae_fraction','coverage MAE')] if mean(g,tr,k)),'')
        if c in ('E06',):
            aux_text=f"width {metric(g,tr,'width_mae_mask_px')} / coverage {metric(g,tr,'coverage_mae_fraction')} MAE"
        else:
            aux_text=fmt(aux)+' '+auxname if aux else '—'
        geo.append((c,mix,tag(g),metric(g,tr),metric(g,'palette_held_palette'),metric(g),
                    metric(g,'real','good_to_over'),metric(g,'real','defective_to_good'),aux_text))
sweep=[(w,metric(group('E04','mixed',w),'trajectory_base'),metric(group('E04','mixed',w),'palette_held_palette'),
        metric(group('E04','mixed',w)),metric(group('E04','mixed',w),'trajectory_base','mask_iou'))
       for w in ('0.05','0.1','0.25','0.5')]
base=group('E01','mixed')
mask=group('E04','mixed')
special=group('E07','mixed')
save('GEOMETRY_SUPERVISION',"""
# Geometry supervision with pretrained ResNet18

E01 categorical, E02 eligible width, E03 local coverage, E04 projected mask, E05 Cryptomatte visibility, E06 pattern-specific width/coverage, and E07 per-pattern classification heads share full pretrained ResNet18. Runs used 150 updates × 32 exposures. The same eligible geometry states and fixed real subset are used across heads. Mixed real images receive categorical supervision only. Model selection uses held trajectory base macro F1. Real and palette results are separate, with the latter measured on reserved bakes of fit path families.

"""+tab(('Arm','Source','Seeds','Held trajectory F1','Held palette F1','Real F1','Good→Over','Defective→Good','Held auxiliary'),geo)+f"""

The three-seed mixed projected-mask difference versus mixed E01 was {summary_diff(mask,base,'trajectory_base')} on held trajectory and {summary_diff(mask,base)} on provisional real. The pattern-head differences were {summary_diff(special,base,'trajectory_base')} and {summary_diff(special,base)}. Different comparison cohorts can favor different heads. The synthetic width and visibility arms, along with both coverage and pattern-geometry screens, have one seed. Their ranks remain uncertain.

Width is divided by 30 mask px, coverage is a fraction, and mask targets are area-resampled to 16 × 16. Width and coverage use Smooth L1. Mask heads use BCE from layer3. The E05 mask target comes from validated object membership on the original base renders only, with 10 eligible training files from distinct bakes and 10 on held trajectories. Because those masks are sparse relative to E04, the visibility-versus-projection result is not an equal-supervision test. Neither mask result measures real segmentation. Gradient logs identify actual per-term scales and gated exposure counts. The central coverage head measures merged material coverage without claiming lineage.

The projected mask was screened at four weights, selected for this diagnostic based on prior replicate evidence. Seed 42 isolates the weight effect in the mixed source setting. The 0.1 main condition also has two additional seeds, so the table below uses the same seed for all weights through the separate per-run summary.
"""+'\n'+tab(('Weight','Held trajectory F1','Palette F1','Real F1','Projected mask IoU'),
           [(w,*[f'{json.loads((R/"results"/f"E04_mixed_{w}_42.json").read_text())["scores"][cohort][field]:.3f}'
                 for cohort,field in (('trajectory_base','macro_f1'),('palette_held_palette','macro_f1'),
                    ('real','macro_f1'),('trajectory_base','mask_iou'))]) for w,_,_,_,_ in sweep]))
frows=[]
for code,weights in [('F01',['0.1']),('F02',['0.1']),('F03',['0.1']),('F04',['0.1','0.75']),
                     ('F05',['0.01','0.05','0.1','0.25']),('F06',['0.1']),('F07',['0.1']),('F08',['0.1'])]:
    for w in weights:
        g=group(code,w=w)
        emb=g['embedding']
        frows.append((code,w,tag(g),metric(g,'trajectory_base'),metric(g,'palette_held_palette'),metric(g),
                      fmt(emb['appearance_distance']),fmt(emb['geometry_distance']),
                      fmt(emb['effective_rank'],1),fmt(g['width'])))
f01=group('F01')
fbest=group('F07')
save('COUNTERFACTUAL_FAILURE_ANALYSIS',"""
# Counterfactual objective failure analysis

The Phase 3 small-CNN collapse reproduced across three seeds at 96 updates. In a separate seed-42 extension, 288 updates recovered held-base macro F1 (0.787 controlled only and 0.812 original paired loss). Real transfer remained weak (0.218 and 0.231). Short optimization explains part of the original failure.

The pretrained screen fixes 150 updates, the paired geometry pool, RNG-generated draws, and two views per state. Each update has 16 states, 6 Good, 5 Under and 5 Over, with 32 total views. All methods use RGB ImageNet normalization. F01 repeats base views; F02 flips and scales the second normalized view; F03 uses verified recolors; F04 constrains the full embedding; F05 constrains a dedicated projection; F06 adds projected-area regression; F07 uses verified within-batch area differences for a margin; F08 adds a variance floor and area regression. F07 negatives require distinct mesh IDs and an observed area difference exceeding 3% of the projected grid, independent of emitter-scale ordering. The weight sweep varies only F05, alongside the original 0.75 full-embedding reference.

"""+tab(('Arm','Weight','Seeds','Held trajectory F1','Held palette F1','Real F1','Appearance distance','Geometry distance',
           'Effective rank','Width-probe MAE px'),frows)+f"""

Distances are backbone cosine distances. Appearance distances use identical-geometry base/color pairs on held trajectories. Geometry distances compare the largest projected-area separation within the same pattern. Area supervision is in normalized grid units. Width MAE is a held linear probe fit on the training embeddings, not a width head error. Per-dimension standard deviations and class-center separation ratios are stored in each result. Gradient snapshots record weighted shared-layer norms at steps 1, 75 and 150. Reduced appearance distance can coexist with reduced area separation, lower signal variance, or worse errors on another cohort.

F07 versus F01 changed held-trajectory F1 by {summary_diff(fbest,f01,'trajectory_base')} and provisional real F1 by {summary_diff(fbest,f01)}. The evidence is conditional on these trajectories, seeds and short fine-tuning. Use the actual paired seed deltas and the rank/variance diagnostics to assess collapse. Neither an improvement in palette accuracy nor small pair distances establishes a general-purpose geometry-preserving representation.
""")
grows=[]
for code in ('G01','G02','G03','G03steady','G04','G05','G06'):
    g=group(code,'mixed')
    grows.append((code,metric(g),metric(g,'real_line'),metric(g,'real_infill'),metric(g,'trajectory_base'),
                  metric(g,'trajectory_steady'),metric(g,'trajectory_post_step'),
                  metric(g,'trajectory_line'),metric(g,'trajectory_infill'),
                  metric(g,'real','good_to_over'),metric(g,'real','defective_to_good')))
base=group('G01','mixed')
ordg=group('G02','mixed')
save('ORDINAL_PATTERN_COMPARISON',"""
# Ordinal and pattern-conditioned learning

Each task used three seeds, 150 updates, the same mixed-source pool and full pretrained ResNet18. G01 is categorical, G02 uses cumulative ordinal probabilities, G03 adds an ordinal auxiliary, G03steady limits the auxiliary to labeled synthetic steady states, G04 adds a pattern embedding, G05 uses pattern-specific classifiers, and G06 uses pattern-specific width and coverage targets. G03 uses nominal categories for the ordinal auxiliary on all sources. In G03steady, real samples keep categorical supervision because trajectory phase is unknown. Pattern was provided by the official folder labels or authored simulation configuration. Deployment needs a known print program or a separately validated pattern predictor.

"""+tab(('Arm','Real F1','Real line','Real infill','Held trajectory','Held steady','Held post-step',
           'Held line','Held infill','Good→Over','Defective→Good'),grows)+f"""

Ordinal labels correspond to nominal extrusion amount. Compared with categorical at matched seeds, G02 changed trajectory steady macro F1 by {summary_diff(ordg,base,'trajectory_steady')} and post-step F1 by {summary_diff(ordg,base,'trajectory_post_step')}. Steady and transition slices have different sample sizes, and the post-step subset lacks a Good transition in the held trajectories. Macro F1 uses the same three-label convention in every slice, assigning zero to an unsupported class. Compare within slices and inspect confusion/support in the raw JSON. None of the ordinal objectives represents severity.
""")

