"""Write the cross-experiment synthesis from completed Phase 4 evidence."""
from pathlib import Path
import json,statistics
R=Path(__file__).resolve().parents[1]
D=R/'results'
P=R/'reports'
A=json.loads((D/'aggregate.json').read_text())
S=A['controlled']
n=json.loads((R/'manifests/trajectory_summary.json').read_text())
def row(code,mix='synthetic',w='0.1'):
    return S[f'{code}|{mix}|{w}|main']
def mean(code,cohort='real',m='macro_f1',mix='synthetic',w='0.1'):
    return row(code,mix,w)['scores'][cohort][m]['mean']
def emb(code,k,w='0.1'):
    return row(code,w=w)['embedding'][k]['mean']
def write(name,text):
    (P/f'{name}.md').write_text(text.lstrip()+'\n',encoding='utf-8')
def append(name,text):
    with (P/f'{name}.md').open('a',encoding='utf-8') as out: out.write('\n'+text.lstrip()+'\n')
e=lambda code,cohort='real',m='macro_f1':mean(code,cohort,m,mix='mixed')
run_count=A['baseline_runs']+A['controlled_runs']+A['replication_runs']
write('MASTER_PHASE4_REPORT',f"""
# Master Phase 4 report

The Phase 3 negative results were sensitive to optimization budget. The exact 96-update replay reproduced the controlled-color collapse in all three seeds. Extending seed 42 to 288 updates recovered held synthetic classification while real provisional transfer remained weak. Phase 4 used the replicated full-fine-tuning ResNet18, introduced genuine trajectory holdouts, and compared objectives at matched exposure counts.

| Experiment | What was verified | Interpretation |
|---|---|---|
| A. Audit | Three-seed 96-update replication, 288-update follow-up and gradient replay at saved checkpoints | Early optimization and embedding contraction explain part of the original result. Synthetic convergence failed to recover real transfer. |
| B. Baselines | 0.848 mean F1 exact six-epoch replication and {A['baselines']['B06']['f1']['mean']:.3f} longer full tuning | Longer training gave a modest overall improvement. Scratch and frozen results were lower under their tested settings. |
| C. Sources | Real plus official synthetic 0.794, real only 0.762, real plus generated 0.754 at matched updates and fixed real eligibility | Official synthetic supplementation helps the small real pool. More generated examples alone have no demonstrated incremental real benefit. Equal-count substitution reduced scores. |
| D. Trajectories | {n['images']} renders / {n['geometry']} mesh hashes / {n['bakes']} bakes across four authored paths | Arc and wide parallel bakes form held trajectories. Reserved bakes on fit paths support separate paired palette tests. Calibration remains open. |
| E. Geometry | Mixed width F1 {e('E02'):.3f} real and {e('E02','trajectory_base'):.3f} held trajectory versus {e('E01'):.3f} and {e('E01','trajectory_base'):.3f} in E01 | Width merits independent validation, with a higher Good→Over rate. Projected BCE mask IoU was {e('E04','trajectory_base','mask_iou'):.3f}, so classification changes alone cannot demonstrate learned segmentation. |
| F. Pairs | F07 ranking F1 {mean('F07'):.3f} real / {mean('F07','trajectory_base'):.3f} held trajectory, compared with ordinary augmentation {mean('F02'):.3f} / {mean('F02','trajectory_base'):.3f} | Ranking is competitive here. Ordinary augmentation is a strong control. No paired objective consistently preserves geometry, appearance and real discrimination. |
| G. Ordinal and pattern | Pattern embedding held-trajectory F1 {e('G04','trajectory_base'):.3f} versus {e('G01','trajectory_base'):.3f}. Pattern-specific heads real F1 {e('G05'):.3f} with conflicting error changes. | Interpretation depends on known inference pattern, transitions, and the Good/Over error tradeoff. |
| H. Transformer | Real F1 {mean('H01'):.3f} pooling, {mean('H02'):.3f} attention, {mean('H03'):.3f} matched non-attention | No robust paired attention advantage. Nozzle-relative and history-aware attention remain pending. |
| I–J. Human input and decisions | Blank 48-case reviewer sheets and unsent author draft. T01–T16 evaluated against accuracy, error direction, cost, reproducibility and biological/physical interpretation limits. | No independent real-run claim and no final architecture selection. |

The {run_count} recorded fits and comparisons excluding smoke tests used approximately {A['cumulative_seconds']:.1f} summed run seconds ({A['cumulative_seconds']/3600:.2f} hours). This is accumulated pipeline wall time and includes overlap, loading and evaluation. The official test folder was reserved and all original files were preserved. Established next evidence includes true run IDs or new independent real acquisition, genuine reviewer agreement, and replicated geometry advantages under a fixed error criterion.

## Evidence index

- [Implementation audit](IMPLEMENTATION_AUDIT.md) · [Pretrained replication](STRONG_BASELINES.md) · [Source ablations](DATA_SOURCE_ABLATION.md)
- [New trajectory set](TRAJECTORY_DIVERSITY.md) · [Geometry experiments](GEOMETRY_SUPERVISION.md) · [Counterfactual diagnosis](COUNTERFACTUAL_FAILURE_ANALYSIS.md)
- [Ordinal and pattern conditioning](ORDINAL_PATTERN_COMPARISON.md) · [Matched Transformer heads](MATCHED_TRANSFORMER_COMPARISON.md)
- [Independent real-run feasibility](INDEPENDENT_REAL_EVALUATION.md) · [Author request draft](AUTHOR_DATA_REQUEST_DRAFT.md)
- [Trial matrix](UPDATED_RESEARCH_TRIAL_MATRIX.md) · [Reproduction commands](../scripts/REPRODUCE.md) · [Figures](../figures/)

Trajectory previews use the official Blender scene from Kelly, Sergis, Ventura i Blanco, Mason and Daly with newly authored paths. [Original software](https://zenodo.org/records/13981630) · [Original data](https://zenodo.org/records/13939763)
""")
write('EXECUTIVE_SUMMARY_FOR_CHATGPT',f"""
# Executive summary for ChatGPT

- Phase 3 replicated exactly at six epochs. The full pretrained ResNet18 extension reached {A['baselines']['B06']['f1']['mean']:.3f} ± {A['baselines']['B06']['f1']['sd']:.3f} overall provisional macro F1, versus 0.848 ± 0.009. All official-learning data came from the original train folder.
- All three small-CNN controlled-color runs collapsed at 96 updates. A seed-42 extension to 288 updates recovered held synthetic classification without comparable provisional real transfer. Post-hoc consistency gradients at the failed checkpoint were tiny. They are not evidence of historical dominance of the consistency term.
- Four authored paths produced {n['images']} validated images, {n['geometry']} unique liquid meshes and separate trajectory/palette tests. The 24 Cryptomatte comparisons verify visible-object targets on sampled views. These masks contain no material-age information.
- Official synthetic supplementation was stronger than generated supplementation at the tested 192-real-image budget. Mixed width supervision improved provisional real F1 ({e('E01'):.3f}→{e('E02'):.3f}) and held trajectory F1 ({e('E01','trajectory_base'):.3f}→{e('E02','trajectory_base'):.3f}), while increasing Good→Over error. Mask auxiliary classification shifts must be read alongside low mask IoU and sparse visibility coverage.
- Ordinary augmentation remains a strong counterfactual control. F07 ranking preserves meaningful geometry separation, with no broad improvement over ordinary augmentation. Pattern and ordinal improvements vary by cohort. Attention adds parameters and compute with no consistent advantage across seeds.
- Genuine reviewer annotations and independent real printing provenance remain unresolved. The author request is a draft. The official test folder is untouched and no final architecture was selected.
""")
lat=json.loads((D/'attention_inference.json').read_text())
append('MATCHED_TRANSFORMER_COMPARISON',f"""
A warmed FP16 CUDA-event benchmark with fixed 64-image tensors returned median forward times of {lat['H01']['cuda_ms_per_batch_median']:.2f}, {lat['H02']['cuda_ms_per_batch_median']:.2f}, and {lat['H03']['cuda_ms_per_batch_median']:.2f} ms per batch for H01, H02 and H03. These exclude image decoding and host transfer. Hardware and scheduling affect exact timings.
""")
proj=json.loads((D/'projection_head_metrics.json').read_text())
q=[v for k,v in proj.items() if k.startswith('F05_synthetic_0.25_')]
append('COUNTERFACTUAL_FAILURE_ANALYSIS',f"""
The exploratory 0.25 projection weight had promising seed-42 real F1 and was repeated at seeds 43 and 44. The mean was {mean('F05',w='0.25'):.3f} real, {mean('F05','trajectory_base',w='0.25'):.3f} held trajectory and {mean('F05','palette_held_palette',w='0.25'):.3f} held palette. In its trained projection head, mean appearance and different-geometry distances were {statistics.mean(x['projection_appearance'] for x in q):.3f} and {statistics.mean(x['projection_geometry'] for x in q):.3f}. The table's backbone metrics are separate. The held-palette limitation remained after replication.
""")
width=[]
for w in ('0.05','0.1','0.25','0.5'):
    r=json.loads((D/f'E02_mixed_{w}_42.json').read_text())['scores']
    width.append(f"| {w} | {r['trajectory_base']['macro_f1']:.3f} | {r['real']['macro_f1']:.3f} | {r['trajectory_base']['width_mae_mask_px']:.3f} |")
append('GEOMETRY_SUPERVISION',f"""
## Targeted diagnosis after the initial screen

Mixed width supervision improved both held trajectory and real macro F1 on the three-seed mean, with defective→Good lower ({e('E01','real','defective_to_good'):.3f}→{e('E02','real','defective_to_good'):.3f}) and Good→Over higher ({e('E01','real','good_to_over'):.3f}→{e('E02','real','good_to_over'):.3f}). This warranted a focused seed-42 width weight screen in addition to the projected-mask reference screen.

| Width weight | Held trajectory F1 | Real F1 | Held width MAE px |
|---|---:|---:|---:|
"""+'\n'.join(width)+f"""

The Phase 4 low-resolution projected BCE head had near-zero thresholded IoU at several weights. As a targeted diagnostic after observing this failure, E04D mixed BCE and soft Dice equally at weight 0.1, with identical exposures and three seeds. Held mask IoU was {e('E04D','trajectory_base','mask_iou'):.3f} versus {e('E04','trajectory_base','mask_iou'):.3f}; held class F1 was {e('E04D','trajectory_base'):.3f} and real F1 {e('E04D'):.3f}. Compare actual mask prediction, class discrimination, and cost separately.
""")

