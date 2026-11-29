"""Summarize matched synthetic trials and plot objective tradeoffs."""
import csv,json
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parents[1]
runs=[]
groups=defaultdict(list)
for p in sorted((R/'results').glob('G_*_*.json')):
    r=json.loads(p.read_text())
    groups[r['task']].append(r)
    runs.append(dict(task=r['task'],seed=r['seed'],epochs=len(r['history']),updates=r['updates'],
                     synthetic_f1=r['synthetic_dev']['macro_f1'],
                     held_appearance_f1=r['held_appearance']['macro_f1'] if r['held_appearance'] else None,
                     real_f1=r['real_dev']['macro_f1'],
                     steady_f1=r['steady_dev']['macro_f1'],post_step_f1=r['post_step_dev']['macro_f1'],
                     appearance_distance=r['same_geometry_cosine_distance'],
                     scale_distance=r['extremal_scale_cosine_distance'],
                     embedding_std=r['embedding_dimension_std'],
                     embedding_effective_rank=r['embedding_effective_rank'],
                     line_width_mae=r['width_probe_mae_px'],
                     infill_coverage_mae=r['infill_local_coverage_probe_mae'],
                     projected_mask_iou=r.get('projected_mask_iou_16_grid'),
                     seconds=r['seconds']))
with (R/'results/novel_summary.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,runs[0].keys())
    w.writeheader()
    w.writerows(runs)
fields=tuple(k for k in runs[0] if k not in ('task','seed'))
summary={}
for name in groups:
    subset=[r for r in runs if r['task']==name]
    summary[name]={'n_seeds':len(subset)}
    for key in fields:
        values=[r[key] for r in subset if r[key] is not None]
        if values:
            summary[name][key]={'mean':float(np.mean(values)),
                                'sd':float(np.std(values,ddof=1)) if len(values)>1 else None}
(R/'results/novel_aggregate.json').write_text(json.dumps(summary,indent=2))
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
selected=['base','width','pattern_geometry','mask','ordinal','conditioned','specialists','ordinary_aug','controlled','pair_consistency']
for key,label in [('synthetic_f1','Held configuration'),('held_appearance_f1','Held palette'),('real_f1','Provisional real')]:
    axes[0].plot(range(len(selected)),[summary[k][key]['mean'] for k in selected],'o-',label=label)
axes[0].set_xticks(range(len(selected)),selected,rotation=55,ha='right')
axes[0].set_ylabel('Macro F1')
axes[0].legend()
idx=['base','ordinary_aug','controlled','pair_consistency']
for key,label in [('appearance_distance','Same geometry / alternate color'),('scale_distance','Extreme scales at same frame')]:
    axes[1].plot(range(len(idx)),[summary[k][key]['mean'] for k in idx],'o-',label=label)
axes[1].set_xticks(range(len(idx)),idx,rotation=45,ha='right')
axes[1].set_ylabel('Cosine distance')
axes[1].legend()
fig.savefig(R/'figures/novel_trials.png',dpi=130)
for k,s in summary.items():
    print(k,*(f"{s[m]['mean']:.3f}" for m in ('synthetic_f1','held_appearance_f1','real_f1','appearance_distance',
                                            'scale_distance','line_width_mae','infill_coverage_mae',
                                            'embedding_effective_rank')))
