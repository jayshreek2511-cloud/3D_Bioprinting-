"""Build compact baseline and diagnostic evidence from stored runs."""
import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path(__file__).resolve().parents[1]
D=R/'results'
runs=[]
for path in sorted(D.glob('[BD][0-9][0-9]_*.json')):
    if 'failure' in path.stem:
        continue
    runs.append(json.loads(path.read_text()))
items=[]
for r in runs:
    m=r['metrics']
    items.append(dict(model=r['name'],seed=r['seed'],best_epoch=r['best_epoch'],n=m['n'],accuracy=m['accuracy'],
                      macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy'],good_to_over=m['good_to_over'],
                      defective_to_good=m['defective_to_good'], real_f1=r['subgroup']['real']['macro_f1'],
                      synthetic_f1=r['subgroup']['synthetic']['macro_f1'],line_f1=r['subgroup']['line']['macro_f1'],
                      infill_f1=r['subgroup']['infill']['macro_f1'],
                      filtered_f1=r['subgroup']['dhash_excluded']['macro_f1'],parameters=r['parameters'],
                      seconds=r['seconds'],confusion=m['confusion'],class_precision=m['precision'],
                      class_recall=m['recall']))
with (D/'official_summary.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,items[0].keys())
    writer.writeheader()
    writer.writerows(items)
models=sorted({r['name'] for r in runs if r['name'].startswith('B')})
summary={}
fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
f2,a2=plt.subplots(2,2,figsize=(8,7),layout='constrained')
for model,ax,cm in zip(models,axs.flat,a2.flat):
    records=[r for r in runs if r['name']==model]
    summary[model]=dict(seeds=[r['seed'] for r in records],
                        mean_f1=float(np.mean([r['metrics']['macro_f1'] for r in records])),
                        sd_f1=float(np.std([r['metrics']['macro_f1'] for r in records],ddof=1)),
                        mean_real_f1=float(np.mean([r['subgroup']['real']['macro_f1'] for r in records])),
                        total_seconds=sum(r['seconds'] for r in records))
    for r in records:
        ax.plot([x['epoch'] for x in r['history']],[x['macro_f1'] for x in r['history']],'.-',label=r['seed'])
    ax.set_title(model)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Development macro F1')
    ax.set_ylim(0,1)
    ax.legend(title='Seed')
    m=np.array(records[0]['metrics']['confusion'])
    cm.imshow(m,vmin=0,vmax=400,cmap='Blues')
    cm.set_xticks(range(3),['Good','Under','Over'])
    cm.set_yticks(range(3),['Good','Under','Over'])
    cm.set_title(model+' · seed 42')
    cm.set_xlabel('Predicted')
    cm.set_ylabel('Actual')
    for i in range(3):
        for j in range(3):
            cm.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>220 else 'black')
fig.savefig(R/'figures/baseline_learning_curves.png',dpi=130)
f2.savefig(R/'figures/baseline_confusion.png',dpi=130)
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
ds=[r for r in items if r['model'].startswith('D')]
ax.plot([r['model'] for r in ds],[r['macro_f1'] for r in ds],'o-',label='Overall')
ax.plot([r['model'] for r in ds],[r['real_f1'] for r in ds],'o-',label='Real subset')
ax.set_ylim(0,1)
ax.set_ylabel('Macro F1')
ax.legend()
fig.savefig(R/'figures/shortcut_views.png',dpi=125)
(D/'official_aggregate.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
