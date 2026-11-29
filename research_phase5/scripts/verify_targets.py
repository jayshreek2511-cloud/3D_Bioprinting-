"""Verify frozen target maps and nested real subsets without fitting models."""
from pathlib import Path
import json
from controls import load,nested,control_targets,ROOT
d=load()
M=ROOT/'manifests'
for term in ('B02','B03','B04','B05','B06','B07','B08'):
    values=control_targets(d,term)
    (M/f'{term}_training_targets.json').write_text(json.dumps(
        [{'image_id':d.rows[i]['id'],'geometry':d.rows[i]['geometry'],'label':d.rows[i]['label'],
          'pattern':d.rows[i]['pattern'],'target':v} for i,v in values.items()],indent=2))
for seed in (13939763,13939764,13939765):
    sizes={}
    last=set()
    for size in (48,96,192,384,768,1536):
        ids=[d.rows[i]['id'] for i in nested(d,size,seed)]
        assert last<=set(ids)
        sizes[size]=ids
        last=set(ids)
    (M/f'nested_real_{seed}.json').write_text(json.dumps(sizes,indent=2))
print('Frozen targets and nested six-budget pools validated')
