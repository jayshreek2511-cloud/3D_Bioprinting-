"""Run checkpoint inference only after the prespecified evaluation lock exists."""
import csv
import json
from pathlib import Path
import torch
from train import R,W,CFG,ROSTER,Classifier,digest,table,read_pixels,runtime,logits,predictions,csvwrite
from lock import load

def main():
    seal=load(R/'manifests/evaluation_lock.json')
    for n,h in seal['scripts'].items(): assert digest(R/'scripts'/n)==h
    for n,h in seal['simulation_sources'].items(): assert digest(R/'manifests'/n)==h
    for field,name in [('config','configs/experiment.json'),('selection','configs/selection.json'),
                       ('roster','manifests/frozen_roster.csv'),('protocol','FROZEN_EXPERIMENT_PROTOCOL.md')]:
        assert digest(R/name)==seal[field]
    runtime()
    roster=table(ROSTER)
    real={k:[r for r in roster if r['partition']==k] for k in ('evaluation','calibration')}
    assert len(real['evaluation'])==2000 and len(real['calibration'])==600
    assert all('/train/' in r['relative_path'] and r['domain']=='real' for rs in real.values() for r in rs)
    pixels={k:read_pixels(v) for k,v in real.items()}
    p5=W/'research_phase5'
    sim=load(R/'manifests/simulation_roster.json')
    images=[dict(image_id=r['image_id'],relative_path=r['image_path'],
                 pattern=r['pattern'],extrusion_class=r['nominal_class']) for r in sim]
    # The held Blender archive is 128 px. Resize to the model's fixed 224 px input.
    from PIL import Image
    import numpy as np
    sims=[]
    for r in images:
        with Image.open(p5/r['relative_path']) as im:
            sims.append(np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)))
    sim_pixels=torch.from_numpy(np.stack(sims)).to('cuda')
    selected=load(R/'configs/selection.json')['selected_models']
    for tag,row in seal['checkpoints'].items():
        checkpoint=R/'checkpoints'/f'{tag}.pt'
        assert digest(checkpoint)==row['checkpoint']
        name,pool,budget,seed=tag.split('_')
        model=Classifier(name,int(seed)).to('cuda',memory_format=torch.channels_last)
        model.load_state_dict(torch.load(checkpoint,map_location='cuda',weights_only=True)['state'])
        csvwrite(R/'results'/f'{tag}_evaluation.csv',predictions(real['evaluation'],logits(model,pixels['evaluation'])))
        if name in selected and pool=='82001' and budget=='2000':
            csvwrite(R/'results'/f'{tag}_calibration.csv',predictions(real['calibration'],logits(model,pixels['calibration'])))
            csvwrite(R/'results'/f'{tag}_simulation.csv',predictions(images,logits(model,sim_pixels)))
        print(tag,flush=True)

if __name__=='__main__':
    main()
