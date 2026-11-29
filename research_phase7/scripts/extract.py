"""Restore the archived classifier and extract only fixed-cohort features and logits."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch
from torchvision.models import resnet18

R=Path(__file__).resolve().parents[1]
ROOT=R.parent
P3=ROOT/'research_trials'
P4=ROOT/'research_phase4'
P5=ROOT/'research_phase5'
P6=ROOT/'research_phase6'
sys.path.insert(0,str(P6/'scripts'))
from infer import CLASSES, table, write

VIEWS=('base','brightness_low','brightness_high','contrast_low','contrast_high','noise')

def encode(model, images, device, batch=128, features=False):
    out=[]
    fs=[]
    mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
    handle=model.avgpool.register_forward_hook(lambda module,x,y:fs.append(y.flatten(1).cpu().float().numpy())) if features else None
    with torch.inference_mode():
        for i in range(0,len(images),batch):
            x=torch.from_numpy(images[i:i+batch]).to(device).permute(0,3,1,2)
            out.append(model((x.float()/255-mean)/sd).cpu().float().numpy())
    if handle:
        handle.remove()
    return np.concatenate(out),np.concatenate(fs) if features else None

def perturb(x):
    n=np.random.default_rng(71537)
    y=x.astype(np.float32)
    center=y.mean((1,2),keepdims=True)
    floats=[.95*y,1.05*y,center+.95*(y-center),center+1.05*(y-center),y+n.normal(0,2,y.shape).astype(np.float32)]
    return [x]+[np.rint(a).clip(0,255).astype(np.uint8) for a in floats]

def main():
    start=time.perf_counter()
    prior=table(P3/'manifests/official_development.csv')
    frozen=table(P5/'manifests/frozen_real_risk.csv')
    sim=json.loads((P5/'manifests/independent_synthetic.json').read_text())
    fit=[i for i,r in enumerate(prior) if r['partition']=='train']
    ids=[prior[i]['image_id'] for i in fit]
    pixels=np.load(P3/'results/official_pixels.npy',mmap_mode='r')
    real=np.load(P5/'results/real_risk_pixels.npy')
    assert len(fit)==6000 and len(frozen)==len(real)==900
    assert all('/train/' in r['relative_path'] for r in [prior[i] for i in fit]+frozen)
    assert not ({prior[i]['decoded_sha256'] for i in fit}&{r['decoded_sha256'] for r in frozen})
    assert len({r['geometry_id'] for r in sim})==107 and len(sim)==321
    write(R/'manifests/feature_fit.csv',[dict(image_id=prior[i]['image_id'],label=prior[i]['extrusion_class'],
                                         pattern=prior[i]['pattern'],domain=prior[i]['domain']) for i in fit])
    write(R/'manifests/real.csv',frozen)
    (R/'manifests/simulation.json').write_text(json.dumps(sim))
    x_sim=[]
    for row in sim:
        with Image.open(P5/row['image_path']) as img:
            x_sim.append(np.asarray(img.convert('RGB').resize((128,128),Image.Resampling.BILINEAR)))
    x_sim=np.stack(x_sim)
    real_views=perturb(real)
    combined=np.concatenate((real,x_sim))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    prior_index={r['image_id']:i for i,r in enumerate(prior)}
    checks=[]
    for seed in (42,43,44):
        path=P4/'checkpoints'/f'B06_{seed}.pt'
        with path.open('rb') as f: signature=hashlib.file_digest(f,'sha256').hexdigest()
        saved=torch.load(path,map_location='cpu',weights_only=True)
        assert saved['seed']==seed
        model=resnet18(num_classes=3).to(device).eval()
        model.load_state_dict(saved['model'])
        historical=table(P4/'results'/f'B06_{seed}_pred.csv')
        with torch.autocast('cuda',dtype=torch.float16,enabled=device=='cuda'):
            pred,_=encode(model,pixels[[prior_index[r['image_id']] for r in historical]],device)
        agree=sum(CLASSES[z]==row['predicted'] for z,row in zip(pred.argmax(1),historical,strict=True))
        _,train=encode(model,pixels[fit],device,features=True)
        z,f=encode(model,combined,device,features=True)
        v=np.stack([z[:len(real)]]+[encode(model,x,device)[0] for x in real_views[1:]])
        from6={r['image_id']:r for r in table(P6/'results'/f'B06_{seed}_logits.csv')}
        old_z=np.array([[float(from6[i][k]) for k in CLASSES]
                        for i in [r['image_id'] for r in frozen+sim]])
        assert agree==1200
        assert np.array_equal(z.argmax(1),old_z.argmax(1))
        max_diff=float(np.abs(z-old_z).max())
        np.savez_compressed(R/'results'/f'extracted_{seed}.npz',train=train,features=f,logits=z,real_views=v)
        checks.append(dict(seed=seed,epoch=saved['epoch'],checkpoint_sha256=signature,archive_matches=agree,
                           phase6_argmax_matches=len(z),phase6_max_logit_difference=max_diff))
        print(checks[-1],flush=True)
    (R/'manifests/checkpoint_verification.json').write_text(json.dumps(dict(checks=checks,
        fit_images=len(ids),device=device,wall_seconds=time.perf_counter()-start),indent=2))
    print(f'Completed extraction on {device} in {time.perf_counter()-start:.2f} seconds')

if __name__=='__main__':
    main()
