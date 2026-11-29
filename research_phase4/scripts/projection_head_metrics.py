"""Inspect the trained projection head separately from backbone embeddings."""
import json
import numpy as np
import torch
from controlled_learning import Data,Network,DEVICE,ROOT,normal_batch

d=Data(True)
held=[p for (kind,geometry,split),p in d.groups.items() if kind=='new_trajectory' and split=='held_trajectory'
      and {'base','color'}<=p.keys()]
aa=[p['base'] for p in held]
bb=[p['color'] for p in held]
indices=torch.tensor(aa+bb,device=DEVICE)
patterns=d.p[indices]
x=normal_batch(d.x[indices])
def cosine(a,b):
    return 1-(a*b).sum(1)/np.maximum(1e-8,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
pairs=[]
for i,a in enumerate(aa):
    r=d.rows[a]
    values=[abs(d.rows[b]['area']-r['area']) if d.rows[b]['pattern']==r['pattern'] and a!=b else -1 for b in aa]
    j=int(np.argmax(values))
    if values[j]>300: pairs.append((i,j))
left,right=np.array(pairs).T
outputs={}
for p in sorted((ROOT/'results').glob('F0[5-8]_*.json')):
    run=json.loads(p.read_text())
    if 'scores' not in run: continue
    net=Network(run['code']).to(DEVICE).eval()
    checkpoint=ROOT/'checkpoints'/f'{run["tag"]}.pt'
    payload=torch.load(checkpoint,map_location=DEVICE,weights_only=True)
    net.load_state_dict(payload['state'])
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        rep=net(x,patterns)[1]
        projected=net.proj(rep).float().cpu().numpy()
    a,b=np.split(projected,2)
    s=np.linalg.svd(a-a.mean(0),compute_uv=False)
    mass=s[s>0]/max(s.sum(),1e-8)
    outputs[run['tag']]=dict(projection_appearance=float(cosine(a,b).mean()),
                             projection_geometry=float(cosine(a[left],a[right]).mean()),
                             projection_effective_rank=float(np.exp(-(mass*np.log(mass)).sum())),
                             projection_per_dimension_std=a.std(0).tolist(),held_states=len(aa))
(ROOT/'results/projection_head_metrics.json').write_text(json.dumps(outputs,indent=2))
print(f'Scored projection heads from {len(outputs)} checkpoints at {len(aa)} held states')
