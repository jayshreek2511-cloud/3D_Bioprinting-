from common import *
from PIL import Image
import torch
from torchvision.models import swin_t
out=R/'limitation4'
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
fit=list(rows(W/lock['training']['manifest']))
dev=list(rows(W/'research_phase10/manifests/evaluation.csv'))
assert not set(r['image_id'] for r in fit)&set(r['image_id'] for r in dev)
rng=np.random.default_rng(1403)
fit=[fit[i] for i in rng.choice(len(fit),2048,replace=False)]
dev=[dev[i] for i in rng.choice(len(dev),256,replace=False)]
root=W/'research_audit/raw_data/extracted'
def load(rs):
    a=[]
    for r in rs:
        with Image.open(root/r['relative_path']) as im:a.append(np.asarray(im.convert('RGB')).copy())
    x=torch.from_numpy(np.stack(a)).float().permute(0,3,1,2)/255
    return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
device='cuda' if torch.cuda.is_available() else 'cpu'
e=lock['models']['Swin_51'];path=W/e['source'];assert sha(path)==e['sha256']
m=swin_t(num_classes=3);m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state']);m=m.to(device).eval()
def embed(rs):
    features=[];logits=[]
    with torch.inference_mode():
        for i in range(0,len(rs),16):
            x=load(rs[i:i+16]).to(device)
            z=m.features(x);z=m.norm(z).permute(0,3,1,2).mean((2,3))
            logits.extend(m.head(z).cpu().numpy());features.extend(z.cpu().numpy())
    return np.asarray(features),np.asarray(logits)
a,_=embed(fit);b,z=embed(dev)
a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
b=b/np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
sim=b@a.T
idx=sim.argmax(1)
fh=np.array([int(r['dhash'],16) for r in fit],dtype=np.uint64)
dh=np.array([int(r['dhash'],16) for r in dev],dtype=np.uint64)
ds=np.concatenate([np.bitwise_count(v[:,None]^fh[None,:]).min(1) for v in np.array_split(dh,16)])
labels=['good','under','over']; truth=np.array([labels.index(r['extrusion_class']) for r in dev]);correct=z.argmax(1)==truth
records=[dict(query_id=r['image_id'],nearest_swin_id=fit[j]['image_id'],swin_cosine=float(sim[i,j]),nearest_dhash_distance=int(ds[i]),correct=bool(correct[i]),label=r['extrusion_class']) for i,(r,j) in enumerate(zip(dev,idx))]
table(out/'development_neighbors.csv',records)
summary=[]
for metric,values in [('swin_cosine',sim.max(1)),('dhash_distance',ds)]:
    for q,indices in enumerate(np.array_split(np.argsort(values,kind='stable'),4)):
        summary.append(dict(metric=metric,quartile=q+1,n=len(indices),minimum=float(values[indices].min()),maximum=float(values[indices].max()),accuracy=float(correct[indices].mean())))
table(out/'neighbor_quantiles.csv',summary)
dump(out/'neighbor_protocol.json',dict(seed=1403,train_reference=2048,development_queries=256,method='Exact cosine on pooled frozen Swin features and 64-bit dHash against sampled fit roster; quartiles are descriptive, ties may straddle bins. No official test queries.',device=device))
print(summary)
