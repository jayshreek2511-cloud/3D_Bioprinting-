from common import *
from PIL import Image
import torch
from torchvision.models import mobilenet_v3_large
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
fit=list(rows(W/lock['training']['manifest']));dev=list(rows(W/'research_phase10/manifests/evaluation.csv'))
rng=np.random.default_rng(1403)
fit=[fit[i] for i in rng.choice(len(fit),2048,replace=False)]
dev=[dev[i] for i in rng.choice(len(dev),256,replace=False)]
old=list(rows(R/'limitation4/development_neighbors.csv'))
assert [r['image_id'] for r in dev]==[r['query_id'] for r in old]
e=lock['models']['Mobile_51'];assert sha(W/e['source'])==e['sha256']
m=mobilenet_v3_large();m.classifier[-1]=torch.nn.Linear(m.classifier[-1].in_features,3)
m.load_state_dict(torch.load(W/e['source'],map_location='cpu',weights_only=True)['state'])
device='cuda' if torch.cuda.is_available() else 'cpu';m=m.to(device).eval()
root=W/'research_audit/raw_data/extracted'
def features(rs):
    result=[]
    with torch.inference_mode():
        for i in range(0,len(rs),16):
            images=[]
            for r in rs[i:i+16]:
                with Image.open(root/r['relative_path']) as im:images.append(np.asarray(im.convert('RGB')).copy())
            x=torch.from_numpy(np.stack(images)).float().permute(0,3,1,2).to(device)/255
            x=(x-torch.tensor([.485,.456,.406],device=device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
            result.extend(m.features(x).mean((2,3)).cpu().numpy())
    a=np.asarray(result)
    return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
a=features(fit);b=features(dev);s=b@a.T;idx=s.argmax(1);out=R/'limitation4'
table(out/'cnn_neighbors.csv',[dict(query_id=r['image_id'],nearest_cnn_id=fit[j]['image_id'],cosine=float(s[i,j]),correct=old[i]['correct']) for i,(r,j) in enumerate(zip(dev,idx))])
table(out/'cnn_neighbor_quantiles.csv',[dict(quartile=q+1,n=len(ix),minimum=float(s.max(1)[ix].min()),maximum=float(s.max(1)[ix].max()),swin_accuracy=float(np.mean([old[i]['correct']=='True' for i in ix]))) for q,ix in enumerate(np.array_split(np.argsort(s.max(1),kind='stable'),4))])
print('CNN feature neighbor analysis completed')
