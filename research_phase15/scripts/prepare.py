from common import *
from collections import defaultdict,Counter
import torch
from torchvision.models import mobilenet_v3_large
from PIL import Image
rng=np.random.default_rng(1502)
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
assert sha(W/lock['models']['Swin_51']['source'])==lock['models']['Swin_51']['sha256']
fit=rows(W/lock['training']['manifest'])
def balanced(pool,n):
    groups=defaultdict(list)
    for r in pool:groups[(r['pattern'],r['extrusion_class'])].append(r)
    assert len(groups)==6
    result=[]
    for i,k in enumerate(sorted(groups)):
        count=n//6+(i<n%6)
        result.extend(groups[k][j] for j in rng.choice(len(groups[k]),count,replace=False))
    return result
real=balanced([r for r in fit if r['domain']=='real'],2000)
syn=balanced([r for r in fit if r['domain']=='synthetic'],1000)
synids={r['image_id'] for r in syn}
syn_dev=balanced([r for r in fit if r['domain']=='synthetic' and r['image_id'] not in synids],600)
rosters={'real_fit':real,'synthetic_fit':syn,'synthetic_dev':syn_dev}
for name in ['validation','calibration','evaluation']:
    rosters[name]=rows(W/f'research_phase10/manifests/{name}.csv')
seen=set();hashes=set();decoded=set();summary={}
for name,rs in rosters.items():
    ids={r['image_id'] for r in rs};hs={r['sha256'] for r in rs};ds={r['decoded_sha256'] for r in rs}
    assert len(ids)==len(rs) and not seen&ids and not hashes&hs and not decoded&ds,name
    seen|=ids;hashes|=hs;decoded|=ds
    table(R/f'{name}_roster.csv',rs)
    summary[name]=dict(n=len(rs),strata=dict(Counter('/'.join((r['domain'],r['pattern'],r['extrusion_class'])) for r in rs)))
official=rows(W/'research_phase11/manifests/official_test.csv.gz')
assert not seen&{r['image_id'] for r in official}
assert not hashes&{r['byte_sha256'] for r in official}
dump(R/'split_audit.json',dict(seed=1502,partitions=summary,official_previously_examined=True,official_used_for_selection=False,exact_overlap=0,perceptual='Existing Phase 11 dHash distances cover official test only; no verified run IDs. Development splits can share near duplicates.'))
weight=W/'research_phase8c/weights/mobile.pth'
assert sha(weight)=='8738ca797c879b547d18bbd15da5736ff2557b2036a9af72225393ca61759a04'
m=mobilenet_v3_large();m.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True))
device='cuda' if torch.cuda.is_available() else 'cpu'
m=m.features.to(device).eval();torch.set_num_threads(4)
root=W/'research_audit/raw_data/extracted'
import time
start=time.perf_counter()
with torch.inference_mode():
    for name,rs in rosters.items():
        path=R/f'cache/{name}.npy'
        arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.float16,shape=(len(rs),960,7,7))
        for i in range(0,len(rs),32):
            imgs=[]
            for r in rs[i:i+32]:
                with Image.open(root/r['relative_path']) as im:imgs.append(np.asarray(im.convert('RGB')).copy())
            x=torch.from_numpy(np.stack(imgs)).float().permute(0,3,1,2).to(device)/255
            x=(x-torch.tensor([.485,.456,.406],device=device)[None,:,None,None])/torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
            z=m(x);assert tuple(z.shape[1:])==(960,7,7)
            arr[i:i+len(z)]=z.float().cpu().numpy()
        arr.flush()
dump(R/'feature_run.json',dict(seconds=time.perf_counter()-start,device=device,torch=torch.__version__,feature_shape=[960,7,7],backbone='frozen ImageNet MobileNetV3-Large',sha256=sha(weight)))
print('Feature extraction complete',flush=True)
