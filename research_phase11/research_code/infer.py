from common import *
import numpy as np
import torch
sys.dont_write_bytecode=True
sys.path.insert(0,str(W/'research_phase8c/scripts'))
from architectures import model,prior

def get_model(key,entry):
    a,seed=key.split('_')
    path=W/entry['source']; assert sha(path)==entry['sha256']
    m=model(a,int(seed)).to('cuda',memory_format=torch.channels_last).eval()
    m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['state'])
    return m

def main():
    conf=locked()
    for path,digest in conf['source_sha256'].items():assert sha(W/path)==digest,path
    assert torch.__version__==conf['torch']
    integrity=load(R/'results/integrity.json'); roster=R/'manifests/official_test.csv.gz'
    assert sha(roster)==integrity['manifest_sha256']
    rows=[r for r in read(roster) if r['status']=='readable']
    n=len(rows); assert n==integrity['readable']
    cache=np.load(R/'pixels.npy',mmap_mode='r')
    prior.runtime()
    for key,entry in conf['models'].items():
        out=R/'results'/f'predictions_{key}.csv.gz'
        if out.exists():
            assert [x['image_id'] for x in read(out)]==[x['image_id'] for x in rows]
            continue
        m=get_model(key,entry)
        logits=np.empty((n,3),np.float32)
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i in range(0,n,64):
                x=torch.from_numpy(np.array(cache[i:min(i+64,n)],copy=True)).to('cuda')
                logits[i:i+len(x)]=m(prior.normalized(x)).float().cpu().numpy()
                if i%32768==0:print(key,i+len(x),flush=True)
        assert np.isfinite(logits).all()
        write(out,(dict(image_id=r['image_id'],**{k:float(j) for k,j in zip(LABELS,z,strict=True)})
                   for r,z in zip(rows,logits,strict=True)))
        del m
        torch.cuda.empty_cache()
        print(key,'scored',n,flush=True)
if __name__=='__main__':main()
