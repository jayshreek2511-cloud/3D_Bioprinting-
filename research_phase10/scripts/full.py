"""Reuse Phase 9 training, paired ordering, and atomic optimizer/RNG resume."""
from pathlib import Path
import sys, time, math, os
R10=Path(__file__).resolve().parents[1]
W=R10.parent
P9=W/'research_phase9'
sys.dont_write_bytecode=True
sys.path.insert(0,str(P9/'scripts'))
import train9 as t
from train9 import np,torch,prior
t.R=R10
C=t.load(R10/'configs/protocol.json')
inputs=t.load(P9/'configs/inputs.json')

def budget_gate(a,step,seconds):
    # Time includes checkpoint I/O and physical page reads, from the retained first 180 steps.
    if step==180 and not (R10/'results'/f'pilot_{a}.json').exists():
        step_s=seconds/180
        bound=step_s*7512*6/3600
        t.dump(R10/'results'/f'pilot_{a}.json',dict(model=a,steps=step,total_seconds=seconds,
              seconds_per_step=step_s,estimated_hours_if_all_as_slow=bound))
        print('measured streaming pilot',a,round(step_s,4),'s/update, six-run bound',round(bound,2),'h',flush=True)
        if bound>=C['soft_gpu_hours']:
            raise RuntimeError('Measured streaming throughput exceeded the initial budget bound')

def decode_cache(data,name,digest):
    root=R10/'cache'
    path=root/f'{name}.npy'
    side=root/f'{name}.json'
    work=root/f'{name}.building'
    mark=root/f'{name}.progress.json'
    if path.exists():
        assert t.load(side)==dict(digest=digest,n=len(data))
        return np.load(path,mmap_mode='r')
    if mark.exists():
        logical=t.load(mark)
        assert logical['digest']==digest and logical['n']==len(data)
        done=logical['committed']
        mm=np.lib.format.open_memmap(work,mode='r+')
    else:
        done=0
        mm=np.lib.format.open_memmap(work,mode='w+',dtype=np.uint8,shape=(len(data),224,224,3))
    from concurrent.futures import ThreadPoolExecutor
    began=time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(done,len(data),2048):
            end=min(len(data),i+2048)
            for k,x in enumerate(pool.map(lambda row:t.decode(row,verify=True),data[i:end]),i):
                mm[k]=x
            mm.flush()
            t.dump(mark,dict(digest=digest,n=len(data),committed=end))
            if end%16384==0 or end==len(data):
                print('cached',name,end,'of',len(data),'seconds',round(time.perf_counter()-began),flush=True)
    del mm
    work.replace(path)
    t.dump(side,dict(digest=digest,n=len(data)))
    return np.load(path,mmap_mode='r')

class DiskBatches:
    """Reorder physical page access inside a batch while retaining paired logical order."""
    def __init__(self,arr):self.arr=arr
    def __getitem__(self,ix):
        order=np.argsort(ix)
        data=self.arr[ix[order]]
        return data[np.argsort(order)]

def prepare_full():
    p=P9/'manifests/full_eligible.csv.gz'
    assert t.sha(p)==inputs['catalogue']
    data=t.rows(p)
    assert len(data)==C['full_count'] and all('/train/' in r['relative_path'] for r in data)
    assert len({r['image_id'] for r in data})==len(data)
    protected={r['image_id'] for name in ('validation','calibration','evaluation') for r in t.cohort(name)}
    assert not protected & {r['image_id'] for r in data}
    for s in C['paired_seeds']:
        ix,tag=t.order(data,s,7512)
        assert len(np.unique(ix[:].ravel()))==len(data) and len(np.unique(ix.ravel()[:len(data)]))==len(data)
        t.dump(R10/'manifests'/f'full_order_{s}.json',dict(hash=tag,unique=len(data),updates=7512,
               total_exposures=7512*64,wrap_repeats=7512*64-len(data)))
    return data,p

def run_full():
    t.prior.runtime()
    full,p=prepare_full()
    data=decode_cache(full,'full_eligible',t.sha(p))
    valid=t.cohort('validation')
    v=prior.read_pixels(valid)
    # Validate and forecast at first durable training snapshot without throwing away that pilot.
    original=t.prior.save
    def measured(path,obj):
        original(path,obj)
        if path.name.endswith('_resume.pt') and obj.get('step')==180:
            budget_gate(path.name.split('_')[0],180,obj['seconds'])
    t.prior.save=measured
    try:
        for seed in C['paired_seeds']:
            for a in t.MODELS:
                t.snapshots(a,full,DiskBatches(data),seed,C['full_updates'],f'{a}_full_{seed}',valid,v)
    finally:t.prior.save=original

if __name__=='__main__':run_full()
