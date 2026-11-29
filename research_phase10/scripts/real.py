"""Matched real-only versus mixed-source comparison using eligible train images."""
from collections import Counter,defaultdict
import random
from full import R10,P9,C,t,torch,np,prior,prepare_full,decode_cache,DiskBatches

def key(r):return r['pattern'],r['extrusion_class']

def roster():
    full,_=prepare_full()
    mixed=t.rows(P9/'manifests/nested_balanced.csv.gz')
    real=defaultdict(list);syn=defaultdict(list)
    for r in full:
        (real if r['domain']=='real' else syn)[key(r)].append(r)
    for k in sorted(real):
        random.Random(10532).shuffle(real[k])
        random.Random(10533).shuffle(syn[k])
    small=Counter(map(key,mixed[:50000]))
    targets=small.copy()
    # Limit unique real-only allocation by available real stratum capacity.
    for _ in range(50000):
        choices=[k for k in targets if targets[k]<len(real[k]) and targets[k]//2<len(syn[k])]
        k=min(choices,key=lambda a:(targets[a],a))
        targets[k]+=1
    def ordered(pools,count):
        return [r for k in sorted(count) for r in pools[k][:count[k]]]
    r50=ordered(real,small);r100=ordered(real,targets)
    syn_count={k:targets[k]//2 for k in targets}
    for k in sorted(targets):
        if sum(syn_count.values())==50000:break
        if targets[k]%2:syn_count[k]+=1
    remaining={k:targets[k]-syn_count[k] for k in targets}
    m100=ordered(real,remaining)+ordered(syn,syn_count)
    design={'real_50000':r50,'real_100000':r100,'matchedmix_100000':m100}
    assert len(r50)==50000 and len(r100)==len(m100)==100000
    assert {r['image_id'] for r in r50}<={r['image_id'] for r in r100}
    assert Counter(map(key,m100))==targets and sum(r['domain']=='synthetic' for r in m100)==50000
    for name,v in design.items():
        p=R10/'manifests'/f'{name}.csv.gz'
        if p.exists():assert t.rows(p)==v
        else:t.csv_out(p,v)
    t.dump(R10/'results/real_design.json',dict(real_50={'/'.join(k):v for k,v in small.items()},
             real_100={'/'.join(k):v for k,v in targets.items()},synthetic_in_matched_mix={'/'.join(k):v for k,v in syn_count.items()},
             balanced_100={'/'.join(k):v for k,v in Counter(map(key,mixed[:100000])).items()},
             eligibility_limit={'/'.join(k):len(v) for k,v in real.items()}))
    return design

def run():
    prior.runtime()
    valid=t.cohort('validation'); v=prior.read_pixels(valid)
    for name,data in roster().items():
        p=R10/'manifests'/f'{name}.csv.gz'
        disk=decode_cache(data,name,t.sha(p))
        xx=torch.from_numpy(np.array(disk,copy=True)).to('cuda')
        for seed in C['paired_seeds']:
            for a in C['real_only_models']:
                t.snapshots(a,data,xx,seed,C['real_only_updates'],f'{a}_{name}_{seed}',valid,v)
        del xx,disk
        torch.cuda.empty_cache()

def run_full_real():
    prior.runtime()
    full,p=prepare_full()
    indices=np.fromiter((i for i,r in enumerate(full) if r['domain']=='real'),np.int64)
    data=[full[i] for i in indices]
    assert len(data)==C['full_real_count']
    protected={field:{r[field] for name in ('validation','calibration','evaluation') for r in t.cohort(name)}
               for field in ('sha256','decoded_sha256')}
    assert all(r[field] not in protected[field] for r in data for field in protected)
    roster_path=R10/'manifests/full_real_ids.csv.gz'
    compact=[dict(image_id=r['image_id'],catalogue_offset=int(i)) for r,i in zip(data,indices,strict=True)]
    if roster_path.exists():assert [r['image_id'] for r in t.rows(roster_path)]==[r['image_id'] for r in data]
    else:t.csv_out(roster_path,compact)
    disk=DiskBatches(decode_cache(full,'full_eligible',t.sha(p)))
    class RealBatches:
        def __getitem__(self,positions):return disk[indices[positions]]
    valid=t.cohort('validation'); v=prior.read_pixels(valid)
    steps=C['full_real_updates']
    for seed in C['paired_seeds']:
        ix,signature=t.order(data,seed,steps[-1])
        assert len(np.unique(ix.ravel()[:len(data)]))==len(data)
        t.dump(R10/'manifests'/f'full_real_order_{seed}.json',dict(hash=signature,unique=len(data),
               updates=steps[-1],wrap_repeats=ix.size-len(data),catalogue_sha256=t.sha(roster_path)))
        for a in C['real_only_models']:
            t.snapshots(a,data,RealBatches(),seed,steps,f'{a}_fullreal_{seed}',valid,v)

if __name__=='__main__':
    import sys
    if '--prepare' in sys.argv:roster()
    elif '--full-real' in sys.argv:run_full_real()
    else:run()
