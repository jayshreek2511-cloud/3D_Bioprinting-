from common import *
from scipy.special import softmax
from collections import Counter
# Audit dHash proximity across Phase 15 partitions.
names=['real_fit','synthetic_fit','synthetic_dev','validation','calibration','evaluation']
rosters={n:rows(R/f'{n}_roster.csv') for n in names}
near=[]
for i,a in enumerate(names):
    ref=np.array([int(r['dhash'],16) for r in rosters[a]],np.uint64)
    for b in names[i+1:]:
        query=np.array([int(r['dhash'],16) for r in rosters[b]],np.uint64)
        d=np.concatenate([np.bitwise_count(v[:,None]^ref[None,:]).min(1) for v in np.array_split(query,32)])
        for threshold in [0,3,4,6]:
            near.append(dict(reference=a,query=b,threshold=threshold,query_n=len(query),within_distance=int((d<=threshold).sum())))
table(R/'split_perceptual_proximity.csv',near)
# Evaluate the frozen selective policy by true class and group.
protocol=json.loads((R/'limitation3/protocol.json').read_text())
cal=rows(W/'research_phase10/results/Swin_full_51_s7512_calibration.csv')
for folder,file in [('limitation3','evaluation'),('limitation3/simulation','simulation')]:
    data=rows(W/f'research_phase10/results/Swin_full_51_s7512_{file}.csv')
    y=np.array([LABELS.index(r['label']) for r in data])
    p=softmax(np.array([[float(r[k]) for k in LABELS] for r in data])/protocol['temperature'],axis=1)
    thresholds=rows(R/folder/'selective.csv')
    results=[]
    for row in thresholds:
        if row['group']!='all':continue
        if row['method']=='confidence':score=p.max(1)
        elif row['method']=='entropy':score=(p*np.log(np.maximum(p,1e-300))).sum(1)
        else:
            z=np.sort(p,axis=1);score=z[:,-1]-z[:,-2]
        accepted=score>=float(row['threshold']);err=p.argmax(1)!=y
        for k,label in enumerate(LABELS):
            mask=y==k;n=int(mask.sum());a=accepted&mask
            results.append(dict(method=row['method'],target=row['target'],label=label,n=n,accepted=int(a.sum()),referred=int((mask&~accepted).sum()),incorrect_accepted=int((a&err).sum()),false_acceptance_per_class=float((a&err).sum()/n) if n else None,selective_risk=float((a&err).sum()/a.sum()) if a.any() else None))
    table(R/folder/'class_policy.csv',results)
    # Paired image bootstrap of NLL change, conditional on the fitted temperature.
    z=np.array([[float(r[k]) for k in LABELS] for r in data])
    raw=softmax(z,axis=1);scaled=p
    delta=-np.log(np.maximum(scaled[np.arange(len(y)),y],1e-300))+np.log(np.maximum(raw[np.arange(len(y)),y],1e-300))
    rng=np.random.default_rng(1505);means=[float(delta[rng.integers(0,len(y),len(y))].mean()) for _ in range(2000)]
    dump(R/folder/'nll_uncertainty.json',dict(n=len(y),scaled_minus_raw=float(delta.mean()),image_bootstrap_95=np.quantile(means,[.025,.975]).tolist(),seed=1505,assumption='Independent images, fixed temperature'))
print('Split proximity and class policy analyses complete')
