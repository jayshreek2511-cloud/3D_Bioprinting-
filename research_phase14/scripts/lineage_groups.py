from common import *
from collections import defaultdict
out=R/'limitation4'
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
fit=list(rows(W/lock['training']['manifest']))
test=[r for r in rows(W/'research_phase11/manifests/official_test.csv.gz') if r['status']=='readable']
records=[]
for field,tfield in [('sha256','byte_sha256'),('decoded_sha256','pixel_sha256')]:
    for partition,data,key in [('fit',fit,field),('test',test,tfield)]:
        for domain in ['all','real','synthetic']:
            subset=[r for r in data if domain=='all' or r['domain']==domain]
            counts=Counter(r[key] for r in subset if r.get(key))
            records.append(dict(hash=field,partition=partition,domain=domain,rows=len(subset),unique=len(counts),duplicate_excess=sum(n-1 for n in counts.values()),duplicate_pairs=sum(n*(n-1)//2 for n in counts.values())))
    lookup={r[field]:r for r in fit if r.get(field)}
    for fd in ['real','synthetic']:
        train={k:r for k,r in lookup.items() if r['domain']==fd}
        for td in ['real','synthetic']:
            subset=[r for r in test if r['domain']==td]
            hits=[r for r in subset if r.get(tfield) in train]
            records.append(dict(hash=field,partition='fit_'+fd+'_to_test',domain=td,rows=len(subset),unique=len({r[tfield] for r in hits}),duplicate_excess=len(hits),duplicate_pairs=sum(1 for r in hits)))
table(out/'duplicate_relationships.csv',records)
table(out/'duplicate_class_distribution.csv',[dict(domain=d,label=c,count=n) for (d,c),n in sorted(Counter((r['domain'],r['label']) for r in test if r['leakage_filtered']!='1').items())])
fields=['printing_run_id','source_image_id','source_video_id','material_id','nozzle_id','camera_id','augmentation_directory']
sample=list(rows(W/'research_audit/manifests/image_manifest.csv'))
dump(out/'lineage_inventory.json',{k:dict(nonempty=sum(bool(r.get(k) and r[k].lower() not in ('unknown','unavailable')) for r in sample),distinct=len({r[k] for r in sample if r.get(k) and r[k].lower() not in ('unknown','unavailable')})) for k in fields})
# Proxy groups are connected components of dHash edges in the sampled development cohort.
neighbors=list(rows(out/'development_neighbors.csv'))
dev={r['image_id']:r for r in rows(W/'research_phase10/manifests/evaluation.csv')}
hashes=np.array([int(dev[r['query_id']]['dhash'],16) for r in neighbors],np.uint64)
correct=np.array([r['correct']=='True' for r in neighbors])
rng=np.random.default_rng(1405);results=[]
for threshold in [3,4,6]:
    parent=list(range(len(hashes)))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,h in enumerate(hashes):
        for j in np.flatnonzero(np.bitwise_count(h^hashes[i+1:])<=threshold)+i+1:
            parent[find(int(j))]=find(i)
    groups=defaultdict(list)
    for i in range(len(hashes)):groups[find(i)].append(i)
    sizes=np.array([len(g) for g in groups.values()]);good=np.array([correct[g].sum() for g in groups.values()])
    draws=rng.integers(0,len(sizes),size=(2000,len(sizes)))
    acc=good[draws].sum(1)/sizes[draws].sum(1)
    results.append(dict(threshold=threshold,groups=len(sizes),largest=int(sizes.max()),accuracy=float(correct.mean()),proxy_bootstrap_lo=float(np.quantile(acc,.025)),proxy_bootstrap_hi=float(np.quantile(acc,.975))))
table(out/'proxy_group_bootstrap.csv',results)
print(results)
