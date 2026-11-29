"""Generate common fit-vs-evaluation dHash masks without reading evaluation image pixels."""
import csv,gzip,itertools
from full import R10,P9,t,np
def main():
    forms={'10000':P9/'manifests/nested_balanced.csv.gz','50000':P9/'manifests/nested_balanced.csv.gz',
           '100000':P9/'manifests/nested_balanced.csv.gz','full':P9/'manifests/full_eligible.csv.gz'}
    ev=t.rows(R10/'manifests/evaluation.csv')
    f=np.array([int(r['dhash'],16) for r in ev],np.uint64)
    for name in ('real_50000','real_100000','matchedmix_100000'):
        forms[name]=R10/'manifests'/f'{name}.csv.gz'
    hash_fields=('sha256','decoded_sha256')
    protected={field:{r[field] for name in ('validation','calibration','evaluation')
                      for r in t.rows(R10/'manifests'/f'{name}.csv')} for field in hash_fields}
    out=[]; exact={}
    for b,file in forms.items():
        natural_or_source=not b.isdecimal()
        with gzip.open(file,'rt',encoding='utf-8-sig',newline='') as z:
            rr=csv.DictReader(z)
            fit=rr if natural_or_source else itertools.islice(rr,int(b))
            tally=dict(fit_count=0,sha256_overlap=0,decoded_sha256_overlap=0)
            def hashes():
                for r in fit:
                    tally['fit_count']+=1
                    for field in hash_fields:
                        tally[f'{field}_overlap']+=r[field] in protected[field]
                    yield int(r['dhash'],16)
            m=np.fromiter(hashes(),np.uint64)
        assert all(not tally[f'{field}_overlap'] for field in hash_fields), (b,tally)
        exact[b]=tally
        if b not in ('10000','50000','100000','full'):continue
        d=np.concatenate([np.bitwise_count(f[i:i+16,None]^m[None,:]).min(1) for i in range(0,len(f),16)])
        out.extend(dict(budget=b,image_id=r['image_id'],pattern=r['pattern'],label=r['extrusion_class'],
                        nearest_dhash=int(x)) for r,x in zip(ev,d,strict=True))
    t.csv_out(R10/'manifests/perceptual_masks.csv',out)
    t.dump(R10/'results/exact_overlap_audit.json',exact)

if __name__=='__main__':main()
