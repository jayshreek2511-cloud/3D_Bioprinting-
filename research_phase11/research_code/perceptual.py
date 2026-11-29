from common import *
import numpy as np

def main():
    conf=locked()
    fit=W/conf['training']['manifest']; assert sha(fit)==conf['training']['sha256']
    hashes=np.unique(np.fromiter((int(r['dhash'],16) for r in read(fit)),np.uint64))
    roster=list(read(R/'manifests/official_test.csv.gz'))
    rows=[r for r in roster if r['leakage_filtered']=='1' and r['dhash']]
    values,inverse=np.unique(np.array([int(r['dhash'],16) for r in rows],np.uint64),return_inverse=True)
    best=np.empty(len(values),dtype=np.uint8)
    for start in range(0,len(values),40):
        match=np.bitwise_count(values[start:start+40,None]^hashes[None,:]).min(1)
        best[start:start+len(match)]=match
        if start%10000==0:print('dHash queries completed',start+len(match),flush=True)
    write(R/'manifests/perceptual_masks.csv.gz',
          (dict(image_id=r['image_id'],distance=int(best[j])) for r,j in zip(rows,inverse,strict=True)))
    print('Perceptual sensitivity complete',len(rows),flush=True)
if __name__=='__main__':main()
