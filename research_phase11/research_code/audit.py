from common import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from PIL import Image
import numpy as np

def inspect(row):
    path=SOURCE/row['relative_path']
    if not path.is_file():return ('missing','','',None)
    blob=path.read_bytes(); digest=hashlib.sha256(blob).hexdigest()
    try:
        with Image.open(BytesIO(blob)) as im:
            rgb=np.asarray(im.convert('RGB'))
            if rgb.shape!=(224,224,3):return ('wrong_shape',digest,'',None)
            h=hashlib.sha256(f'{im.size}:RGBA:'.encode()); h.update(im.convert('RGBA').tobytes())
            return ('readable',digest,h.hexdigest(),rgb)
    except (OSError,ValueError):return ('corrupt',digest,'',None)

def main():
    conf=locked()
    path=A/'manifests/image_manifest.csv'
    assert sha(path)==load(W/'research_phase9/results/eligibility.json')['archive_manifest_sha256']
    tests=[]; counts={k:Counter() for k in ('sha256','decoded_sha256')}; train={k:set() for k in counts}
    expected_folders=set()
    for row in read(path):
        if row['split']=='test':
            tests.append(row); expected_folders.add((SOURCE/row['relative_path']).parent)
        for key in counts:
            if row[key]:
                counts[key][row[key]]+=1
                if row['split']=='train':train[key].add(row[key])
    tests.sort(key=lambda r:r['relative_path'])
    assert len({r['image_id'] for r in tests})==len(tests)
    expected={r['relative_path'] for r in tests}
    disk={p.relative_to(SOURCE).as_posix() for base in SOURCE.iterdir() if base.is_dir()
          for folder in base.glob('*/test') if folder.is_dir() for p in folder.rglob('*')
          if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')}
    # Score the immutable released inventory. Local extras are recorded separately.
    work=R/'pixels.building'; cache=np.lib.format.open_memmap(work,mode='w+',dtype=np.uint8,shape=(len(tests),224,224,3))
    audited=[]; changed=0; pixels=0
    current={k:Counter() for k in counts}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0,len(tests),2048):
            group=tests[start:start+2048]
            for row,(status,digest,dec,rgb) in zip(group,pool.map(inspect,group),strict=True):
                match=status=='readable' and digest==row['sha256'] and dec==row['decoded_sha256']
                changed+=int(status=='readable' and not match)
                if rgb is not None:cache[pixels]=rgb; index=pixels; pixels+=1
                else:index=-1
                for k,v in (('sha256',digest),('decoded_sha256',dec)):
                    if v:current[k][v]+=1
                audited.append(dict(image_id=row['image_id'],relative_path=row['relative_path'],domain=row['domain'],
                    pattern=row['pattern'],label=row['extrusion_class'],status=status,cache_index=index,
                    archive_byte=row['sha256'],archive_pixel=row['decoded_sha256'],byte_sha256=digest,pixel_sha256=dec,
                    dhash=row['dhash'] if match else '',archive_match=int(match),
                    printing_run_id=row['printing_run_id'],augmentation_directory=row['augmentation_directory']))
            if start%16384==0:print('audited',len(audited),flush=True)
    exact_cross={k:set() for k in counts}
    for row in audited:
        archived={'sha256':row['archive_byte'],'decoded_sha256':row['archive_pixel']}
        observed={'sha256':row['byte_sha256'],'decoded_sha256':row['pixel_sha256']}
        for key in counts:
            a=archived[key]; b=observed[key]
            duplicate=bool((a and counts[key][a]>1) or (b and (current[key][b]>1 or b in train[key])))
            cross=bool((a and a in train[key]) or (b and b in train[key]))
            row['exact_'+key]=int(duplicate); row['cross_'+key]=int(cross)
            if cross:exact_cross[key].add(b if b in train[key] else a)
        row['leakage_filtered']=int(row['status']=='readable' and not(row['exact_sha256'] or row['exact_decoded_sha256']))
    assert not changed, f'{changed} readable files diverge from the release fingerprints'
    cache.flush(); del cache; work.replace(R/'pixels.npy')
    write(R/'manifests/official_test.csv.gz',audited)
    summary=dict(expected_release=122380,archived_rows=len(tests),local_image_files=len(disk),
      untracked_paths=sorted(disk-expected),expected_paths_missing=sorted(expected-disk),readable=pixels,
      local_changed=changed,status=dict(Counter(r['status'] for r in audited)), strata={},exact={},
      archive_provenance_sha256=sha(path),manifest_sha256=sha(R/'manifests/official_test.csv.gz'))
    for name,rows in [('release',audited),('readable',[r for r in audited if r['status']=='readable']),
                      ('filtered',[r for r in audited if r['leakage_filtered']])]:
        summary['strata'][name]={'/'.join(k):n for k,n in sorted(Counter((r['domain'],r['pattern'],r['label']) for r in rows).items())}
    for k in counts:
        digest_field='byte_sha256' if k=='sha256' else 'pixel_sha256'
        summary['exact'][k]=dict(affected_test_images=sum(r['exact_'+k] for r in audited),
             within_current_test_groups=sum(n>1 for n in current[k].values()),
             within_current_test_members=sum(n for n in current[k].values() if n>1),
             cross_partition_test_images=sum(r['cross_'+k] for r in audited),cross_partition_groups=len(exact_cross[k]))
    save(R/'results/integrity.json',summary)
    print('Audit complete',pixels,summary['exact'],flush=True)
if __name__=='__main__':main()
