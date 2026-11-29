"""Shared decoded cache, model-update calibration and disk/RAM audit."""
import ctypes, os, shutil,time
import numpy as np
from PIL import Image
import torch
from common import *

def ram():
    class Stat(ctypes.Structure):
        _fields_=[('size',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in
             ('total_phys','avail_phys','total_page','avail_page','total_virtual','avail_virtual','avail_extended')]
    s=Stat(); s.size=ctypes.sizeof(s)
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
    return s.total_phys,s.avail_phys

def decode(row,verify=False):
    path=SRC/row['relative_path']
    if verify:assert sha(path)==row['sha256'],str(path)
    with Image.open(path) as im:data=np.asarray(im.convert('RGB'))
    assert data.shape==(224,224,3)
    return data

def cache_nested(n):
    manifest=R/'manifests'/'nested_balanced.csv.gz'
    sig=load(R/'configs/inputs.json')['nested']
    assert sha(manifest)==sig
    rows0=rows(manifest)[:n]
    path=R/'cache'/f'nested_{n}.npy'
    meta=path.with_suffix('.json')
    if meta.exists():
        assert load(meta)==dict(count=n,source=sig)
        data=np.load(path,mmap_mode='r')
        assert data.shape==(n,224,224,3)
        return rows0,data
    lower=sorted([(int(p.stem.split('_')[-1]),p) for p in (R/'cache').glob('nested_*.json')
                 if int(p.stem.split('_')[-1])<n],reverse=True)
    old=0
    tmp=path.with_suffix('.building')
    data=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(n,224,224,3))
    if lower:
        old,oldmeta=lower[0]
        assert load(oldmeta)==dict(count=old,source=sig)
        data[:old]=np.load(oldmeta.with_suffix('.npy'),mmap_mode='r')
    for i in range(old,n):data[i]=decode(rows0[i],verify=True)
    data.flush();del data
    tmp.replace(path)
    dump(meta,dict(count=n,source=sig))
    return rows0,np.load(path,mmap_mode='r')

def main():
    from torch.nn import functional as f
    prior.runtime()
    pre=rows(R/'manifests/nested_balanced.csv.gz')[:768]
    total,available=ram()
    t0=time.perf_counter();x=np.stack([decode(r,verify=True) for r in pre]);read_s=time.perf_counter()-t0
    begin=time.perf_counter(); x=torch.from_numpy(x).to('cuda');torch.cuda.synchronize()
    upload=time.perf_counter()-begin
    result=dict(gpu=torch.cuda.get_device_name(),gpu_free=torch.cuda.mem_get_info()[0],gpu_total=torch.cuda.mem_get_info()[1],
                ram_total=total,ram_available=available,free_disk=shutil.disk_usage(R).free,
                torch=torch.__version__,cuda=torch.version.cuda,jpeg_sha_images_per_s=len(pre)/read_s,
                upload_images_per_s=len(pre)/upload,pilot={})
    for a in MODELS:
        m=model(a,51).to('cuda',memory_format=torch.channels_last)
        recipe=HP[REC[a]]
        opt=torch.optim.AdamW(m.parameters(),lr=recipe['lr'],weight_decay=recipe['wd'],fused=True)
        torch.cuda.reset_peak_memory_stats()
        ys=torch.arange(64,device='cuda')%3
        t=0
        for i in range(24):
            if i==4:
                torch.cuda.synchronize()
                t=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=m(prior.normalized(x[i%12*64:(i%12+1)*64]))
                loss=f.cross_entropy(z,ys)
            loss.backward();opt.step()
        torch.cuda.synchronize()
        assert torch.isfinite(loss)
        result['pilot'][a]=dict(seconds_step=(time.perf_counter()-t)/20,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    dump(R/'results'/'compute_pilot.json',result)
    print(result,flush=True)

if __name__=='__main__':main()
