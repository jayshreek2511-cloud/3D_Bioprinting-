"""GPU-only latency and JPEG-decode plus preprocessing/transfer latency on validation."""
from statistics import median
import time
import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision.models.swin_transformer import ShiftedWindowAttention
from architectures import R,CFG,model,prior,Attn
from run import load,load_rows,save_json

def macs(m,sample):
    counts=[]
    def hook(layer,inputs,output):
        if isinstance(layer,nn.Conv2d):
            counts.append(output[0].numel()*(layer.in_channels//layer.groups)*layer.kernel_size[0]*layer.kernel_size[1])
        elif isinstance(layer,nn.Linear):
            counts.append(output[0].numel()*layer.in_features)
        elif isinstance(layer,nn.MultiheadAttention):
            b,n,d=inputs[0].shape
            counts.append(4*n*d*d+2*n*n*d)
        elif isinstance(layer,Attn):
            b,n,d=inputs[0].shape
            counts.append(2*n*n*d)
        elif isinstance(layer,ShiftedWindowAttention):
            b,h,w,d=inputs[0].shape
            m1,m2=layer.window_size
            n=m1*m2
            windows=((h+m1-1)//m1)*((w+m2-1)//m2)
            counts.append(windows*(4*n*d*d+2*n*n*d))
    types=(nn.Conv2d,nn.Linear,nn.MultiheadAttention,Attn,ShiftedWindowAttention)
    handles=[l.register_forward_hook(hook) for l in m.modules() if isinstance(l,types)]
    m(sample[:1])
    for handle in handles:handle.remove()
    return sum(counts)

def main():
    prior.runtime()
    recipes=load(R/'configs/recipes.json')
    lock=load(R/'configs/lock.json')
    rows=[v for v in load_rows() if v['partition']=='validation'][:64]
    x=prior.read_pixels(rows)
    results={}
    for name,arm in recipes.items():
        tag=f'{name}_{arm}_82001_2000_51'
        model_path=R/'checkpoints'/f"{tag}_{lock['best'][tag]}.pt"
        m=model(name,51).to('cuda',memory_format=torch.channels_last).eval()
        m.load_state_dict(torch.load(model_path,weights_only=True,map_location='cpu')['state'])
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            z=prior.normalized(x)
            ops=macs(m,z)
            bvalues={}
            for b in (1,64):
                for _ in range(12):m(z[:b])
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                resident=torch.cuda.memory_allocated()
                gpu=[]
                for _ in range(25):
                    begin,end=[torch.cuda.Event(enable_timing=True) for i in range(2)]
                    begin.record()
                    m(z[:b])
                    end.record()
                    end.synchronize()
                    gpu.append(begin.elapsed_time(end))
                workspace=(torch.cuda.max_memory_allocated()-resident)/2**20
                full=[]
                for _ in range(7):
                    start=time.perf_counter()
                    inputs=prior.read_pixels(rows[:b])
                    m(prior.normalized(inputs)).float().cpu()
                    full.append((time.perf_counter()-start)*1000)
                bvalues[str(b)]=dict(gpu_ms=median(gpu),end_to_end_ms=median(full),gpu_min_ms=min(gpu),
                                      gpu_max_ms=max(gpu),forward_workspace_mib=workspace)
        results[name]=dict(macs=ops,params=sum(x.numel() for x in m.parameters()),**bvalues)
        print(name,results[name],flush=True)
    save_json(R/'results/benchmark.json',results)

if __name__=='__main__':main()
