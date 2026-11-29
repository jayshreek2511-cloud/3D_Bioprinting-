from common import *
from collections import defaultdict
import numpy as np
import torch,torchvision,platform
from infer import get_model,prior

def main():
    lock=locked()
    timing=P/'results/timing_trials.csv'
    series=defaultdict(list)
    selected={'Swin','R18','Mobile'}
    controls=[]
    for r in read(timing):
        if r['budget']=='full' and r['policy'] in selected:
            series[r['policy'],r['panel']].append(float(r['ms']))
            controls.append(r)
    write(R/'results/frozen_phase10_standalone_timing.csv.gz',controls)
    records=defaultdict(dict)
    for (model,panel),nums in series.items():
        vals=np.quantile(nums,[.5,.95,.99])
        records[model+'_51'][panel]=dict(n=len(nums),mean=float(np.mean(nums)),median=float(vals[0]),p95=float(vals[1]),p99=float(vals[2]))
    prior.runtime()
    host=torch.cuda.get_device_name()
    x=torch.zeros((1,3,224,224),device='cuda').contiguous(memory_format=torch.channels_last)
    overhead=torch.cuda.memory_allocated()
    for key in [lock['primary'],*lock['comparators']]:
        torch.cuda.reset_peak_memory_stats()
        m=get_model(key,lock['models'][key])
        resident=torch.cuda.memory_allocated()-overhead
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for _ in range(20):m(x).cpu()
            peak=torch.cuda.max_memory_allocated()-overhead
            convolutions=[]
            def count_conv(layer, inputs, output):
                kh,kw=layer.kernel_size
                convolutions.append(output.numel()*(layer.in_channels//layer.groups)*kh*kw)
            hooks=[layer.register_forward_hook(count_conv) for layer in m.modules() if isinstance(layer,torch.nn.Conv2d)]
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],with_flops=True) as prof:
                m(x).cpu()
            for hook in hooks:hook.remove()
        ops={e.key:e.flops for e in prof.key_averages() if e.flops}
        # Count convolution modules once, including grouped/depthwise layers. Use
        # profiled leaf GEMMs for linear and attention MACs.
        macs=sum(convolutions)+sum(v for k,v in ops.items() if k in ('aten::mm','aten::addmm','aten::bmm'))//2
        records[key].update(parameters=sum(p.numel() for p in m.parameters()),macs=macs,
                            resident_mib=resident/2**20,peak_allocated_mib=peak/2**20,
                            analytic_conv_macs=sum(convolutions),raw_profiler_flops=ops)
        del m
        torch.cuda.empty_cache()
    save(R/'results/computational.json',dict(models=dict(records),timing_source=timing.relative_to(W).as_posix(),
         timing_source_sha256=sha(timing),timing_hardware=load(P/'results/timing_hardware.json'),
         supplement=dict(gpu=host,torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,os=platform.platform())))
if __name__=='__main__':main()

