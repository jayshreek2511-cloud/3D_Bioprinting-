"""Measure warmed inference and convolutional MACs without opening evaluation."""
import statistics
import torch
from train import R,CFG,MODEL_NAMES,Classifier,normalized,runtime,dump
from lock import load

def main():
    runtime()
    torch.manual_seed(871)
    x=normalized(torch.randint(0,256,(64,224,224,3),device='cuda',dtype=torch.uint8))
    choice=load(R/'configs/selection.json')
    names=[*MODEL_NAMES,*(['F01','F02'] if choice['fusion_gate'] else [])]
    out={}
    for name in names:
        model=Classifier(name,51).to('cuda',memory_format=torch.channels_last).eval()
        conv=[]
        def measure(item,inputs,y):
            conv.append(y[0].numel()*(item.in_channels//item.groups)*item.kernel_size[0]*item.kernel_size[1])
        handles=[layer.register_forward_hook(measure) for layer in model.modules() if isinstance(layer,torch.nn.Conv2d)]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            model(x)
            for h in handles:h.remove()
            for _ in range(8):model(x)
            times=[]
            for _ in range(15):
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record()
                model(x)
                end.record()
                end.synchronize()
                times.append(begin.elapsed_time(end))
        out[name]=dict(batch=64,convolutional_macs=sum(conv),median_cuda_ms=statistics.median(times),
                       min_cuda_ms=min(times),max_cuda_ms=max(times))
    dump(R/'results/cost_benchmark.json',out)
    print(out)

if __name__=='__main__':
    main()
