from common import *
import torch,time,copy,platform
from PIL import Image
from torchvision.models import swin_t,mobilenet_v3_large,resnet18
from torch import nn
out=R/'limitation5'
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
dev=list(rows(W/'research_phase10/manifests/evaluation.csv'))
rng=np.random.default_rng(1402)
idx=rng.choice(len(dev),120,replace=False)
dev=[dev[int(i)] for i in idx]
labels=['good','under','over']
assert all(r['domain']=='real' for r in dev)
table(out/'benchmark_roster.csv',[{k:r[k] for k in ('image_id','pattern','extrusion_class')} for r in dev])
root=W/'research_audit/raw_data/extracted'
images=[]
for r in dev:
    with Image.open(root/r['relative_path']) as im:
        assert im.size==(224,224)
        images.append(np.asarray(im.convert('RGB')).copy())
x=torch.from_numpy(np.stack(images)).float().permute(0,3,1,2)/255
x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
y=np.array([labels.index(r['extrusion_class']) for r in dev])
torch.set_num_threads(4)
torch.backends.cudnn.benchmark=False
device='cuda' if torch.cuda.is_available() else 'cpu'
if device=='cuda': x=x.to(device,memory_format=torch.channels_last)
else:x=x.contiguous()
def build(name):
    if name=='Swin':m=swin_t(num_classes=3)
    elif name=='Mobile':m=mobilenet_v3_large();m.classifier[-1]=nn.Linear(m.classifier[-1].in_features,3)
    else:m=resnet18(num_classes=3)
    e=lock['models'][name+'_51']; path=W/e['source']
    assert sha(path)==e['sha256']
    state=torch.load(path,map_location='cpu',weights_only=True)['state']
    if name=='R18':
        mapping={'stem.0.':'conv1.','stem.1.':'bn1.','stem.4.':'layer1.','stem.5.':'layer2.','stem.6.':'layer3.','deep.':'layer4.','head.':'fc.'}
        state={next((v+k[len(a):] for a,v in mapping.items() if k.startswith(a)),k):value for k,value in state.items()}
    m.load_state_dict(state)
    return m.eval()
records=list(rows(out/'benchmark.csv')) if (out/'benchmark.csv').exists() else []
failures=[]
completed={(r['model'],r['mode']) for r in records}
for name in ['Swin','Mobile','R18']:
    base=build(name).to(device,memory_format=torch.channels_last).eval()
    with torch.inference_mode():
        ref=torch.cat([base(z).float().cpu() for z in x.split(16)])
    modes=['fp32']+(['bf16','fp16'] if device=='cuda' and torch.cuda.is_bf16_supported() else [])
    if name=='Swin':modes+=['dynamic_int8_cpu']
    for mode in modes:
        if (name,mode) in completed:continue
        try:
            m=base; inp=x; devname=device
            if mode=='dynamic_int8_cpu':
                m=torch.ao.quantization.quantize_dynamic(build(name),{nn.Linear},dtype=torch.qint8).eval()
                inp=x.cpu().contiguous();devname='cpu'
            def call(z):
                if mode in ('bf16','fp16'):
                    with torch.autocast('cuda',dtype=torch.bfloat16 if mode=='bf16' else torch.float16):return m(z)
                return m(z)
            def sync():
                if devname=='cuda':torch.cuda.synchronize()
            with torch.inference_mode():
                logits=torch.cat([call(z).float().cpu() for z in inp.split(16)])
                assert torch.isfinite(logits).all()
                for _ in range(20):call(inp[:1])
                sync()
                if devname=='cuda':
                    torch.cuda.reset_peak_memory_stats()
                times=[]
                for rep in range(3):
                    for z in inp.split(1):
                        sync(); start=time.perf_counter();call(z);sync()
                        times.append((time.perf_counter()-start)*1000)
                peak=torch.cuda.max_memory_allocated()/2**20 if devname=='cuda' else None
            met=metrics(y,logits.argmax(1).numpy())
            import io
            buf=io.BytesIO();torch.save(m.state_dict(),buf)
            records.append(dict(model=name,mode=mode,device=devname,n=len(y),accuracy=met['accuracy'],macro_f1=met['macro_f1'],good_f1=met['f1'][0],under_f1=met['f1'][1],over_f1=met['f1'][2],agreement=float((logits.argmax(1)==ref.argmax(1)).float().mean()),max_logit_difference=float((logits-ref).abs().max()),mean_ms=float(np.mean(times)),median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),p99_ms=float(np.quantile(times,.99)),throughput_images_s=1000/float(np.mean(times)),serialized_bytes=buf.tell(),peak_cuda_allocated_mib=peak))
            table(out/'benchmark.csv',records)
            table(out/(name+'_'+mode+'_timings.csv'),[dict(repeat=i//len(y),index=i%len(y),ms=t) for i,t in enumerate(times)])
            print(name,mode,flush=True)
        except Exception as e:
            failures.append(dict(model=name,mode=mode,error=str(e)[:1000]))
    del base
dump(out/'failures.json',failures)
dump(out/'benchmark_environment.json',dict(device=device,gpu=torch.cuda.get_device_name() if device=='cuda' else None,torch=torch.__version__,threads=torch.get_num_threads(),batch=1,warmup=20,repetitions=3,seed=1402,precision='autocast where specified',timing='resident input, synchronized model forward only; peak CUDA allocator includes resident inputs and model',platform=platform.platform()))
