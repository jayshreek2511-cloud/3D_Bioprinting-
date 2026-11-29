"""Measure synchronized end-to-end cascade latency on two explicit image panels."""
from collections import defaultdict
import os,platform
import time
from evaluate import R10,W,P9,C,t,torch,np,prior,read_lock
from policies import uncertainty

def main():
    lock=read_lock(True)
    prior.runtime()
    from policies import load,tab,save
    data=load('results/policies.json')
    ev=t.rows(R10/'manifests/evaluation.csv')
    strata=defaultdict(list)
    for i,r in enumerate(ev):strata[r['pattern'],r['extrusion_class']].append(i)
    rng=np.random.default_rng(10771)
    balanced=np.concatenate([rng.choice(v,20,replace=False) for v in strata.values()])
    eligible=t.load(P9/'results/eligibility.json')['natural_strata']
    w=np.array([eligible[f"real/{r['pattern']}/{r['extrusion_class']}"]/len(strata[r['pattern'],r['extrusion_class']])
                       for r in ev],float)
    natural=rng.choice(len(ev),120,p=w/w.sum(),replace=False)
    panels={'balanced':balanced,'natural_proxy':natural}
    all_results=[];weights={}
    for budget,samples in lock['selected'].items():
        xmodels={}
        old=data[f'{budget}/51']
        parameters=old['policies']
        for a in t.MODELS:
            rec=lock['entries'][samples[f'{a}_51']]
            check=W/rec['source']
            assert t.sha(check)==rec['sha256']
            m=t.model(a,51).to('cuda',memory_format=torch.channels_last).eval()
            m.load_state_dict(torch.load(check,map_location='cpu',weights_only=True)['state'])
            xmodels[a]=m
        weights[budget]={a:sum(p.numel() for p in m.parameters()) for a,m in xmodels.items()}
        names=[*t.MODELS,'R18/ensemble','Mobile/ensemble',*[f'{a}/entropy/{q}/replace' for a in ('R18','Mobile') for q in (20,30)]]
        if budget=='full':names+=['R18/entropy/20/mean','R18/entropy/20/weighted']
        def probability(name,x):
            return torch.softmax(xmodels[name](x).float()/old['temperature'][name],dim=-1).cpu().numpy()[0]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            sample=prior.normalized(prior.read_pixels(ev[:1]))
            for _ in range(20):
                for a in t.MODELS:probability(a,sample)
            for panel,idx in panels.items():
                for rep in range(3):
                    for i in rng.permutation(idx):
                        r=ev[int(i)]
                        for name0 in rng.permutation(names):
                            name=str(name0)
                            a=name.split('/')[0]; z=parameters[name]
                            start=time.perf_counter()
                            x=prior.normalized(prior.read_pixels([r]))
                            p=probability(a,x)
                            route=z['kind']=='ensemble'
                            if z['kind']=='cascade':
                                route=float(uncertainty(p[None],z['router'])[0])>=z['cutoff']
                            if route:
                                q=probability('Swin',x)
                                weight=.5 if z['kind']=='ensemble' else z['swin_weight']
                                p=(1-weight)*p+weight*q
                            _=int(p.argmax())
                            all_results.append(dict(budget=budget,panel=panel,repeat=rep,policy=name,
                                 image_id=r['image_id'],pattern=r['pattern'],label=r['extrusion_class'],
                                 routed=int(route),ms=(time.perf_counter()-start)*1000))
                        # End each image with synchronization already enforced by the CPU handoff.
        print('timed budget',budget,flush=True)
    tab('results/timing_trials.csv',all_results)
    save('results/timing_hardware.json',dict(gpu=torch.cuda.get_device_name(),bf16=True,torch=torch.__version__,
         cuda=torch.version.cuda,os=platform.platform(),python=platform.python_version(),
         cpu=os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor(),
         batch=1,repeats=3,n_per_panel=120,warmup=20,model_parameters=weights,
         warm_resident_model_peak_mib=torch.cuda.max_memory_allocated()/2**20))
    print('Completed measured sequential timing',flush=True)

if __name__=='__main__':main()
