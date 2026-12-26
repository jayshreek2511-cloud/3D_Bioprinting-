from common import *
import torch,subprocess,tempfile,os
out=R/'limitation5'
def probe():
    from torchvision.models import swin_t
    lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
    e=lock['models']['Swin_51'];p=W/e['source'];assert sha(p)==e['sha256']
    m=swin_t(num_classes=3);m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['state']);m=m.eval().to('cuda' if torch.cuda.is_available() else 'cpu')
    x=torch.randn(1,3,224,224,device=next(m.parameters()).device)
    with torch.inference_mode():
        ref=m(x)
        if sys.argv[1]=='compile':
            import time
            t=__import__('time').perf_counter()
            compiled=torch.compile(m)
            z=compiled(x)
            if x.is_cuda:torch.cuda.synchronize()
            elapsed=(time.perf_counter()-t)*1000
            times=[]
            for _ in range(30):
                if x.is_cuda:torch.cuda.synchronize()
                t=time.perf_counter();compiled(x)
                if x.is_cuda:torch.cuda.synchronize()
                times.append((time.perf_counter()-t)*1000)
            print(json.dumps(dict(compile_ms=elapsed,mean_ms=float(np.mean(times)),p95_ms=float(np.quantile(times,.95)),max_logit_difference=float((z-ref).abs().max()),agreement=bool(z.argmax()==ref.argmax()))))
        else:
            with tempfile.TemporaryDirectory() as d:
                torch.onnx.export(m,x,str(Path(d)/'model.onnx'),opset_version=17,dynamo=False)
                print('Export succeeded')
if __name__=='__main__':
    if len(sys.argv)>1:probe()
    else:
        results={}
        with tempfile.TemporaryDirectory(prefix='phase14_compile_') as d:
            env=dict(os.environ,TORCHINDUCTOR_CACHE_DIR=d,PYTHONDONTWRITEBYTECODE='1')
            for mode in ['compile','onnx']:
                try:
                    p=subprocess.run([sys.executable,'-B',__file__,mode],capture_output=True,text=True,timeout=120,env=env)
                    results[mode]=dict(returncode=p.returncode,stdout=p.stdout[-1500:],error=p.stderr[-1800:] if p.returncode else '')
                except subprocess.TimeoutExpired:results[mode]=dict(status='timeout after 120 seconds')
        import importlib.util
        results['tensorrt_installed']=bool(importlib.util.find_spec('tensorrt'))
        dump(out/'optimized_probes.json',results)
        print({k:v.get('returncode',v.get('status')) for k,v in results.items() if isinstance(v,dict)})
