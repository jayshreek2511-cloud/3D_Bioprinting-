from common import *
import torch,time,platform,os,shutil,subprocess,sys
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
import torchvision,scipy,sklearn,matplotlib,PIL
torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
device='cuda' if torch.cuda.is_available() else 'cpu'
def cmd(args):
 try:
  p=subprocess.run(args,cwd=W,capture_output=True,text=True,timeout=20);return dict(code=p.returncode,output=p.stdout.strip(),error=p.stderr.strip())
 except Exception as e:return dict(error=str(e))
env=dict(os=platform.platform(),python=sys.version,torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.version.cuda,cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,gpu_bytes=torch.cuda.get_device_properties(0).total_memory if device=='cuda' else None,disk_free=shutil.disk_usage(W).free,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__,pillow=PIL.__version__,environment={k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','CUBLAS_WORKSPACE_CONFIG']},git=cmd(['git','-C','github_staging_3D_Bioprinting','status','--short','--branch']),gpu_snapshot=cmd(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu','--format=csv,noheader']))
dump(R/'reproducibility/environment.json',env)
lock=load(W/'research_phase11/FINAL_TEST_LOCK.json');checks=[]
for key in ['Swin_51','Mobile_51','R18_51']:
 p=W/lock['models'][key]['source'];m=build(key,device)
 with torch.inference_mode():z=m(torch.zeros(1,3,224,224,device=device))
 checks.append(dict(model=key,path=str(p.relative_to(W)),size=p.stat().st_size,sha256=sha(p),matches_lock=sha(p)==lock['models'][key]['sha256'],strict_load=True,smoke_shape=list(z.shape),finite=bool(torch.isfinite(z).all())))
 del m
dump(R/'reproducibility/checkpoints.json',checks)
# Recalculate historical official metrics from saved logits, without new inference or selection.
manifest=[r for r in read(W/'research_phase11/manifests/official_test.csv.gz') if r['status']=='readable']
z=read(W/'research_phase11/results/predictions_Swin_51.csv.gz')
assert [r['image_id'] for r in manifest]==[r['image_id'] for r in z]
y=np.array([LABELS.index(r['label']) for r in manifest]);p=np.array([[float(r[k]) for k in LABELS] for r in z]).argmax(1)
met=metric(y,p);ref=load(W/'research_phase11/results/classification.json')['Swin_51']['released']['all']
assert abs(met['macro_f1']-ref['macro_f1'])<1e-12 and abs(met['accuracy']-ref['accuracy'])<1e-12
# Reconstruct selected Phase 15 fusion metrics from saved confusion matrices.
fusion=load(W/'research_phase15/limitation1/results.json');errors=[]
for r in fusion:
 c=np.array(r['confusion']);d=c.diagonal();f=np.divide(2*d,c.sum(0)+c.sum(1),out=np.zeros(3,float),where=c.sum(0)+c.sum(1)!=0).mean()
 errors.append(abs(f-r['macro_f1']))
# Refit only the scalar calibration temperature on the same 300 calibration rows.
cal=read(W/'research_phase10/results/Swin_full_51_s7512_calibration.csv')
ev=read(W/'research_phase10/results/Swin_full_51_s7512_evaluation.csv')
cy=np.array([LABELS.index(r['label']) for r in cal]);cz=np.array([[float(r[k]) for k in LABELS] for r in cal])
ti,_=np.array_split(np.random.default_rng(1501).permutation(len(cy)),2)
fun=lambda t:float(np.mean(logsumexp(cz[ti]/t,axis=1)-cz[ti,cy[ti]]/t))
t=float(minimize_scalar(fun,bounds=(.05,10),method='bounded').x)
ey=np.array([LABELS.index(r['label']) for r in ev]);ez=np.array([[float(r[k]) for k in LABELS] for r in ev]);pr=probs(ez/t)
ece=lambda p:sum((b==i).mean()*abs(float(p.max(1)[b==i].mean())-float((p.argmax(1)==ey)[b==i].mean())) for i in range(10) if (b==i).any()) if False else None
b=np.minimum((pr.max(1)*10).astype(int),9)
ece=sum((b==i).mean()*abs(float(pr.max(1)[b==i].mean())-float((pr.argmax(1)==ey)[b==i].mean())) for i in range(10) if (b==i).any())
saved=read(W/'research_phase15/limitation3/calibration.csv');s=next(r for r in saved if r['group']=='all' and r['mode']=='scaled')
dump(R/'reproducibility/recalculations.json',dict(official=dict(status='exact recalculation from saved predictions',n=len(y),accuracy=met['accuracy'],macro_f1=met['macro_f1'],matches_saved=True),hybrid=dict(status='confusion-matrix recalculation only; no saved per-image head predictions or retraining',records=len(fusion),max_f1_discrepancy=float(max(errors))),uncertainty=dict(status='exact recalculation from saved logits',temperature=t,scaled_ece=ece,saved_temperature=load(W/'research_phase15/limitation3/protocol.json')['temperature'],saved_ece=float(s['ece']),matches=bool(abs(ece-float(s['ece']))<1e-12))))
# Reproduce the Phase 14 FP32 benchmark panel and protocol.
dev=read(W/'research_phase10/manifests/evaluation.csv')
idx=np.random.default_rng(1402).choice(len(dev),120,replace=False);dev=[dev[int(i)] for i in idx]
assert [r['image_id'] for r in dev]==[r['image_id'] for r in read(W/'research_phase14/limitation5/benchmark_roster.csv')]
images=[]
for r in dev:
 with Image.open(W/'research_audit/raw_data/extracted'/r['relative_path']) as im:images.append(im.convert('RGB').copy())
x=tensor(images,device)
y=np.array([LABELS.index(r['extrusion_class']) for r in dev]);out=[]
old=read(W/'research_phase14/limitation5/benchmark.csv')
for key in ['Swin_51','Mobile_51','R18_51']:
 m=build(key,device).to(memory_format=torch.channels_last);xx=x.to(memory_format=torch.channels_last)
 def sync():
  if device=='cuda':torch.cuda.synchronize()
 with torch.inference_mode():
  pred=torch.cat([m(v).float().cpu() for v in xx.split(16)]).argmax(1).numpy()
  for _ in range(20):m(xx[:1])
  sync();times=[]
  for _ in range(3):
   for v in xx.split(1):
    sync();start=time.perf_counter();m(v);sync();times.append((time.perf_counter()-start)*1000)
 ref=next(r for r in old if r['model']==key.split('_')[0] and r['mode']=='fp32')
 out.append(dict(model=key,n=len(y),status='approximate timing reproduction',macro_f1=metric(y,pred)['macro_f1'],mean_ms=float(np.mean(times)),p95_ms=float(np.quantile(times,.95)),saved_f1=float(ref['macro_f1']),saved_mean_ms=float(ref['mean_ms']),saved_p95_ms=float(ref['p95_ms'])))
 write(R/f'reproducibility/timing_{key}.csv',[dict(repeat=i//120,index=i%120,ms=v) for i,v in enumerate(times)])
 del m
write(R/'reproducibility/latency_replay.csv',out)
print('Reproducibility checks complete',out)

