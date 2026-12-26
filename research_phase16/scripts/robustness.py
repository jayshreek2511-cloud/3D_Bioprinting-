from common import *
from PIL import Image,ImageEnhance,ImageFilter
import io,time
import torch
cfg=load(R/'config.json')
torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.backends.cudnn.benchmark=False
device='cuda' if torch.cuda.is_available() else 'cpu'
root=W/'research_audit/raw_data/extracted'
real=read(W/'research_phase10/manifests/evaluation.csv')
syn=read(W/'research_phase15/synthetic_dev_roster.csv')
fit=read(W/'research_phase10/manifests/full_eligible_ids.csv.gz')
fitids={r['image_id'] for r in fit}
assert not fitids & {r['image_id'] for r in real}
rng=np.random.default_rng(cfg['seed']);panel=[]
for domain,source,n in [('real',real,cfg['real_per_pattern_class']),('synthetic',syn,cfg['synthetic_per_pattern_class'])]:
 for pattern in ['line','infill']:
  for label in LABELS:
   pool=sorted([r for r in source if r['pattern']==pattern and r['extrusion_class']==label],key=lambda r:r['image_id'])
   for i in rng.choice(len(pool),n,replace=False):
    r=pool[int(i)]
    assert sha(root/r['relative_path'])==r['sha256']
    panel.append(dict(image_id=r['image_id'],relative_path=r['relative_path'],domain=domain,pattern=pattern,label=label,sha256=r['sha256'],training_exposed=r['image_id'] in fitids))
write(R/'robustness/panel.csv',panel)
def perturb(im,kind,level,id):
 v=cfg['perturbations'][kind][level-1]
 seed=int.from_bytes(hashlib.sha256(f"{cfg['seed']}:{id}:{kind}:{level}".encode()).digest()[:8],'little')
 rng=np.random.default_rng(seed)
 if kind=='brightness':return ImageEnhance.Brightness(im).enhance(v)
 if kind=='contrast':return ImageEnhance.Contrast(im).enhance(v)
 if kind=='noise_sd_255':
  a=np.asarray(im,dtype=np.float32);return Image.fromarray(np.clip(a+rng.normal(0,v,a.shape),0,255).astype('uint8'))
 if kind=='blur_radius':return im.filter(ImageFilter.GaussianBlur(v))
 if kind=='jpeg_quality':
  f=io.BytesIO();im.save(f,format='JPEG',quality=v);f.seek(0)
  with Image.open(f) as a:return a.convert('RGB').copy()
 if kind=='rotation_degrees':return im.rotate(v if rng.random()<.5 else -v,resample=Image.Resampling.BILINEAR,fillcolor=(128,128,128))
 if kind=='occlusion_square_px':
  a=im.copy();x=int(rng.integers(0,im.width-v+1));y=int(rng.integers(0,im.height-v+1));a.paste((128,128,128),(x,y,x+v,y+v));return a
 raise ValueError(kind)
if __name__=='__main__':
 ims=[]
 for r in panel:
  with Image.open(root/r['relative_path']) as im:ims.append(im.convert('RGB').copy())
 conditions=[('clean',0)]+[(k,l) for k in cfg['perturbations'] for l in [1,2,3]]
 times={}
 for key in cfg['models']:
  m=build(key,device);out=[];start=time.perf_counter()
  with torch.inference_mode():
   for kind,level in conditions:
    for i in range(0,len(panel),cfg['batch']):
     chunk=panel[i:i+cfg['batch']]
     imgs=[ims[j] if kind=='clean' else perturb(ims[j],kind,level,panel[j]['image_id']) for j in range(i,i+len(chunk))]
     z=m(tensor(imgs,device)).float().cpu().numpy()
     assert np.isfinite(z).all()
     for r,v in zip(chunk,z):out.append(dict(model=key,condition=kind,level=level,image_id=r['image_id'],domain=r['domain'],pattern=r['pattern'],label=r['label'],**dict(zip(LABELS,map(float,v)))))
  write(R/f'robustness/logits_{key}.csv.gz',out);times[key]=time.perf_counter()-start
  print(key,len(out),times[key],flush=True);del m
 dump(R/'robustness/runtime.json',dict(device=device,seconds=times,conditions=len(conditions),n=len(panel)))
