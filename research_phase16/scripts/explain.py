from common import *
from PIL import Image
import torch
from torchvision.models import swin_t
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(4);torch.manual_seed(1603)
device='cuda' if torch.cuda.is_available() else 'cpu'
m=build('Swin_51',device)
random=swin_t(num_classes=3).to(device).eval()
root=W/'research_audit/raw_data/extracted'
real=read(W/'research_phase10/manifests/evaluation.csv')
saved=read(W/'research_phase10/results/Swin_full_51_s7512_evaluation.csv')
assert [r['image_id'] for r in real]==[r['image_id'] for r in saved]
syn=read(R/'robustness/panel.csv')
clean={r['image_id']:r for r in read(R/'robustness/logits_Swin_51.csv.gz') if r['condition']=='clean' and r['domain']=='synthetic'}
pool=[]
for r,z in zip(real,saved):
 pool.append(dict(image_id=r['image_id'],relative_path=r['relative_path'],domain='real',pattern=r['pattern'],label=r['extrusion_class'],z=[float(z[k]) for k in LABELS]))
for r in syn:
 if r['domain']=='synthetic':
  pool.append(dict(image_id=r['image_id'],relative_path=r['relative_path'],domain='synthetic',pattern=r['pattern'],label=r['label'],z=[float(clean[r['image_id']][k]) for k in LABELS]))
for r in pool:
 p=probs(np.array(r['z']));r['pred']=LABELS[int(p.argmax())];r['confidence']=float(p.max())
selected=[];seen=set()
def take(candidates,reason,n):
 for r in candidates:
  if r['image_id'] in seen:continue
  selected.append((r,reason));seen.add(r['image_id']);n-=1
  if n==0:break
for domain in ['real','synthetic']:
 group=[r for r in pool if r['domain']==domain]
 # Fixed hash order within correct-class strata; explicit confidence-tail sampling for errors.
 order=lambda r:hashlib.sha256(('1603:'+r['image_id']).encode()).hexdigest()
 for label in LABELS:
  take(sorted([r for r in group if r['label']==label and r['pred']==label],key=order),domain+'_correct_'+label,1)
 take(sorted([r for r in group if r['pred']!=r['label']],key=lambda r:-r['confidence']),domain+'_high_confidence_error',2)
 take(sorted(group,key=lambda r:r['confidence']),domain+'_low_confidence',2)
write(R/'explainability/selection.csv',[dict(image_id=r['image_id'],relative_path=r['relative_path'],domain=r['domain'],pattern=r['pattern'],label=r['label'],selection_prediction=r['pred'],selection_confidence=r['confidence'],reason=why) for r,why in selected])
def grad(model,x,target):
 x=x.detach().clone().requires_grad_(True)
 z=model(x);g=torch.autograd.grad(z[0,target],x)[0]
 return z.detach(),(g*x).abs().sum(1)[0].detach()
def sim(a,b):
 x=a.flatten().cpu().numpy();y=b.flatten().cpu().numpy()
 return float(spearmanr(x,y).statistic) if np.std(x)>0 and np.std(y)>0 else None
results=[];patches=[]
for index,(r,why) in enumerate(selected):
 with Image.open(root/r['relative_path']) as im:im=im.convert('RGB').copy()
 x=tensor([im],device)
 with torch.no_grad():z=m(x);target=int(z.argmax(1).item());p=float(z.softmax(1)[0,target])
 _,sal=grad(m,x,target);_,rep=grad(m,x,target);rz,rsal=grad(random,x,target)
 gen=torch.Generator(device=device).manual_seed(1603+index)
 _,nsal=grad(m,x+torch.randn(x.shape,generator=gen,device=device)*.02,target)
 # 4x4 gray tile occlusion, same target class for every intervention.
 tiles=[];masked=[]
 gray=tensor([Image.new('RGB',(224,224),(128,128,128))],device)
 for i in range(16):
  yy=(i//4)*56;xx=(i%4)*56;a=x.clone();a[:,:,yy:yy+56,xx:xx+56]=gray[:,:,yy:yy+56,xx:xx+56];masked.append(a)
 with torch.no_grad():
  zz=m(torch.cat(masked));pp=zz.softmax(1)
  for i in range(16):
   tiles.append(float(z[0,target]-zz[i,target]))
   patches.append(dict(image_id=r['image_id'],tile=i,logit_drop=tiles[-1],target_probability=float(pp[i,target]),prediction=LABELS[int(zz[i].argmax())],flip=bool(zz[i].argmax()!=target)))
 hot=int(np.argmax(tiles));cold=int(np.argmin(tiles))
 results.append(dict(image_id=r['image_id'],domain=r['domain'],reason=why,target=LABELS[target],clean_probability=p,randomized_prediction=LABELS[int(rz.argmax())],repeat_spearman=sim(sal,rep),randomized_spearman=sim(sal,rsal),noise_spearman=sim(sal,nsal),highest_tile=hot,highest_logit_drop=tiles[hot],lowest_tile=cold,lowest_logit_drop=tiles[cold],high_tile_flip=bool(patches[-16+hot]['flip']),low_tile_flip=bool(patches[-16+cold]['flip'])))
 if index%4==0:
  fig,axs=plt.subplots(4,3,figsize=(8,10))
 row=index%4
 for ax in axs[row]:ax.axis('off')
 axs[row,0].imshow(im);axs[row,0].set_title(f"{why}\n{r['label']} → {LABELS[target]}",fontsize=8)
 axs[row,1].imshow(im);axs[row,1].imshow(sal.cpu().numpy(),cmap='magma',alpha=.55);axs[row,1].set_title('Gradient × input',fontsize=8)
 axs[row,2].imshow(np.array(tiles).reshape(4,4),cmap='coolwarm');axs[row,2].set_title('Tile logit drop',fontsize=8)
 if row==3 or index==len(selected)-1:
  fig.tight_layout();fig.savefig(R/f'explainability/attribution_{index//4+1}.png',dpi=130);plt.close(fig)
write(R/'explainability/attribution_summary.csv',results)
write(R/'explainability/tile_occlusion.csv',patches)
print('Attribution cases',len(results),'tiles',len(patches))
