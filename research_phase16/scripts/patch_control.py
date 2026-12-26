from common import *
from PIL import Image
import torch
torch.set_num_threads(4)
device='cuda' if torch.cuda.is_available() else 'cpu'
m=build('Swin_51',device)
cases=read(R/'explainability/attribution_summary.csv')
panel={r['image_id']:r for r in read(R/'explainability/selection.csv')}
out=[]
with torch.inference_mode():
 for c in cases:
  r=panel[c['image_id']]
  with Image.open(W/'research_audit/raw_data/extracted'/r['relative_path']) as im:x=tensor([im.convert('RGB')],device)
  z=m(x)[0];target=LABELS.index(c['target']);p=z.softmax(0)[target]
  for which in ['highest','lowest']:
   tile=int(c[which+'_tile']);row,col=divmod(tile,4);src=row*4+(col+1)%4;sr,sc=divmod(src,4)
   q=x.clone();q[:,:,row*56:(row+1)*56,col*56:(col+1)*56]=x[:,:,sr*56:(sr+1)*56,sc*56:(sc+1)*56]
   v=m(q)[0];prob=v.softmax(0)
   out.append(dict(image_id=c['image_id'],region=which,tile=tile,source_tile=src,original=LABELS[int(z.argmax())],perturbed=LABELS[int(v.argmax())],original_target_probability=float(p),perturbed_target_probability=float(prob[target]),confidence_change=float(prob[target]-p),logit_change=float(v[target]-z[target]),flip=bool(v.argmax()!=z.argmax())))
write(R/'explainability/local_patch_replacement.csv',out)
print('Local replacement controls',len(out))
