from common import *
from collections import Counter
out=[]
for key in ['Swin_51','Mobile_51','R18_51']:
 model=key.split('_')[0]
 new=[r for r in read(R/f'robustness/logits_{key}.csv.gz') if r['condition']=='clean' and r['domain']=='real']
 old={r['image_id']:r for r in read(W/f'research_phase10/results/{model}_full_51_s7512_evaluation.csv')}
 assert all(r['image_id'] in old for r in new)
 a=np.array([[float(r[k]) for k in LABELS] for r in new]);b=np.array([[float(old[r['image_id']][k]) for k in LABELS] for r in new])
 y=np.array([LABELS.index(r['label']) for r in new])
 out.append(dict(model=key,n=len(y),prediction_agreement=float((a.argmax(1)==b.argmax(1)).mean()),disagreements=int((a.argmax(1)!=b.argmax(1)).sum()),max_logit_difference=float(np.abs(a-b).max()),new_f1=metric(y,a.argmax(1))['macro_f1'],saved_panel_f1=metric(y,b.argmax(1))['macro_f1'],precision_note='New FP32 versus archived evaluation precision and batch protocol'))
dump(R/'reproducibility/clean_prediction_replay.json',out)
print(out)
