from pathlib import Path
import csv,gzip,json,hashlib
import numpy as np
R=Path(__file__).resolve().parents[1]; W=R.parent
def rows(p):
    with (gzip.open(p,'rt',encoding='utf-8-sig',newline='') if p.suffix=='.gz' else p.open(encoding='utf-8-sig',newline='')) as f:
        return list(csv.DictReader(f))
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def table(p,rs):
    if not rs:return
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
LABELS=['good','under','over']
def metrics(y,p):
    c=np.bincount(3*y+p,minlength=9).reshape(3,3)
    d=c.diagonal();a=c.sum(1);b=c.sum(0)
    div=lambda a,b:np.divide(a,b,out=np.zeros(3,float),where=b!=0)
    return dict(n=int(c.sum()),accuracy=float(d.sum()/c.sum()),macro_f1=float(div(2*d,a+b).mean()),balanced_accuracy=float(div(d,a).mean()),precision=div(d,b).tolist(),recall=div(d,a).tolist(),confusion=c.tolist())
