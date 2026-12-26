from pathlib import Path
import csv,gzip,json,hashlib,sys,platform,shutil
from collections import Counter
import numpy as np
R=Path(__file__).resolve().parents[1]; W=R.parent
def rows(p):
    with (gzip.open(p,'rt',encoding='utf-8-sig',newline='') if p.suffix=='.gz' else p.open(encoding='utf-8-sig',newline='')) as f:
        yield from csv.DictReader(f)
def dump(p,x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf-8')
def table(p,items):
    items=list(items)
    if not items:return
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def metrics(y,p):
    c=np.bincount(3*y+p,minlength=9).reshape(3,3)
    return cm_metrics(c)
def cm_metrics(c):
    d=np.diag(c); a=c.sum(1); b=c.sum(0)
    div=lambda x,y:np.divide(x,y,out=np.zeros(3,dtype=float),where=y!=0)
    precision=div(d,b);recall=div(d,a);f=div(2*d,a+b)
    return dict(n=int(c.sum()),accuracy=float(d.sum()/c.sum()),macro_f1=float(f.mean()),balanced_accuracy=float(recall.mean()),precision=precision.tolist(),recall=recall.tolist(),f1=f.tolist(),confusion=c.tolist())
