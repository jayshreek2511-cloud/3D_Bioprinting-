from pathlib import Path
import csv,gzip,hashlib,json,os,sys
R=Path(__file__).resolve().parents[1]; W=R.parent; P=W/'research_phase10'
A=W/'research_audit'; SOURCE=A/'raw_data/extracted'
LABELS=('good','under','over')
MODELS=('Swin','R18','Mobile')
def sha(p):
    with p.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,value):
    q=p.with_suffix('.pending')
    q.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    q.replace(p)
def read(p):
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt',encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def write(p,rows):
    it=iter(rows); first=next(it)
    q=p.with_name(p.name+'.pending')
    opener=gzip.open if p.suffix=='.gz' else open
    with opener(q,'wt',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(first));w.writeheader();w.writerow(first);w.writerows(it)
    q.replace(p)
def locked():
    path=R/'FINAL_TEST_LOCK.json'
    assert (R/'FINAL_TEST_LOCK.sha256').read_text().split()[0]==sha(path)
    return load(path)
