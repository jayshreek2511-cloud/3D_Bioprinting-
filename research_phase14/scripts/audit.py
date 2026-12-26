from common import *
import torch,torchvision
A=R/'limitation4'
lock=json.loads((W/'research_phase11/FINAL_TEST_LOCK.json').read_text(encoding='utf-8-sig'))
entry=lock['models'][lock['primary']]
assert sha(W/entry['source'])==entry['sha256']
env=dict(python=sys.version,torch=torch.__version__,torchvision=torchvision.__version__,cuda=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,gpu_bytes=torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,disk_free_bytes=shutil.disk_usage(W).free,platform=platform.platform(),git_status=__import__('subprocess').check_output(['git','-C',str(W/'github_staging_3D_Bioprinting'),'status','--short','--branch'],text=True).strip())
dump(R/'environment.json',env)
fit=list(rows(W/lock['training']['manifest']))
test=[r for r in rows(W/'research_phase11/manifests/official_test.csv.gz') if r['status']=='readable']
pred=list(rows(W/'research_phase11/results/predictions_Swin_51.csv.gz'))
assert [r['image_id'] for r in test]==[r['image_id'] for r in pred]
labels=['good','under','over']
y=np.array([labels.index(r['label']) for r in test]);p=np.array([[float(r[k]) for k in labels] for r in pred]).argmax(1)
dist={r['image_id']:int(r['distance']) for r in rows(W/'research_phase11/manifests/perceptual_masks.csv.gz')}
exact=np.array([r['leakage_filtered']=='1' for r in test])
distance=np.array([dist.get(r['image_id'],-1) for r in test])
masks={'released':np.ones(len(test),bool),'exact_filtered':exact,**{f'dhash_gt_{k}':exact&(distance>k) for k in (3,4,6)}}
rng=np.random.default_rng(1401); records=[];detail={}
for name,mask in masks.items():
    m=metrics(y[mask],p[mask]); detail[name]=m
    c=np.array(m['confusion']);draw=rng.multinomial(int(c.sum()),c.ravel()/c.sum(),size=2000).reshape(-1,3,3)
    diag=np.diagonal(draw,axis1=1,axis2=2);den=draw.sum(1)+draw.sum(2)
    f=np.divide(2*diag,den,out=np.zeros_like(diag,dtype=float),where=den!=0).mean(1)
    lo,hi=np.quantile(f,[.025,.975])
    records.append(dict(mask=name,retained=m['n'],affected=len(test)-m['n'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy'],image_bootstrap_lo=lo,image_bootstrap_hi=hi))
    detail[name]['strata']=dict(Counter('/'.join((r['domain'],r['pattern'],r['label'])) for r,b in zip(test,mask) if b))
    for i,k in enumerate(labels):
        detail[name].setdefault('class_metrics',{})[k]={v:m[v][i] for v in ('precision','recall','f1')}
table(A/'perceptual_metrics.csv',records);dump(A/'class_and_stratum_metrics.json',detail)
def counts(data,key):
    c=Counter(r[key] for r in data if r.get(key))
    return c
def keyhash(r):return r.get('sha256') or r.get('byte_sha256')
dup=[]
for field,tk in [('byte','byte_sha256'),('decoded','pixel_sha256')]:
    fk='sha256' if field=='byte' else 'decoded_sha256'
    tr=Counter(r[fk] for r in fit if r.get(fk))
    for domain in ('all','real','synthetic'):
        subset=[r for r in test if domain=='all' or r['domain']==domain]
        ev=Counter(r[tk] for r in subset if r.get(tk))
        dup.append(dict(hash_type=field,domain=domain,fit_unique=len(tr),fit_duplicate_rows=sum(v-1 for v in tr.values()),test_unique=len(ev),test_duplicate_rows=sum(v-1 for v in ev.values()),test_rows_matching_fit=sum(v for k,v in ev.items() if k in tr)))
table(A/'exact_duplicates.csv',dup)
lineage={k:dict(nonempty=sum(bool(r.get(k) and r[k]!='unknown') for r in test),examples=sorted(set(r.get(k,'') for r in test))[:8]) for k in ['printing_run_id','augmentation_directory','relative_path']}
dump(A/'lineage_fields.json',lineage)
dump(R/'baseline_audit.json',dict(primary=lock['primary'],checkpoint_sha256=entry['sha256'],fit_rows=len(fit),test_rows=len(test),metrics=detail['released'],protocol='Frozen official evaluation replay only; no selection',seed=1401,bootstrap='2000 unstratified image-level multinomial draws; conditional on frozen predictions'))
print(records,dup,flush=True)
