"""Trace actual models, replay archived H-head inference, and compare compatible predictions."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t
import torch

R=Path(__file__).resolve().parents[1]
W=R.parent
P3=W/'research_trials'
P4=W/'research_phase4'
LABELS=['good','under','over']
sys.dont_write_bytecode=True
sys.path[:0]=[str(P4/'scripts'),str(P3/'scripts'),str(P3/'checkpoints/dinov2_source')]
from controlled_learning import Network, normal_batch, metrics
from train_official import Hybrid
from dinov2.models.vision_transformer import vit_small

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def rows(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(path, data):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.DictWriter(f,list(data[0]))
        out.writeheader()
        out.writerows(data)

def shape_trace():
    hybrid=Hybrid().eval()
    res=Network('H02').eval()
    dino=vit_small(patch_size=14,init_values=1.,img_size=518,block_chunks=0).eval()
    torch.set_num_threads(4)
    out=[]
    def record(arm,side,stage,x):
        out.append(dict(arm=arm,input_px=side,stage=stage,shape='x'.join(map(str,x.shape))))
    with torch.inference_mode():
        for side in (128,224):
            image=torch.zeros((1,3,side,side))
            z=image
            for i,part in enumerate(hybrid.features,1):
                z=part(z)
                record('B04',side,f'feature stage {i}',z)
            record('B04',side,'tokens',z.flatten(2).transpose(1,2))
            if side==128:
                record('B04',side,'logits',hybrid(image))
            backbone=res.backbone
            z=image
            for name,part in [('conv1',lambda x:backbone.relu(backbone.bn1(backbone.conv1(x)))),
                              *[(k,getattr(backbone,k)) for k in ('maxpool','layer1','layer2','layer3','layer4')]]:
                z=part(z)
                record('H01/H02/H03/B02/B06',side,name,z)
            record('H01/H03/B02/B06',side,'GAP',z.mean((2,3)))
            record('H02',side,'projected spatial tokens',res.tokens(z.flatten(2).transpose(1,2)))
            if side==128:
                record('H02',side,'logits',res(image,torch.zeros(1,dtype=torch.long))[0])
            else:
                for name,check in [('B04',lambda:hybrid(image)),('H02',lambda:res(image,torch.zeros(1,dtype=torch.long)))]:
                    try:
                        check()
                    except RuntimeError as exc:
                        out.append(dict(arm=name,input_px=side,stage='full-head forward rejects grid',
                                        shape=str(exc).splitlines()[0]))
                    else:
                        raise AssertionError(name+' unexpectedly accepted 224')
        for side in (126,224):
            image=torch.zeros((1,3,side,side))
            record('B03 DINOv2',side,'patch embeddings',dino.patch_embed(image))
            record('B03 DINOv2',side,'positioned tokens including CLS',dino.prepare_tokens_with_masks(image))
            record('B03 DINOv2',side,'CLS representation',dino(image))
    write(R/'results/tensor_shapes.csv',out)
    return sum(p.numel() for p in dino.parameters()),sum(p.numel() for p in hybrid.parameters())

def compare():
    fit=rows(P3/'manifests/official_development.csv')
    fit_counts=Counter((r['partition'],r['domain'],r['pattern'],r['extrusion_class']) for r in fit)
    write(R/'manifests/data_strata.csv',[dict(partition=p,domain=d,pattern=t,label=c,n=n)
                                         for (p,d,t,c),n in sorted(fit_counts.items())])
    dev=[(i,r) for i,r in enumerate(fit) if r['partition']=='development']
    pixels=np.load(P3/'results/official_pixels.npy',mmap_mode='r')
    x=torch.from_numpy(pixels[[i for i,_ in dev]]).permute(0,3,1,2).to('cuda' if torch.cuda.is_available() else 'cpu')
    device=x.device
    pattern=torch.tensor([r['pattern']=='infill' for _,r in dev],device=device).long()
    by_id={r['image_id']:r for _,r in dev}
    predictions=[]
    result=[]
    matches=[]
    for code in ('B01','B02','B03','B04','H01','H02','H03'):
        for seed in (42,43,44):
            if code.startswith('B'):
                archived=P3/'results'/f'{code}_{seed}.json'
                meta=read(archived)
                log=P3/'results'/f'{code}_{seed}_predictions.csv'
                saved=rows(log)
                assert set(by_id)=={r['image_id'] for r in saved}
                assert all(by_id[r['image_id']]['extrusion_class']==r['actual'] for r in saved)
                batch=128
                epochs=len(meta['history'])
                best=meta['best_epoch']
                steps=epochs*47
                stem=f'{code}_{seed}'
                checkpoint=P3/'checkpoints'/f'{stem}.pt'
                score=meta['subgroup']
                total=meta['metrics']
                for k in ('real','synthetic','line','infill'):
                    picked=[r for r in saved if by_id[r['image_id']].get('domain')==k or by_id[r['image_id']].get('pattern')==k]
                    calc=metrics(np.array([LABELS.index(r['actual']) for r in picked]),
                                 np.array([LABELS.index(r['predicted']) for r in picked]))
                    assert calc['confusion']==score[k]['confusion']
            else:
                stem=f'{code}_synthetic_0.1_{seed}'
                archived=P4/'results'/f'{stem}.json'
                meta=read(archived)
                checkpoint=P4/'checkpoints'/f'{stem}.pt'
                state=torch.load(checkpoint,map_location='cpu',weights_only=True)
                model=Network(code).to(device).eval()
                model.load_state_dict(state['state'])
                assert state['step']==meta['best_step'] and state['seed']==seed
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda'):
                    pred=torch.cat([model(normal_batch(b),c)[0].argmax(1) for b,c in
                                    zip(x.split(128),pattern.split(128),strict=True)]).tolist()
                saved=[dict(image_id=r['image_id'],actual=r['extrusion_class'],predicted=LABELS[j])
                       for (_,r),j in zip(dev,pred,strict=True)]
                batch=64
                epochs='fixed updates'
                best=meta['best_step']
                steps=meta['optimizer_updates']
                score=meta['scores']
                total=None
                for k in ('real','official_synthetic','real_line','real_infill'):
                    subset=[r for r in saved if (by_id[r['image_id']]['domain']==('synthetic' if k=='official_synthetic' else 'real')
                            and (not k.startswith('real_') or by_id[r['image_id']]['pattern']==k[5:]))]
                    calc=metrics(np.array([LABELS.index(r['actual']) for r in subset]),
                                 np.array([LABELS.index(r['predicted']) for r in subset]))
                    matches.append(dict(arm=code,seed=seed,cohort=k,archived_n=score[k]['n'],
                                        replay_confusion_matches=calc['confusion']==score[k]['confusion']))
                    assert matches[-1]['replay_confusion_matches'],(code,seed,k,calc['confusion'],score[k]['confusion'])
            with checkpoint.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
            result.append(dict(arm=code,seed=seed,epochs=epochs,updates=steps,batch=batch,best=best,
                checkpoint_sha256=sha,checkpoint=checkpoint.relative_to(W).as_posix(),result=archived.relative_to(W).as_posix(),
                sampler_sha256=meta.get('sampler_sha256','not archived'),seconds=meta['seconds'],
                observed_real_exposures=meta.get('exposures',{}).get('real','not logged')))
            for r in saved:
                src=by_id[r['image_id']]
                predictions.append(dict(arm=code,seed=seed,domain=src['domain'],pattern=src['pattern'],**r))
    write(R/'results/run_inventory.csv',result)
    write(R/'results/replay_checks.csv',matches)
    write(R/'results/compatible_predictions.csv',predictions)
    ag=[]
    for seed in (42,43,44):
        for code in ('B01','B02','B03','B04','H01','H02','H03'):
            selected=[r for r in predictions if r['arm']==code and r['seed']==seed]
            cohorts={'all':selected,**{k:[r for r in selected if r['domain']==k] for k in ('real','synthetic')},
                     **{k:[r for r in selected if r['pattern']==k] for k in ('line','infill')},
                     **{f'{d}_{p}':[r for r in selected if r['domain']==d and r['pattern']==p]
                        for d in ('real','synthetic') for p in ('line','infill')}}
            for k,v in cohorts.items():
                m=metrics(np.array([LABELS.index(r['actual']) for r in v]),np.array([LABELS.index(r['predicted']) for r in v]))
                cm=np.array(m['confusion'])
                ag.append(dict(arm=code,seed=seed,cohort=k,n=m['n'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],
                              good_to_over=m['good_to_over'],defective_to_good=m['defective_to_good'],
                              **{f'{label}_{metric}':value for metric,vals in [
                              ('precision',m['precision']),('recall',m['recall']),
                              ('f1',(2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))).tolist())]
                                 for label,value in zip(LABELS,vals)}))
    write(R/'results/subgroup_metrics.csv',ag)
    indexed={(r['arm'],r['seed'],r['cohort']):r for r in ag}
    paired=[]
    for a,b in [('B02','B03'),('B01','B04'),('B02','B04'),('H01','H02'),('H03','H02')]:
        for cohort in cohorts:
            for field in ('macro_f1','good_f1','under_f1','over_f1','good_to_over','defective_to_good'):
                ds=np.array([indexed[b,s,cohort][field]-indexed[a,s,cohort][field] for s in (42,43,44)])
                mean=ds.mean()
                half=t.ppf(.975,2)*ds.std(ddof=1)/np.sqrt(3)
                paired.append(dict(base=a,candidate=b,cohort=cohort,metric=field,seed42=ds[0],seed43=ds[1],
                                   seed44=ds[2],mean=mean,lower=mean-half,upper=mean+half))
    write(R/'results/paired_deltas.csv',paired)

if __name__=='__main__':
    dino,hybrid=shape_trace()
    compare()
    print(f'DINO encoder {dino:,}, CNN hybrid {hybrid:,}. Shape checks and compatible inference complete.')
