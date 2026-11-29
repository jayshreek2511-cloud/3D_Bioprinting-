"""Compare archived predictions only within identical ID, label and pattern cohorts."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import random
import re
import numpy as np
from scipy.special import softmax
from PIL import Image, ImageDraw
from infer import R, P5, CLASSES, table, write
from reliability import read_logits

P3=R.parent/'research_trials'
P4=R.parent/'research_phase4'
A=R.parent/'research_audit'
REAL=table(P5/'manifests/frozen_real_risk.csv')
OLD=table(P3/'manifests/official_development.csv')
META={r['image_id']:r for r in OLD+REAL}

def archive():
    groups=defaultdict(list)
    inventory=[]
    for phase in (P3,P4,P5):
        for path in sorted((phase/'results').glob('*pred*.csv')):
            by_cohort=defaultdict(dict)
            for row in table(path):
                image_id=row['image_id']
                meta=META.get(image_id,{})
                label=row.get('actual',row.get('label'))
                pattern=row.get('pattern',meta.get('pattern','unknown'))
                assert (not meta or (label==meta['extrusion_class'] and pattern==meta['pattern']))
                if 'predicted' in row:
                    pred, confidence=row['predicted'],None
                else:
                    p=softmax([float(row[k]) for k in CLASSES])
                    pred, confidence=CLASSES[p.argmax()],float(p.max())
                cohort=row.get('cohort',meta.get('domain','unclassified'))
                assert image_id not in by_cohort[cohort]
                by_cohort[cohort][image_id]=(label,pattern,pred,confidence)
            for cohort,rows in by_cohort.items():
                identity=sorted((i,*v[:2]) for i,v in rows.items())
                digest=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                name=f'{phase.name}/{path.name}'
                groups[digest].append((name,cohort,rows))
                inventory.append(dict(file=name,cohort=cohort,identity_sha256=digest,n=len(rows),
                                      has_logits=int(next(iter(rows.values()))[3] is not None),
                                      confirmatory_eligible=int('smoke' not in name and '_97_' not in name)))
    write(R/'manifests/archive_prediction_inventory.csv',inventory)
    summaries=[]
    for group,members in groups.items():
        selected=[m for m in members if 'smoke' not in m[0] and '_97_' not in m[0]]
        if not selected: continue
        ids=sorted(selected[0][2])
        labels=np.array([selected[0][2][i][0] for i in ids])
        preds=np.array([[rs[i][2] for i in ids] for _,_,rs in selected])
        errors=preds!=labels
        counts={f'{a}_to_{b}':int(((labels==a) & (preds==b)).sum())
                for a,b in [('good','over'),('over','good'),('under','good')]}
        family=defaultdict(list)
        for j,(name,_,_) in enumerate(selected):
            arm=re.sub(r'_\d+_(?:predictions|pred)\.csv$','',name)
            family[arm].append(j)
        pair_rates=lambda pair:float((preds[pair[0]]!=preds[pair[1]]).mean())
        within={k:np.mean([pair_rates(pair) for pair in itertools.combinations(v,2)])
                for k,v in family.items() if len(v)>1}
        seed_pairs=[pair for v in family.values() for pair in itertools.combinations(v,2)]
        summaries.append(dict(group=group,n=len(ids),runs=len(preds),cohorts=sorted({c for _,c,_ in selected}),
                              always_correct=int((errors.sum(0)==0).sum()),
                              always_incorrect=int(errors.all(0).sum()),directed_counts=counts,seed_disagreement=within))
        records=[]
        for idx,i in enumerate(ids):
            p=preds[:,idx]
            normalized=Counter(p)
            confidence=[rs[i][3] for _,_,rs in selected if rs[i][3] is not None and rs[i][2]!=labels[idx]]
            records.append(dict(image_id=i,label=labels[idx],pattern=selected[0][2][i][1],runs=len(preds),
                           error_frequency=errors[:,idx].mean(),vote_disagreement=1-max(normalized.values())/len(p),
                           seed_pair_disagreement=(float(np.mean([p[a]!=p[b] for a,b in seed_pairs]))
                                                   if seed_pairs else ''),
                           high_confidence_errors=sum(q>=.9 for q in confidence),
                           good_to_over=int(((labels[idx]=='good') & (p=='over')).sum()),
                           over_to_good=int(((labels[idx]=='over') & (p=='good')).sum()),
                           under_to_good=int(((labels[idx]=='under') & (p=='good')).sum())))
        write(R/'results'/f'archive_{group[:12]}.csv',records)
    architectures={}
    for code in ('B01','B02','B03','B04'):
        sets=[{r['image_id']:r['predicted'] for r in table(P3/'results'/f'{code}_{s}_predictions.csv')}
               for s in (42,43,44)]
        assert all(z.keys()==sets[0].keys() for z in sets)
        architectures[code]=sets
    arch=[]
    for a,b in itertools.combinations(architectures,2):
        for domain in ('real','synthetic'):
            rates=[]
            for p,q in zip(architectures[a],architectures[b]):
                assert p.keys()==q.keys()
                ids=[i for i in p if META[i]['domain']==domain]
                rates.append(float(np.mean([p[i]!=q[i] for i in ids])))
            arch.append(dict(arm_a=a,arm_b=b,domain=domain,disagreement=float(np.mean(rates))))
    write(R/'results/architecture_disagreement.csv',arch)
    compatible=sorted(architectures['B01'][0])
    write(R/'results/architecture_per_image.csv',[
        dict(image_id=image_id,domain=META[image_id]['domain'],pattern=META[image_id]['pattern'],
             architecture_pair_disagreement=float(np.mean([
                 p[image_id]!=q[image_id] for a,b in itertools.combinations(architectures,2)
                 for p,q in zip(architectures[a],architectures[b])])))
        for image_id in compatible])
    return summaries

def packet():
    rows=[r for r in REAL if r['partition']=='evaluation']
    ids=[r['image_id'] for r in rows]
    y=np.array([CLASSES.index(r['extrusion_class']) for r in rows])
    stack=np.stack([softmax(read_logits(R/'results'/f'B06_{s}_logits.csv',ids),axis=1) for s in (42,43,44)])
    pred=stack.argmax(2)
    wrong=pred!=y
    avg=stack.mean(0)
    rng=random.Random(61139)
    records=[dict(image_id=r['image_id'],label=r['extrusion_class'],pattern=r['pattern'],
                  errors=int(wrong[:,i].sum()),disagreement=int(len(set(pred[:,i]))),
                  max_member_wrong_confidence=float(np.where(wrong[:,i],stack[:,i,:].max(1),0).max()),
                  ensemble_pred=CLASSES[avg[i].argmax()],ensemble_confidence=float(avg[i].max()))
             for i,r in enumerate(rows)]
    write(R/'results/reference_per_image.csv',records)
    strata=['consistent_incorrect','high_confidence_incorrect','high_disagreement','consistent_correct','random_control']
    picked=[]
    for pattern in ('line','infill'):
        pool=[r for r in records if r['pattern']==pattern]
        rng.shuffle(pool)
        for label in strata:
            if label=='consistent_incorrect': eligible=sorted((r for r in pool if r['errors']==3),
                                                                 key=lambda r:r['max_member_wrong_confidence'])
            elif label=='high_confidence_incorrect': eligible=sorted(
                (r for r in pool if r['max_member_wrong_confidence']>=.9),key=lambda r:-r['max_member_wrong_confidence'])
            elif label=='high_disagreement': eligible=sorted((r for r in pool if r['disagreement']>=2),
                                                              key=lambda r:-r['disagreement'])
            elif label=='consistent_correct': eligible=[r for r in pool if r['errors']==0]
            else: eligible=pool[:]
            count=60-sum(r['pattern']==pattern for r in picked) if label=='random_control' else 12
            for r in eligible[:count]:
                picked.append(dict(**r,stratum=label))
                pool.remove(r)
    rng.shuffle(picked)
    assert len({r['image_id'] for r in picked})==120
    images=R/'annotations/images'
    images.mkdir(exist_ok=True)
    blur=[]
    for i,row in enumerate(picked,1):
        blind=f'R{i:03}'
        row['blind_id']=blind
        source=META[row['image_id']]['relative_path']
        assert '/train/' in source
        with Image.open(A/'raw_data/extracted'/source) as im:
            im.convert('RGB').save(images/f'{blind}.png')
        blur.append(dict(blind_id=blind,observed_category='',visual_ambiguity='',nozzle_visibility='',
                    material_boundary_visibility='',overlapping_deposition='',possible_transition='',
                    reviewer_confidence='',unable_to_determine='',notes=''))
    key=R/'manifests/analyst_only_review_key.csv'
    write(key,picked)
    for reviewer in ('A','B'):
        write(R/'annotations'/f'reviewer_{reviewer}.csv',blur)
    canvas=Image.new('RGB',(980,720),'white')
    draw=ImageDraw.Draw(canvas)
    for row,label in enumerate(strata):
        draw.text((8,140*row+12),label.replace('_',' '),fill='black')
        for col,item in enumerate([x for x in picked if x['stratum']==label][:7]):
            with Image.open(images/f"{item['blind_id']}.png") as im:
                thumb=im.resize((110,110))
                canvas.paste(thumb,(col*138+8,140*row+29))
    canvas.save(R/'figures/analyst_error_contact_sheet.jpg',quality=88)
    out={}
    for k in ('line','infill'):
        rr=[row for row in records if row['pattern']==k]
        out[k]=dict(n=len(rr),always_correct=sum(r['errors']==0 for r in rr),
                    always_incorrect=sum(r['errors']==3 for r in rr),high_confidence_incorrect=sum(r['max_member_wrong_confidence']>=.9 for r in rr),
                    disagreement=sum(r['disagreement']>=2 for r in rr),
                    **{f'{a}_to_{b}':sum(r['label']==a and r['ensemble_pred']==b for r in rr)
                    for a,b in [('good','over'),('over','good'),('under','good')]})
        out[k]['packet_strata']=dict(Counter(r['stratum'] for r in picked if r['pattern']==k))
    return out

if __name__=='__main__':
    clusters=archive()
    summary=packet()
    (R/'results/audit.json').write_text(json.dumps(dict(clusters=clusters,reference=summary),indent=2))
    print('Audited',len(clusters),'compatible cohorts and selected 120 blinded images')
