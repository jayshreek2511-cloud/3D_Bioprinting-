"""Freeze per-image uncertainty measures for real images and simulator counterparts."""
from collections import defaultdict
import csv
import json
import numpy as np
from signals import R, js, kl, reference_scores

CLASSES=('good','under','over')
VIEWS=('brightness_low','brightness_high','contrast_low','contrast_high','noise')

def table(path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def write(path, records):
    with path.open('w',newline='',encoding='utf-8') as f:
        stream=csv.DictWriter(f,fieldnames=list(records[0]))
        stream.writeheader()
        stream.writerows(records)

def main():
    fit=table(R/'manifests/feature_fit.csv')
    real=table(R/'manifests/real.csv')
    sim=json.loads((R/'manifests/simulation.json').read_text())
    reps,pv=reference_scores(np.array([CLASSES.index(r['label']) for r in fit]))
    count=len(real)
    single_pv=pv.mean(0)
    real_disagree=kl(pv,single_pv).mean(0)
    records=[]
    interventions=[]
    for model,row in reps.items():
        p=row['p']
        views=row['real_views']
        sim_members={r['image_id']:j for j,r in enumerate(sim,count)}
        groups=defaultdict(dict)
        for r in sim:
            groups[r['geometry_id']][r['appearance_id']]=sim_members[r['image_id']]
        assert all(set(g)=={'base','held_palette','zoom'} for g in groups.values())
        sim_labels={j:sim[j-count] for j in range(count,count+len(sim))}
        stability={}
        for g in groups.values():
            b=g['base']
            pair=[g[v] for v in ('held_palette','zoom')]
            stability[b]=float(js(p[b],p[pair]).mean())
            for j in pair:
                m=sim_labels[j]
                interventions.append(dict(model=model,domain='simulation',image_id=sim_labels[b]['image_id'],
                    intervention=m['appearance_id'],bake=m['bake_id'],trajectory=m['trajectory'],pattern=m['pattern'],
                    baseline_wrong=int(CLASSES[p[b].argmax()]!=m['nominal_class']),
                    transformed_wrong=int(CLASSES[p[j].argmax()]!=m['nominal_class']),
                    flip=int(p[b].argmax()!=p[j].argmax()),js=float(js(p[b],p[j])),
                    confidence_delta=float(p[j].max()-p[b].max()),
                    disagreement_delta=float(row['scores']['ensemble_disagreement'][j]-row['scores']['ensemble_disagreement'][b])))
        real_js=js(views[0],views[1:]).mean(0)
        for i,item in enumerate(real):
            for j,v in enumerate(VIEWS,1):
                interventions.append(dict(model=model,domain='real',image_id=item['image_id'],intervention=v,
                    bake='',trajectory='',pattern=item['pattern'],baseline_wrong=int(CLASSES[p[i].argmax()]!=item['extrusion_class']),
                    transformed_wrong=int(CLASSES[views[j,i].argmax()]!=item['extrusion_class']),
                    flip=int(p[i].argmax()!=views[j,i].argmax()),js=float(js(p[i],views[j,i])),
                    confidence_delta=float(views[j,i].max()-p[i].max()),
                    disagreement_delta=float(real_disagree[j,i]-real_disagree[0,i])))
        for i,item in enumerate(real+sim):
            is_real=i<count
            label=item['extrusion_class'] if is_real else item['nominal_class']
            predicted=CLASSES[p[i].argmax()]
            records.append(dict(model=model,image_id=item['image_id'],domain='real' if is_real else 'simulation',
              partition=item['partition'] if is_real else item['appearance_id'],pattern=item['pattern'],
              label=label,predicted=predicted,error=int(label!=predicted),
              **{f'p_{c}':float(v) for c,v in zip(CLASSES,p[i])},
              **{k:float(v[i]) for k,v in row['scores'].items() if k!='synthetic_test_confidence'},
              stability=float(real_js[i]) if is_real else stability.get(i,'')))
    write(R/'results/per_image_scores.csv',records)
    write(R/'results/intervention_pairs.csv',interventions)
    print('Scored',len(records),'image-model rows and',len(interventions),'matched interventions')

if __name__=='__main__':
    main()
