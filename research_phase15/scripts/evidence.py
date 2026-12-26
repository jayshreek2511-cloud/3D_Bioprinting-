from common import *
from collections import defaultdict
from statistics import mean,stdev
import json
# Export long-form confusion counts and seed-paired descriptive contrasts.
allrows=[]
for folder,files in [('limitation1',['results.json','swin_block_results.json','mobile_standalone.json']),('limitation2',['results.json','weight_ablation.json'])]:
    for file in files:
        data=json.loads((R/folder/file).read_text(encoding='utf-8'))
        flat=[]
        for r in data:
            if 'confusion' not in r:continue
            key={k:r.get(k,'') for k in ['seed','method','grid','pretrained','weight','split','group']}
            for i,true in enumerate(LABELS):
                for j,pred in enumerate(LABELS):
                    flat.append(dict(**key,true_label=true,predicted_label=pred,count=r['confusion'][i][j]))
        table(R/folder/(file.replace('.json','_confusion.csv')),flat)
contrasts=[]
for folder,pairs in [('limitation1',[(('attention','4'),('static','4')),(('attention','7'),('static','7')),(('attention','7'),('attention','4')),(('static','7'),('static','4'))]),('limitation2',[(('dann','0'),('mixed','0')),(('mixed','0'),('real_full','0')),(('mixed','0'),('real_fixed','0')),(('auxiliary','0'),('dann','0'))])]:
    data=rows(R/folder/'results.csv')
    groups=['all','line','infill'] if folder=='limitation1' else ['all','real_line','real_infill']
    for a,b in pairs:
        for group in groups:
            vals=[]
            for seed in ['151','152','153']:
                def get(k):
                    return float(next(r['macro_f1'] for r in data if (r['method'],r['grid'])==k and r['seed']==seed and r['group']==group and r['split']=='evaluation'))
                vals.append(100*(get(a)-get(b)))
            contrasts.append(dict(folder=folder,contrast=' '.join(a)+' minus '+' '.join(b),group=group,seed151_pp=vals[0],seed152_pp=vals[1],seed153_pp=vals[2],mean_pp=mean(vals),sample_sd_pp=stdev(vals),minimum_pp=min(vals),maximum_pp=max(vals)))
table(R/'paired_seed_contrasts.csv',contrasts)
# Frozen logit audit: IDs, ordering, file checksums, dimensions.
audit={}
for split in ['calibration','evaluation']:
    m=W/f'research_phase10/manifests/{split}.csv';p=W/f'research_phase10/results/Swin_full_51_s7512_{split}.csv'
    a=rows(m);b=rows(p)
    assert [x['image_id'] for x in a]==[x['image_id'] for x in b]
    assert [x['extrusion_class'] for x in a]==[x['label'] for x in b]
    z=np.array([[float(r[k]) for k in LABELS] for r in b]);assert np.isfinite(z).all()
    audit[split]=dict(n=len(a),ids_match=True,labels_match=True,logit_shape=list(z.shape),logit_sha256=sha(p),manifest_sha256=sha(m))
dump(R/'limitation3/frozen_logit_audit.json',audit)
