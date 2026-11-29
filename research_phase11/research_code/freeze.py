from common import *
import numpy as np
import torch,torchvision
from datetime import datetime,timezone
p=R/'FINAL_TEST_LOCK.json'
assert not p.exists()
old=load(P/'configs/lock.json')
assert old['primary_comparator']=='Swin' and old['official_test_used']==False
phase9=W/'research_phase9/manifests/full_eligible.csv.gz'
assert sha(phase9)==load(P/'configs/phase9_inputs.json')['catalogue']
docs=['FINAL_METHODOLOGY_DECISION.md','RESERVED_TEST_EVALUATION_PROTOCOL.md','FROZEN_PROTOCOL.md','NONINFERIORITY_ANALYSIS.md','configs/lock.json']
cal=load(P/'results/policies.json')
models={}
for seed in (51,52):
    for a in MODELS:
        tag=old['selected']['full'][f'{a}_{seed}']; record=old['trainings'][f'{a}_full_{seed}']
        best=max(record['history'],key=lambda r:(r['validation']['all']['f1'],r['validation']['infill']['f1'],-r['step']))
        assert best['step']==record['selection'] and tag.endswith(f"_s{best['step']}")
        entry=old['entries'][tag]
        assert sha(W/entry['source'])==entry['sha256']
        calpath=P/'results'/f'{tag}_calibration.csv'
        rows=list(read(calpath))
        assert len(rows)==600 and [x['image_id'] for x in rows]==[x['image_id'] for x in read(P/'manifests/calibration.csv')]
        from scipy.special import softmax
        temperature=cal[f'full/{seed}']['temperature'][a]
        confidence=softmax(np.array([[float(x[i]) for i in LABELS] for x in rows])/temperature,axis=1).max(1)
        cuts={str(q):float(np.sort(confidence)[-int(np.ceil(q*len(rows)))]) for q in (.5,.7,.8,.9,.95)}
        for q,value in cuts.items():
            assert np.isfinite(value)
        models[f'{a}_{seed}']=dict(entry,checkpoint=tag,validation=best['validation'],composition=record['composition'],
            order_hash=record['order_hash'],temperature=temperature,calibration_logits_sha256=sha(calpath),referral_cutoffs=cuts)
files=['research_phase8c/scripts/architectures.py','research_phase8b/scripts/models.py','research_phase8b/scripts/train.py',
       'research_phase8c/configs/recipes.json','research_phase8c/configs/protocol.json',
       'research_phase9/scripts/train9.py','research_phase9/configs/protocol.json']
files.extend(str(x.relative_to(W)).replace('\\','/') for x in sorted((R/'research_code').glob('*.py')))
out=dict(protocol_version='11.1',frozen_utc=datetime.now(timezone.utc).isoformat(),
         primary='Swin_51',comparators=['R18_51','Mobile_51'],seed_replications=['Swin_52','R18_52','Mobile_52'],
         seed_rule='Preserve Phase 10 prespecified seed 51 and validation-selected checkpoint of each backbone. Evaluate seed 52 descriptively. Rank horizons by validation overall macro F1, infill macro F1, then earliest update. Never rank seeds by exposed evaluation.',
         models=models,training=dict(manifest=phase9.relative_to(W).as_posix(),sha256=sha(phase9),n=480725),
         baseline_development=dict(Swin_seed51_macro_f1=cal['full/51']['policies']['Swin']['metrics']['all']['f1'],
             Swin_two_seed_endpoint_mean=load(P/'results/study.json')['exposure']['Swin']['7512']['all']),
         architecture={'Swin':'torchvision swin_t with three-class linear head','Mobile':'torchvision mobilenet_v3_large with three-class terminal linear head','R18':'Phase 8B trained torchvision ResNet18 wrapper with 512-to-3 head'},
         torch=torch.__version__,torchvision=torchvision.__version__,class_index=LABELS,
         preprocessing=dict(shape=[224,224,3],color='Pillow RGB at native resolution; no resize',scale='divide by 255',mean=[.485,.456,.406],std=[.229,.224,.225],precision='BF16 autocast, float32 logits; CUDA',batch=64),
         evaluation=dict(primary_metric='three-class macro F1 on all decodable released official-test images',co_report='accuracy',
             secondary_metrics=['macro precision','macro recall','weighted F1','balanced accuracy','per-class precision/recall/F1','confusion and directional errors','NLL','Brier','ECE','AUROC','AP','risk–coverage','referral workload','confidence >= 0.9 error counts'],
             duplicate_rule='Remove every test member of a repeated byte SHA or repeated decoded-pixel SHA group within official release across train/test. Exact comparisons use union of archived and current test identities. Raw retains readable official images.',
             perceptual_rule='Common exact-filtered test subsets with nearest 64-bit grayscale dHash distance from eligible fit >3, >4 and >6. Use audited hashes. No provenance claims.',
             bootstrap='2000 paired stratified image bootstrap replicates via multinomial resampling of joint truth/prediction cells, stratified by domain, pattern and truth. Two-sided 95% percentile intervals for point precision; Bonferroni 97.5% paired two-sided intervals for two confirmatory macro F1 contrasts on raw official benchmark. Positive lower bound required for superiority claim. Exact/perceptual and subgroup inference descriptive.',
             seed=11051,calibration='Phase 10 temperatures and thresholds computed only on fixed 600-image calibration. Higher confidence scores automatically classified. No ensemble.',
             balanced_summary='Equal weight to the 12 domain × pattern × true-class strata using row-normalized stratum confusion counts. Omit if any stratum empty.',
             timing='Reuse Phase 10 full standalone native JPEG batch-1 panels, hardware and 3-repeat measured trials. Supplement with CUDA allocated per-model peak and workload MAC convention on pre-test inputs.'),
         phase10={k:sha(P/k) for k in docs},source_sha256={k:sha(W/k) for k in files})
save(p,out)
(R/'FINAL_TEST_LOCK.sha256').write_text(sha(p)+'  FINAL_TEST_LOCK.json\n')
print('Frozen',sha(p),[(k,x['checkpoint']) for k,x in models.items()])
