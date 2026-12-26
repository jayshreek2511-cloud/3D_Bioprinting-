from common import *
import statistics,platform,sys,shutil,subprocess
import torch,torchvision,scipy,sklearn,matplotlib,PIL
def load(p):return json.loads((R/p).read_text(encoding='utf-8'))
def pct(x):return f'{100*float(x):.3f}'
def tablemd(headers,rs):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rs])
def summary(folder,groups):
    rs=rows(R/f'{folder}/seed_summary.csv')
    return tablemd(['Method','Group','Mean F1 %','Seed SD (pp)','Seed F1 %'],[(r['method']+(' '+r['grid'] if r['grid']!='0' else ''),r['group'],pct(r['mean_macro_f1']),pct(r['sample_sd']),r['seed_scores'] and ' / '.join(pct(x.split(':')[1]) for x in r['seed_scores'].split('|'))) for r in rs if r['split']=='evaluation' and r['group'] in groups])
def grouped(path,conditions,keys):
    rs=[r for r in load(path) if all(r.get(k)==v for k,v in conditions.items())]
    out=[]
    for key in sorted({tuple(r[k] for k in keys) for r in rs}):
        a=sorted([r for r in rs if tuple(r[k] for k in keys)==key],key=lambda r:r['seed'])
        v=[r['macro_f1'] for r in a]
        out.append([*key,pct(statistics.mean(v)),pct(statistics.stdev(v)),' / '.join(map(pct,v))])
    return tablemd([*keys,'Mean F1 %','Seed SD (pp)','Seed F1 %'],out)
fusion=summary('limitation1',['all','line','infill'])
domain=summary('limitation2',['all','real_line','real_infill'])
blocks=grouped('limitation1/swin_block_results.json',{'split':'evaluation','group':'all'},['pretrained'])
weights=grouped('limitation2/weight_ablation.json',{'split':'evaluation','group':'all'},['weight'])
def write(p,s): (R/p).write_text(s.strip()+'\n',encoding='utf-8')
write('limitation1/LIMITATION1_FINDINGS.md',f"""
# CNN–Transformer feature fusion
Status — COMPLETED for new feature-mixing experiments; PARTIALLY COMPLETED for historical replication. No Phase 13 hybrid source or trained checkpoint was found in the inspected workspace. Its original implementation could not be validated or reproduced.

The new models use frozen ImageNet MobileNetV3-Large features (960 × 7 × 7). The 4 × 4 arm uses adaptive pooling. Static mixing and attention share the same projection, normalization, feed-forward structure and spatial grid. The static mixer uses learned token mixing. See scripts/models.py for exact operations. The separate pretrained Swin-block trial projects CNN features to 96 channels and uses the first two Swin blocks. Loading the original weights does not establish feature compatibility.

```mermaid
flowchart LR
 A[224 × 224 image] --> B[Frozen MobileNetV3 features]
 B --> C[Adaptive pooling 4 × 4 or 7 × 7]
 C --> D[Projection and spatial tokens]
 D --> E[Static mixing or attention]
 E --> F[Pooling and quality classifier]
```

Three seeds, 151–153, 100 AdamW updates, batch 32, learning rate 0.001. Training uses the same 2,000 balanced real images and identical per-seed sampled indices. Evaluation uses 2,000 real development images. Scores below are mean and sample SD across training seeds, not independent test datasets.

{fusion}

## Pretrained versus random Swin blocks
{blocks}

## Trainable backbone ablation
A smaller, separate 500/120 train/development protocol used 50 updates, batch 16. See backbone_ablation.csv for per-seed metrics and latency. Frozen features performed better in all three seeds; this short-budget comparison cannot establish the eventual performance of fine-tuning.

## Reference and efficiency
The historical frozen Swin, MobileNet and ResNet development F1 values were 98.952%, 98.700% and 97.650%, respectively, under a different full-data, 7,512-update protocol. These are contextual references only. A matched-budget MobileNet standalone classifier was trained on frozen features; see mobile_standalone.csv and mobile_standalone.json. Matched-budget Swin retraining was NOT EXECUTED. architecture_latency.csv contains batch-one synchronized GPU timings for the backbone plus randomly initialized heads, 20 warmups and 100 repetitions. They measure architecture cost, not the trained frozen Swin reference.

The best mean overall new head was attention at 4 × 4. Finer 7 × 7 attention did not improve mean F1. Attention at 4 × 4 exceeded static mixing in mean overall and infill F1, but the small seed count, fixed short budget and related images limit inference. These experiments do not establish superiority over standalone Swin-Tiny or MobileNetV3.
""")
write('limitation2/LIMITATION2_FINDINGS.md',f"""
# Synthetic-to-real adaptation
Status — COMPLETED for fixed-budget mixed, DANN and auxiliary controls and the prespecified domain-weight sensitivity sweep.

A frozen MobileNetV3-Large global feature vector feeds a shared classifier and domain head. DANN reverses the domain gradient into the shared representation. The auxiliary control trains the domain head without reversing the feature gradient. Real = 0, synthetic = 1; class order is good, under, over. Domain heads in ordinary supervised arms are untrained and their accuracy is omitted.

Real-full uses 2,000 real images. Real-fixed uses a common 1,000-real subset. Mixed, DANN and auxiliary use that same subset plus 1,000 synthetic images. All use 100 updates of 32 samples, with mixed batches containing 16 real and 16 synthetic. Thus fixed total dataset size and fixed real pool answer different questions; real exposure differs from real-fixed. The domain-control arms share batch draws within each seed. Validation and real development are separate. Synthetic development has 600 images held out from new head fitting, drawn from the historical training pool.

{domain}

All-group rows above refer to real evaluation. Full synthetic line/infill, per-class recall, precision, confusion matrices and trained domain accuracy are in results.json and results.csv; seed_summary.csv includes synthetic groups. Domain accuracy is a diagnostic, not evidence of invariance.

## Domain-weight sensitivity
{weights}

The table shows additional fixed weights 0.01 and 1.0. The primary 0.1 arm is in the main table. All weights are reported; no official-test selection was performed. Validation metrics are in the underlying JSON. Fixed weights were evaluated on development as a sensitivity analysis, so these results should not be treated as confirmatory selection.

DANN did not improve real-image generalization over ordinary mixing or real-only training under this protocol. Mixed training also reduced real infill F1. Possible explanations include negative transfer, reduced real exposure, class-conditional shift, and frozen feature limitations. Domain accuracy alone cannot establish removal of superficial cues. A separate group-held-out study is needed.
""")
write('limitation3/LIMITATION3_FINDINGS.md',"""
# Uncertainty and selective prediction
Status — COMPLETED for saved-logit evaluation on real development and archived synthetic simulation. No Swin retraining or official-test threshold fitting was performed.

The Phase 10 frozen seed-51 logits were aligned by image ID with the 600-image calibration and 2,000-image real development manifests. Calibration was randomly split into 300 temperature-fit and 300 threshold/conformal-fit images (seed 1501). The archived synthetic simulation is a separate 321-image population. It is not pooled with real evaluation.

Temperature 1.248144 was fitted by minimizing NLL. Positive uniform temperature preserves the argmax. On real development, ECE (10 equal-width bins) changed from 0.6846% to 0.4725%, NLL from 0.038376 to 0.036667 and Brier from 0.017751 to 0.017659. Accuracy remained 98.950% and macro F1 98.952%. The paired image bootstrap 95% interval for scaled minus raw NLL was [-0.005140, 0.001034]; independent-image resampling may underestimate uncertainty for related images.

At the calibration 80% confidence target, real development coverage was 79.30%, with 2 incorrect accepted images out of 1,586 (selective risk 0.1261%). Marginal conformal coverage was 89.9% and 95.6% at nominal 90% and 95%. Class-conditional coverage was 90.45% and 96.2%. See selective.csv, class_policy.csv, conformal.csv and error_detection.csv for subgroup results and policy diagnostics.

Synthetic simulation showed substantially worse calibration: raw ECE 30.3945%, scaled 26.7499%, and NLL 1.23713 to 1.07272. Marginal conformal coverage fell to 13.396% and 26.790%; class-conditional coverage was 2.49% and 27.10%. These are separate distribution-shift results. See simulation/ for all thresholds, curves and subgroup tables.

Thresholds for confidence, entropy and margin were fitted only on calibration. Higher confidence is eligible for automated classification in this offline simulation; other cases are referred. Error-detection metrics and accepted F1 are reported in the CSV files. Marginal split-conformal guarantees require exchangeability of calibration and future examples; class-conditional coverage additionally requires exchangeability within each class. Arbitrary distribution shift violates those assumptions. No physical, manufacturing, clinical or closed-loop safety is established.
""")
write('PHASE15_PROGRESS.md',"""
# Execution log
- Audit completed. Phase 1–12 and 14 artifacts inspected; no Phase 13 hybrid source or checkpoint located. The original hybrid remains unverified.
- Frozen Swin checkpoint SHA-256 verified against the expected record. Historical official-test result was already examined in earlier phases; no new official-test model selection was performed.
- Balanced partitions and byte, decoded-image and identity checks completed. Existing perceptual records and new dHash proximity checks were reviewed. Run-level identifiers were unavailable.
- Feature extraction completed. New fusion, Swin-block, backbone, domain-control and domain-weight experiments ran with seeds 151–153. Runtime and per-step logs are stored alongside the results.
- Frozen-logit calibration, selective classification and conformal evaluation completed for real development and archived synthetic simulation separately.
- An initial partition audit was corrected before the final feature extraction. No original research files were changed.
- The historical Phase 13 hybrid and matched-budget standalone retraining remain unexecuted. No positive result was required for completion.
- No GitHub push was performed.
""")
