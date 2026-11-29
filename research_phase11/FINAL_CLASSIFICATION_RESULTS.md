# Final classification results

The primary endpoint is three-class macro F1 on all 122,380 readable released test images. Accuracy counts correct classifications over all images in each row. Macro precision, recall and F1 give each class equal weight. Balanced accuracy equals macro recall. Weighted F1 weights by true class counts. Precision denominators are predicted counts. Recall denominators are true counts. Each class F1 uses twice its true positives divided by true plus predicted class counts. Every aggregate uses all images in the indicated benchmark.

| Model | Benchmark | N | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swin-Tiny (51) | released | 122,380 | 95.375% | 95.006% | 95.512% | 95.240% | 95.375% | 95.512% |
| Swin-Tiny (51) | exact_filtered | 122,290 | 95.372% | 95.001% | 95.507% | 95.235% | 95.372% | 95.507% |
| ResNet18 (51) | released | 122,380 | 94.605% | 94.110% | 94.871% | 94.463% | 94.608% | 94.871% |
| ResNet18 (51) | exact_filtered | 122,290 | 94.601% | 94.104% | 94.866% | 94.457% | 94.604% | 94.866% |
| MobileNetV3-Large (51) | released | 122,380 | 95.049% | 94.680% | 95.251% | 94.932% | 95.047% | 95.251% |
| MobileNetV3-Large (51) | exact_filtered | 122,290 | 95.045% | 94.675% | 95.247% | 94.927% | 95.043% | 95.247% |

## Class metrics

| Model | Benchmark | Label | True N | Predicted N | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Swin-Tiny (51) | released | good | 55,686 | 53,913 | 97.058% | 93.968% | 95.488% |
| Swin-Tiny (51) | released | under | 24,700 | 25,105 | 93.718% | 95.255% | 94.480% |
| Swin-Tiny (51) | released | over | 41,994 | 43,362 | 94.242% | 97.312% | 95.752% |
| Swin-Tiny (51) | exact_filtered | good | 55,664 | 53,891 | 97.057% | 93.966% | 95.486% |
| Swin-Tiny (51) | exact_filtered | under | 24,650 | 25,055 | 93.706% | 95.245% | 94.469% |
| Swin-Tiny (51) | exact_filtered | over | 41,976 | 43,344 | 94.239% | 97.310% | 95.750% |
| ResNet18 (51) | released | good | 55,686 | 53,568 | 96.638% | 92.962% | 94.764% |
| ResNet18 (51) | released | under | 24,700 | 25,525 | 92.161% | 95.239% | 93.674% |
| ResNet18 (51) | released | over | 41,994 | 43,287 | 93.532% | 96.411% | 94.950% |
| ResNet18 (51) | exact_filtered | good | 55,664 | 53,546 | 96.637% | 92.960% | 94.762% |
| ResNet18 (51) | exact_filtered | under | 24,650 | 25,475 | 92.145% | 95.229% | 93.662% |
| ResNet18 (51) | exact_filtered | over | 41,976 | 43,269 | 93.529% | 96.410% | 94.948% |
| MobileNetV3-Large (51) | released | good | 55,686 | 53,332 | 97.163% | 93.056% | 95.065% |
| MobileNetV3-Large (51) | released | under | 24,700 | 25,075 | 93.523% | 94.943% | 94.228% |
| MobileNetV3-Large (51) | released | over | 41,994 | 43,973 | 93.355% | 97.754% | 95.504% |
| MobileNetV3-Large (51) | exact_filtered | good | 55,664 | 53,310 | 97.162% | 93.053% | 95.063% |
| MobileNetV3-Large (51) | exact_filtered | under | 24,650 | 25,025 | 93.510% | 94.933% | 94.216% |
| MobileNetV3-Large (51) | exact_filtered | over | 41,976 | 43,955 | 93.352% | 97.753% | 95.502% |

## Directional errors

| Model | Benchmark | Defective → Good | Good → defective | Under → Over | Over → Under |
| --- | --- | --- | --- | --- | --- |
| Swin-Tiny (51) | released | 1,586 / 66,694 (2.378%) | 3,359 / 55,686 (6.032%) | 276 / 24,700 (1.117%) | 439 / 41,994 (1.045%) |
| Swin-Tiny (51) | exact_filtered | 1,586 / 66,626 (2.380%) | 3,359 / 55,664 (6.034%) | 276 / 24,650 (1.120%) | 439 / 41,976 (1.046%) |
| ResNet18 (51) | released | 1,801 / 66,694 (2.700%) | 3,919 / 55,686 (7.038%) | 297 / 24,700 (1.202%) | 585 / 41,994 (1.393%) |
| ResNet18 (51) | exact_filtered | 1,801 / 66,626 (2.703%) | 3,919 / 55,664 (7.040%) | 297 / 24,650 (1.205%) | 585 / 41,976 (1.394%) |
| MobileNetV3-Large (51) | released | 1,513 / 66,694 (2.269%) | 3,867 / 55,686 (6.944%) | 239 / 24,700 (0.968%) | 440 / 41,994 (1.048%) |
| MobileNetV3-Large (51) | exact_filtered | 1,513 / 66,626 (2.271%) | 3,867 / 55,664 (6.947%) | 239 / 24,650 (0.970%) | 440 / 41,976 (1.048%) |

## Count confusion matrices

| Model | Benchmark | True class | Predicted Good | Predicted Under | Predicted Over |
| --- | --- | --- | --- | --- | --- |
| Swin-Tiny (51) | released | good | 52,327 | 1,138 | 2,221 |
| Swin-Tiny (51) | released | under | 896 | 23,528 | 276 |
| Swin-Tiny (51) | released | over | 690 | 439 | 40,865 |
| Swin-Tiny (51) | exact_filtered | good | 52,305 | 1,138 | 2,221 |
| Swin-Tiny (51) | exact_filtered | under | 896 | 23,478 | 276 |
| Swin-Tiny (51) | exact_filtered | over | 690 | 439 | 40,847 |
| ResNet18 (51) | released | good | 51,767 | 1,416 | 2,503 |
| ResNet18 (51) | released | under | 879 | 23,524 | 297 |
| ResNet18 (51) | released | over | 922 | 585 | 40,487 |
| ResNet18 (51) | exact_filtered | good | 51,745 | 1,416 | 2,503 |
| ResNet18 (51) | exact_filtered | under | 879 | 23,474 | 297 |
| ResNet18 (51) | exact_filtered | over | 922 | 585 | 40,469 |
| MobileNetV3-Large (51) | released | good | 51,819 | 1,184 | 2,683 |
| MobileNetV3-Large (51) | released | under | 1,010 | 23,451 | 239 |
| MobileNetV3-Large (51) | released | over | 503 | 440 | 41,051 |
| MobileNetV3-Large (51) | exact_filtered | good | 51,797 | 1,184 | 2,683 |
| MobileNetV3-Large (51) | exact_filtered | under | 1,010 | 23,401 | 239 |
| MobileNetV3-Large (51) | exact_filtered | over | 503 | 440 | 41,033 |

[Full machine-readable benchmark and subgroup records](results/classification.json)
