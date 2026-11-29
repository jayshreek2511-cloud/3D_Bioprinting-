# Results tables

Use released test as the prespecified primary denominator. Exact-filtered results follow the prior full-group exclusion policy. Seed 51 is primary. All percentages reflect nominal labels.

| Model | Benchmark | N | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- |
| Swin-Tiny (51) | released | 122,380 | 95.375% | 95.240% |
| Swin-Tiny (51) | exact_filtered | 122,290 | 95.372% | 95.235% |
| ResNet18 (51) | released | 122,380 | 94.605% | 94.463% |
| ResNet18 (51) | exact_filtered | 122,290 | 94.601% | 94.457% |
| MobileNetV3-Large (51) | released | 122,380 | 95.049% | 94.932% |
| MobileNetV3-Large (51) | exact_filtered | 122,290 | 95.045% | 94.927% |

| Swin subgroup | Released N | Accuracy | Macro F1 | Exact-filtered N | Accuracy | Macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| real | 82,374 | 96.947% | 96.519% | 82,348 | 96.946% | 96.518% |
| synthetic | 40,006 | 92.139% | 89.197% | 39,942 | 92.126% | 89.176% |
| line | 37,782 | 95.800% | 95.402% | 37,716 | 95.792% | 95.389% |
| infill | 84,598 | 95.185% | 94.955% | 84,574 | 95.184% | 94.954% |
| real_line | 15,459 | 98.512% | 98.391% | 15,453 | 98.512% | 98.390% |
| real_infill | 66,915 | 96.585% | 96.096% | 66,895 | 96.584% | 96.095% |
| synthetic_line | 22,323 | 93.921% | 90.813% | 22,263 | 93.905% | 90.785% |
| synthetic_infill | 17,683 | 89.889% | 87.199% | 17,679 | 89.886% | 87.196% |
| balanced_12_strata | 122,380 | 92.936% | 92.895% | 122,290 | 92.929% | 92.887% |

| Comparator | Swin minus comparator macro F1 pp | 97.5% paired CI pp |
| --- | --- | --- |
| ResNet18 (51) | +0.777 | [+0.660, +0.905] |
| MobileNetV3-Large (51) | +0.308 | [+0.187, +0.429] |
