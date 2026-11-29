# Research significance

| Question | Evidence under the tested protocol |
| --- | --- |
| Does finer spatial resolution help? | Fine-minus-coarse infill was -0.34 pp with attention and +0.15 pp with static mixing. Inspect the line and overall tradeoffs before attributing any gain to resolution. |
| Does adaptive mixing help at fixed resolution? | Attention-minus-static infill was -0.96 pp fine and -0.47 pp coarse. Different signs or wide intervals constrain a general attention claim. |
| Does attention specifically help infill? | The infill-minus-line attention advantage at the coarse grid was -0.39 pp and at the fine grid -6.84 pp. An interaction can arise through harm on line. |
| Data efficiency | The stringent two-adjacent-budget criterion was met against the same-grid mixer and not met against the full CNN. |
| Controlled appearance robustness | Palette flips were 31.46% for M02, 17.45% for M04, and 15.89% for R18. Agreement after palette was 46.42%, 36.76%, and 38.01%. Agreement and stability jointly constrain the robustness interpretation. |
| Predictive reliability | At the 80% calibration target, scaled ensemble acted multiclass error was 9.28% for M02, 10.07% for M04, and 4.71% for R18. At exactly 80% retrospective coverage the values were 9.06%, 8.62%, and 5.44%. See the full curves and probability metrics. |
| Costs | Head MACs rise with grid size and adaptive attention, while the third-stage controls omit the full CNN's fourth stage. Cost and risk warrant comparison alongside point F1. |

The contribution is a direct, capacity-controlled separation of grid resolution and mixing, with pattern-disaggregated results and nested task-image budgets. Convolutional tokenization and non-attention mixing have precedent. Kelly et al. already reported the source dataset and pattern gap. The directly related cross-material ViT study reports a different task and material setup. Its figures do not supply a paired benchmark. The evidence is within-release and cannot support state of the art, run independence, transfer to unseen bioinks, or claims about actual deposition quality. [Kelly et al.](https://doi.org/10.1002/adfm.202424553) · [Zhang et al.](https://doi.org/10.1016/j.aei.2026.104323) · [CvT](https://arxiv.org/abs/2103.15808) · [MLP-Mixer](https://arxiv.org/abs/2105.01601)
