# Controlled simulation robustness

Reused 107 held geometry states, 19 bakes and their matched base, palette and zoom views. Input resizing is common. Palette preserves the projection of the held mesh. Zoom changes the projection while retaining world geometry. Group results by mesh and bake. Pairs repeat across seeds and do not create independent simulations.

| Model | Budget | Pattern | Intervention | Pairs | Base agreement | View agreement | Class flips | JS divergence | Confidence pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Mobile | 100000 | line | held_palette | 168 | 38.1% | 39.3% | 17.3% | 0.067 | +6.31 |
| Mobile | 100000 | line | zoom | 168 | 38.1% | 37.5% | 19.0% | 0.068 | -5.98 |
| Mobile | 100000 | infill | held_palette | 153 | 35.9% | 35.3% | 15.0% | 0.054 | +4.58 |
| Mobile | 100000 | infill | zoom | 153 | 35.9% | 45.8% | 17.6% | 0.052 | -8.05 |
| Mobile | 10000 | line | held_palette | 168 | 39.3% | 39.3% | 1.8% | 0.017 | +5.15 |
| Mobile | 10000 | line | zoom | 168 | 39.3% | 37.5% | 26.8% | 0.078 | -6.73 |
| Mobile | 10000 | infill | held_palette | 153 | 41.2% | 35.3% | 9.8% | 0.048 | +7.71 |
| Mobile | 10000 | infill | zoom | 153 | 41.2% | 59.5% | 22.2% | 0.070 | -0.33 |
| R18 | 100000 | line | held_palette | 168 | 38.1% | 39.3% | 19.0% | 0.043 | +5.17 |
| R18 | 100000 | line | zoom | 168 | 38.1% | 61.3% | 36.3% | 0.077 | -3.73 |
| R18 | 100000 | infill | held_palette | 153 | 35.9% | 35.9% | 14.4% | 0.029 | +3.85 |
| R18 | 100000 | infill | zoom | 153 | 35.9% | 58.2% | 30.1% | 0.094 | -2.68 |
| R18 | 10000 | line | held_palette | 168 | 51.2% | 39.9% | 22.6% | 0.113 | +12.50 |
| R18 | 10000 | line | zoom | 168 | 51.2% | 75.0% | 31.5% | 0.094 | +1.73 |
| R18 | 10000 | infill | held_palette | 153 | 50.3% | 45.8% | 15.0% | 0.059 | +0.65 |
| R18 | 10000 | infill | zoom | 153 | 50.3% | 67.3% | 19.0% | 0.071 | -1.00 |
| Swin | 100000 | line | held_palette | 168 | 39.9% | 38.7% | 13.1% | 0.043 | +6.97 |
| Swin | 100000 | line | zoom | 168 | 39.9% | 51.8% | 17.9% | 0.038 | -1.99 |
| Swin | 100000 | infill | held_palette | 153 | 62.1% | 51.0% | 19.0% | 0.064 | +3.98 |
| Swin | 100000 | infill | zoom | 153 | 62.1% | 68.6% | 12.4% | 0.037 | +1.67 |
| Swin | 10000 | line | held_palette | 168 | 39.3% | 38.1% | 14.9% | 0.064 | -1.85 |
| Swin | 10000 | line | zoom | 168 | 39.3% | 45.2% | 10.1% | 0.027 | -2.41 |
| Swin | 10000 | infill | held_palette | 153 | 43.8% | 37.9% | 21.6% | 0.064 | +1.07 |
| Swin | 10000 | infill | zoom | 153 | 43.8% | 56.2% | 17.6% | 0.048 | +0.77 |

Swin's mean palette flip rate was 18.1% at 10K and 15.9% at 100K. Agreement after the palette change was 38.0% and 44.5%, respectively. Agreement is with the nominal Blender command. Consistency under palette is useful alongside agreement and geometry sensitivity. Differences across training budgets do not validate simulated deposition as physical ground truth.

[Paired interventions with bake IDs](results/simulator_pairs.csv)
