| Study | Fit membership | Replicates | Exposure / selection |
| --- | --- | --- | --- |
| Attention controls | 2K balanced primary | 3 paired optimizer seeds | Matched Phase 8B fixed checkpoint |
| Pretrained efficiency | 500 to 4K balanced | 3 draws × 2 seeds | 1,440 matched updates |
| Balanced scaling | 4K to 100K nested balanced | 3 seeds | Validation-selected within budget |
| Full mixture | 480,725 eligible | 2 paired seeds | 1,440 / 2,880 / 7,512 updates |
| Source control | 50K / 100K real or matched 50:50 | 2 paired seeds | 2,160 matched updates |
| Frozen test | 122,380 released images | Seed 51 primary, seed 52 descriptive | One frozen protocol |
