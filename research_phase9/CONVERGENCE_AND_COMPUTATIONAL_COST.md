# Convergence and computational cost

| Fit roster | Arm | Validation-selected steps (51/52/53) | Unique images reached at selected steps | Median fit seconds | Max allocated MiB |
| --- | --- | --- | --- | --- | --- |
| 4000 | R18 | 1440, 1440, 720 | 4,000, 4,000, 4,000 | 23.199 | 1604.500 |
| 4000 | Mobile | 360, 1440, 1440 | 4,000, 4,000, 4,000 | 35.589 | 2146.380 |
| 4000 | Swin | 1440, 720, 720 | 4,000, 4,000, 4,000 | 122.397 | 5382.599 |
| 10000 | R18 | 1440, 1440, 1440 | 10,000, 10,000, 10,000 | 24.295 | 2469.609 |
| 10000 | Mobile | 360, 720, 360 | 10,000, 10,000, 10,000 | 39.786 | 3004.168 |
| 10000 | Swin | 1440, 360, 720 | 10,000, 10,000, 10,000 | 126.239 | 6243.254 |
| 25000 | R18 | 360, 1440, 1440 | 23,040, 25,000, 25,000 | 24.210 | 4623.911 |
| 25000 | Mobile | 1440, 1440, 1440 | 25,000, 25,000, 25,000 | 41.038 | 5156.744 |
| 25000 | Swin | 1440, 1440, 360 | 25,000, 25,000, 23,040 | 125.364 | 8394.824 |
| 50000 | R18 | 1440, 1440, 1440 | 50,000, 50,000, 50,000 | 35.930 | 8212.078 |
| 50000 | Mobile | 2160, 1440, 1440 | 50,000, 50,000, 50,000 | 61.223 | 8747.638 |
| 50000 | Swin | 2160, 1440, 1440 | 50,000, 50,000, 50,000 | 186.736 | 11985.487 |
| 100000 | R18 | 2160, 2160, 2160 | 100,000, 100,000, 100,000 | 36.124 | 15390.459 |
| 100000 | Mobile | 1440, 2160, 720 | 92,160, 100,000, 46,080 | 58.028 | 15926.019 |
| 100000 | Swin | 2160, 2160, 1440 | 100,000, 100,000, 92,160 | 188.121 | 19163.869 |

The 100K roster completes its first pass after 1,563 fixed minibatches. A checkpoint at 1,440 updates has seen 92,160 unique images, and 720 sees 46,080. The 2,160-update comparison covers all 100K. Fit times include validation and checkpointing. Four compatible 4K records retain Phase 8C timing. The inherited recipes use no additional per-architecture search. The 2,000 previously exposed images had no role in selection.

| Arm | Fitted parameters | MACs/image | Measured standalone mean e2e b1 ms | Median b1 ms | P95 ms |
| --- | --- | --- | --- | --- | --- |
| R18 | 11,178,051 | 1,813,562,880 | 3.455 | 3.282 | 3.873 |
| Mobile | 4,205,875 | 215,313,600 | 8.289 | 7.561 | 15.059 |
| Swin | 27,521,661 | 4,489,800,960 | 13.088 | 12.015 | 22.467 |

MACs and parameter counts come from verified Phase 8C architecture measures. Phase 9 timing uses the archived-checkpoint panel with identical architecture operators. It includes decode, normalization, transfer and host synchronization on this workstation.
