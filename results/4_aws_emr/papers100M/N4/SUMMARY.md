# ogbn-papers100M on EMR (4 x m5.2xlarge core, W = 16 workers x 1 core x 4 GB + 1.5 GB overhead)

Phase 2 (code d72cc7e): 5,230.7 s (build_s 1,120.9, plan_s 802.6, write_s 2,436.8, macro_s 870.4)

Phase 3 (code 145046e, macro-graph cap 1000, seeds [0, 1, 2], 10 epochs; cold reads: 3 runs, 16 Spark readers)

| | mean ± std | runs |
|---|---|---|
| Cold read of all units from S3 (s) | 513.3 ± 9.6 | 523.8, 510.9, 505.1 |
| Stage 3b, 10 epochs (s) | 3,658.4 ± 7.0 | 3654.1, 3654.7, 3666.5 |
| Test accuracy (%) | 55.11 ± 0.04 | 55.13, 55.13, 55.06 |
| Validation accuracy (%) | 60.28 ± 0.09 | 60.36, 60.27, 60.19 |
| Unit worker peak RSS, max over units (MB) | 2,601 ± 15 | 2597, 2618, 2589 |

Cold read: 107,848 GETs, 124.96 GB, 221,719,146 node rows, 2,123,730,073 edges, 26,954 units in 1,000 bins; checksums ['342f9ee3'].
Test nodes scored: 214,338 of 214,338. Units: 26,954 major (11,247 with training labels, 8,178 with test nodes) + the global model for 76,501 minor-community nodes.
Unit graphs (seed 0): edges median 246,986, max 1,674,461; worker peak RSS median 2,140 MB, max 2,597 MB.
