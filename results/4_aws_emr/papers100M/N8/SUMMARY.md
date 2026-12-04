# ogbn-papers100M on EMR (8 x m5.2xlarge core, W = 32 workers x 1 core x 4 GB + 1.5 GB overhead)

Phase 2 (code d3af64c): 2,759.5 s (build_s 565.9, plan_s 401.6, write_s 1,262.4, macro_s 529.6)

Phase 3 (code d3af64c, macro-graph cap 1000, seeds [0, 1, 2], 10 epochs; cold reads: 3 runs, 32 Spark readers)

| | mean ± std | runs |
|---|---|---|
| Cold read of all units from S3 (s) | 258.5 ± 4.0 | 262.9, 257.3, 255.1 |
| Stage 3b, 10 epochs (s) | 1,924.4 ± 24.8 | 1949.8, 1900.2, 1923.0 |
| Test accuracy (%) | 55.11 ± 0.04 | 55.13, 55.13, 55.06 |
| Validation accuracy (%) | 60.28 ± 0.09 | 60.36, 60.27, 60.19 |
| Unit worker peak RSS, max over units (MB) | 2,372 ± 27 | 2347, 2400, 2369 |

Cold read: 107,880 GETs, 124.96 GB, 221,719,146 node rows, 2,123,730,073 edges, 26,954 units in 1,000 bins; checksums ['342f9ee3'].
Test nodes scored: 214,338 of 214,338. Units: 26,954 major (11,247 with training labels, 8,178 with test nodes) + the global model for 76,501 minor-community nodes.
Unit graphs (seed 0): edges median 246,986, max 1,674,461; worker peak RSS median 1,992 MB, max 2,347 MB.
