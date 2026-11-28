# EMR end-to-end run, ogbn-products (ParallelLeiden partition)

1 x m5.xlarge primary + N x m5.2xlarge core nodes, W = 4N workers (1 core, 4 GB each). Phase 2 on EMR from the uploaded Phase 0 tables and T_pi; Stage 3b 10 epochs on the view Phase 2 wrote; reads = the run's units read cold from S3 by W Spark readers. Row 5 = LakeGRL, row 4 = id mod n.

## Row 5

| N | W | Phase 2 (s) | P2 speedup | Stage 3b (s) | S3b speedup | Read (s) | Read GB | GETs | Acc (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 489.0 ± 11.2 | 1.00 | 687.7 ± 5.2 | 1.00 | 54.7 ± 4.7 | 2.32 | 2,540 | 74.61 ± 0.14 |
| 2 | 8 | 302.2 ± 4.9 | 1.62 | 365.0 ± 1.4 | 1.88 | 26.9 ± 2.8 | 2.34 | 2,548 | 74.61 ± 0.14 |
| 4 | 16 | 205.3 ± 1.4 | 2.38 | 204.7 ± 0.4 | 3.36 | 15.9 ± 1.6 | 2.36 | 2,564 | 74.61 ± 0.14 |
| 8 | 32 | 169.0 ± 4.8 | 2.89 | 139.4 ± 2.5 | 4.93 | 7.4 ± 0.6 | 2.37 | 2,596 | 74.61 ± 0.14 |

## Row 4

| N | W | Phase 2 (s) | P2 speedup | Stage 3b (s) | S3b speedup | Read (s) | Read GB | GETs | Acc (%) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 4 | 344.8 | 1.00 | 532.9 ± 4.1 | 1.00 | 54.4 ± 2.6 | 5.80 | 2,088 | 67.76 ± 0.17 |
| 2 | 8 | 217.6 | 1.58 | 288.1 ± 3.9 | 1.85 | 30.3 ± 0.5 | 5.83 | 2,388 | 67.76 ± 0.17 |
| 4 | 16 | 153.5 | 2.25 | 166.2 ± 3.7 | 3.21 | 15.6 ± 0.0 | 5.86 | 2,780 | 67.76 ± 0.17 |
| 8 | 32 | 124.5 | 2.77 | 107.4 ± 2.4 | 4.96 | 9.2 ± 0.2 | 5.91 | 3,276 | 67.76 ± 0.17 |

## Table 6 on the new partition: cold reads on real S3, N = 4 (16 readers; Liquid 3 readers, every 10th work item, x10)

| Layout | Read (s) | GETs | GB | check |
|---|---|---|---|---|
| 1. Join | 245.7 ± 10.3 | 35,459 | 637.23 | b881b0a9 |
| 2. Default MV | 37.9 ± 12.4 | 7,715 | 7.64 | b881b0a9 |
| 3. partitionBy | 641.3 ± 133.5 | 117,446 | 2.40 | b881b0a9 |
| 5. Liquid | ≈6,165 | ≈22,650 | ≈1,368.64 | e098f9c9 |
| 7. + sqrt row group | 16.1 ± 3.1 | 2,587 | 2.36 | b881b0a9 |
| 8b. Ours | 15.8 ± 2.9 | 2,587 | 2.28 | b881b0a9 |

## Table 5 Phase 2 on EMR (ogbn-products-lp, N = 4, W = 16): 180.6 s
