**ogbn-products** (53,564 communities, 52,931 minor; 53,564 work items at cap 10,000; Phase 2 0 s; 1 executor x 20 cores)

| Layout | Write time (s) | Storage (GB), files (< 1 MB) | Bytes read (GB), amplification | Stage 3b read time (s) |
| --- | --- | --- | --- | --- |
| Z-order (2 MB RG) | 194.0 ± 6.5 | 2.21, 2 (0) | 147.16, 67.1x | 161.6 ± 0.3 (n=3, 20 readers) |
| Liquid (2 MB RG) | 187.4 ± 2.8 | 2.21, 2 (0) | 160.11, 73.0x | 174.0 ± 0.1 (n=3, 20 readers) |
| Coarse-key Hive | 27.1 ± 1.2 | 2.18, 1,268 (722) | 17.29, 7.9x | 51.3 ± 0.3 (n=3, 20 readers) |
