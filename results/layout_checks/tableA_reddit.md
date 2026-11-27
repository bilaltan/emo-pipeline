**reddit** (65 communities, 2 minor; 65 work items at cap 10,000; Phase 2 0 s; 1 executor x 20 cores)

| Layout | Write time (s) | Storage (GB), files (< 1 MB) | Bytes read (GB), amplification | Stage 3b read time (s) |
| --- | --- | --- | --- | --- |
| Z-order (2 MB RG) | 139.2 ± 3.8 | 1.29, 2 (0) | 6.12, 4.8x | 12.6 ± 0.5 (n=3, 20 readers) |
| Liquid (2 MB RG) | 137.1 ± 2.0 | 1.29, 2 (0) | 6.27, 4.9x | 12.1 ± 0.0 (n=3, 20 readers) |
| Coarse-key Hive | 18.4 ± 1.0 | 1.29, 128 (21) | 1.34, 1.0x | 7.2 ± 0.4 (n=3, 20 readers) |
