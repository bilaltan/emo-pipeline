# Convergence: test accuracy vs wall-clock seconds incl. data loading

One run per epoch budget E, seeds 0-2 (mean ± sample std). x = load + train, load = the method's mean over all its runs. Full graph: load_seconds (cached tensors; one-time Delta export not counted) + train_seconds. LakeGRL: stage3b_read_s (stored view, 8 workers) + Stage 3b wall minus read. experiments/convergence/run.sh, plot.py.

## ogbn-products

| E | Full-graph load + train s | Full-graph acc (%) | LakeGRL load + train s | LakeGRL acc (%) |
|---|---|---|---|---|
| 1 | 25.5 + 2.2 ± 0.9 | 26.94 ± 0.00 | 51.3 + 51.2 ± 4.0 | 69.41 ± 0.03 |
| 2 | 25.5 + 3.6 ± 1.0 | 26.94 ± 0.00 | 51.3 + 48.6 ± 0.4 | 69.59 ± 0.02 |
| 5 | 25.5 + 7.4 ± 0.9 | 37.10 ± 1.07 | 51.3 + 49.9 ± 0.3 | 73.44 ± 0.35 |
| 10 | 25.5 + 14.1 ± 1.0 | 54.49 ± 0.41 | 51.3 + 57.0 ± 0.4 | 74.76 ± 0.13 |
| 20 | 25.5 + 27.5 ± 1.2 | 62.35 ± 0.16 | 51.3 + 70.0 ± 1.5 | 75.82 ± 0.16 |
| 40 | 25.5 + 54.2 ± 1.4 | 70.35 ± 0.08 | 51.3 + 113.6 ± 0.9 | 76.23 ± 0.23 |
| 60 | 25.5 + 81.1 ± 1.6 | 72.03 ± 0.06 | 51.3 + 170.8 ± 0.3 | 76.35 ± 0.26 |
| 80 | 25.5 + 91.5 ± 1.7 | 72.67 ± 0.12 | 51.3 + 200.2 ± 0.7 | 76.19 ± 0.14 |
| 100 | 25.5 + 114.1 ± 2.0 | 73.17 ± 0.13 | 51.3 + 253.8 ± 0.6 | 76.21 ± 0.13 |

Load: Full-graph GraphSAGE 25.5 s, LakeGRL GraphSAGE 51.3 s

## Reddit

| E | Full-graph load + train s | Full-graph acc (%) | LakeGRL load + train s | LakeGRL acc (%) |
|---|---|---|---|---|
| 1 | 20.9 + 2.4 ± 0.8 | 20.57 ± 0.00 | 40.3 + 12.3 ± 1.4 | 89.42 ± 0.13 |
| 2 | 20.9 + 3.6 ± 0.3 | 20.61 ± 0.04 | 40.3 + 11.9 ± 1.5 | 89.67 ± 0.24 |
| 5 | 20.9 + 7.8 ± 0.3 | 47.76 ± 1.02 | 40.3 + 12.6 ± 0.7 | 91.27 ± 0.68 |
| 10 | 20.9 + 14.8 ± 0.4 | 71.72 ± 0.83 | 40.3 + 13.5 ± 1.6 | 92.30 ± 0.36 |
| 20 | 20.9 + 28.8 ± 0.4 | 90.51 ± 0.72 | 40.3 + 17.0 ± 3.4 | 93.43 ± 0.04 |
| 40 | 20.9 + 56.9 ± 0.3 | 94.35 ± 0.07 | 40.3 + 25.7 ± 1.7 | 94.37 ± 0.07 |
| 60 | 20.9 + 85.1 ± 0.3 | 94.89 ± 0.07 | 40.3 + 38.9 ± 0.3 | 94.60 ± 0.03 |
| 80 | 20.9 + 91.2 ± 0.3 | 95.02 ± 0.06 | 40.3 + 42.0 ± 1.1 | 94.67 ± 0.04 |
| 100 | 20.9 + 113.8 ± 0.3 | 95.18 ± 0.11 | 40.3 + 52.8 ± 1.6 | 94.71 ± 0.05 |

Load: Full-graph GraphSAGE 20.9 s, LakeGRL GraphSAGE 40.3 s

