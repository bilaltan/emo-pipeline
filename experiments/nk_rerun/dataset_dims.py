#!/usr/bin/env python3
"""
Table 2's feature column: the length of the stored feature vector (first row of the Phase 0 vertex table), read only.

    bash scripts/wsl_run.sh python experiments/nk_rerun/dataset_dims.py ~/lakegrl/store_nk ogbn-arxiv reddit ogbn-products
    bash scripts/wsl_run.sh python experiments/nk_rerun/dataset_dims.py $P100M_STORE ogbn-papers100M
(JSON lines on stdout -> results/0_datasets/dataset_dims.jsonl)
"""
import json
import sys

import pyarrow.parquet as pq

from pipeline.utils.store_io import snapshot   # scripts/wsl_run.sh puts the package on PYTHONPATH

store, names = sys.argv[1], sys.argv[2:]
for ds in names:
    fs, files, _ = snapshot(f"{store}/{ds}/nodes")
    pf = pq.ParquetFile(files[0], filesystem=fs)
    col = next(c for c in pf.schema_arrow.names if c in ("features", "x", "feat"))
    first = pf.read_row_group(0, columns=[col]).column(col)[0].as_py()
    print(json.dumps(dict(store=store, dataset=ds, feature_column=col, feat_dim=len(first))), flush=True)
