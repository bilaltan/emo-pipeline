#!/usr/bin/env python3
"""
Table 2 (datasets and their Phase 1 units) from a stored ParallelLeiden T_pi, read only: communities by size |C_i|
(= core vertices): major >= rho, minor 1 < |C_i| < rho, isolated |C_i| = 1; plus whether each singleton is a
degree-0 vertex (edges streamed, src only: edges are stored both ways).

    for d in ogbn-arxiv reddit ogbn-products; do
        bash scripts/wsl_run.sh python experiments/nk_rerun/table2_counts.py ~/lakegrl/store_nk $d nk_leiden_c10000
    done
    bash scripts/wsl_run.sh python experiments/nk_rerun/table2_counts.py $P100M_STORE         ogbn-papers100M nk_leiden_c10000
(JSON lines on stdout -> results/0_datasets/table2_counts.jsonl)
"""
import json
import sys

import numpy as np
import pyarrow.parquet as pq

from pipeline.utils.store_io import snapshot   # scripts/wsl_run.sh puts the package on PYTHONPATH

RHO = 100
store, ds, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
S = f"{store}/{ds}"


def cols(url, names):
    fs, files, _ = snapshot(url)
    t = [pq.read_table(f, filesystem=fs, columns=names) for f in files]
    return [np.concatenate([x.column(c).to_numpy() for x in t]) for c in names]


fs, efiles, _ = snapshot(f"{S}/edges")
has_edge = None
for f in efiles:
    pf = pq.ParquetFile(f, filesystem=fs)
    for g in range(pf.num_row_groups):
        src = pf.read_row_group(g, columns=["src"]).column("src").to_numpy()
        if has_edge is None or src.max() >= len(has_edge):
            grown = np.zeros(max(int(src.max()) + 1, 0 if has_edge is None else 2 * len(has_edge)), bool)
            if has_edge is not None:
                grown[:len(has_edge)] = has_edge
            has_edge = grown
        has_edge[src] = True

for tag in tags:
    ids, cid = cols(f"{S}/communities/{tag}", ["id", "community_id"])
    assert len(np.unique(ids)) == len(ids), "vertex in two communities"
    u, inv, size = np.unique(cid, return_inverse=True, return_counts=True)
    major, single = size >= RHO, size == 1
    minor = ~major & ~single
    deg0 = ~has_edge[ids] if ids.max() < len(has_edge) else ~np.pad(has_edge, (0, int(ids.max()) + 1 - len(has_edge)))[ids]
    r = dict(store=store, dataset=ds, tag=tag, rho=RHO, vertices=len(ids), communities=len(u),
             major=int(major.sum()), minor=int(minor.sum()), isolated=int(single.sum()),
             v_major=int(size[major].sum()), v_minor=int(size[minor].sum()),
             major_core_min=int(size[major].min()), major_core_max=int(size.max()), major_core_p50=int(np.median(size[major])),
             at_rho=int((size == RHO).sum()), degree0=int(deg0.sum()), singleton_degree0=int((deg0 & single[inv]).sum()),
             degree0_not_singleton=int((deg0 & ~single[inv]).sum()))
    assert r["major"] + r["minor"] + r["isolated"] == r["communities"]
    print(json.dumps(r), flush=True)
