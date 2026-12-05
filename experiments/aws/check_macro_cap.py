#!/usr/bin/env python3
"""
Self-check of Stage 3b's lean macro-graph helpers on a random macro-graph, no Spark: the meta-edges
_meta_edges gathers from _macro_csr (the stored p2_macro_edges, read by each worker) are the ones the old loop over the
broadcast adjacency dict collected, for every unit context; _cap_supers ranks by edge count, ties to the lower community.

    bash scripts/wsl_run.sh python experiments/aws/check_macro_cap.py
"""
import os
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from pipeline.phases.phase3b_caan import _cap_supers, _macro_csr, _meta_edges  # noqa: E402

rng = np.random.default_rng(0)
sup = -1000 - np.arange(60)                      # 60 super-nodes, 40 minor nodes
minor = 10_000 + np.arange(40)
ids = np.concatenate([sup, minor])
e = np.unique(rng.choice(ids, size=(3000, 2)), axis=0)
e = e[e[:, 0] != e[:, 1]]
e = e[np.lexsort((e[:, 1], e[:, 0]))]           # as write_macro: sorted by (src, dst)

with tempfile.TemporaryDirectory() as d:          # a one-file Delta table, as Phase 2 writes it
    os.makedirs(f"{d}/_delta_log")
    pq.write_table(pa.table({"src": e[:, 0], "dst": e[:, 1]}), f"{d}/part-0.parquet", row_group_size=500)
    with open(f"{d}/_delta_log/00000000000000000000.json", "w") as f:
        f.write('{"add": {"path": "part-0.parquet", "size": 1, "dataChange": true}}\n')
    csr = _macro_csr(f"file://{d}")

adj = {}
for u, v in e.tolist():
    adj.setdefault(u, []).append(v)
for _ in range(200):                              # unit contexts: some super-nodes, some minor nodes
    s = rng.choice(sup, size=rng.integers(0, 60), replace=False)
    m = rng.choice(minor, size=rng.integers(0, 40), replace=False)
    ctx = set(s.tolist()) | set(m.tolist())
    old = {(u, v) for u in ctx for v in adj.get(u, []) if v in ctx}
    ns, nd = _meta_edges(csr, s, m)
    assert set(zip(ns.tolist(), nd.tolist())) == old and len(ns) == len(old)

assert _cap_supers([-1001, -1002, -1003, -1004], [5, 7, 7, 1], 2).tolist() == [-1002, -1003]   # 7, 7 (c 2 < 3)
assert _cap_supers([-1003, -1002], [4, 4], 1).tolist() == [-1002]                              # tie: lower c
print(f"ok: {len(e)} macro edges, 200 unit contexts, cap ranking")
