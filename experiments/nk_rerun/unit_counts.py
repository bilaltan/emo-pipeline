#!/usr/bin/env python3
"""
"Why the tail and not C_max" on the ParallelLeiden partitions: units (isolated vertices not counted) and units with
fewer than 100 core vertices in each T_pi of the C_max sweep (Table 9), read from the stored tables (no Spark).
The earlier probe (experiments/tableA/probe_units.py) re-split one leidenalg detection; ParallelLeiden is not
reproducible run to run, so every C_max here has its own Phase 1, the one Table 9 trains on.

    bash scripts/wsl_run.sh python experiments/nk_rerun/unit_counts.py --out results/nk_rerun/tableA/unit_counts.jsonl
"""
import argparse
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from pipeline.utils.store_io import snapshot  # noqa: E402


def col(url, c):
    fs, files, _ = snapshot(url)
    return np.concatenate([pq.read_table(f, filesystem=fs, columns=[c]).column(c).to_numpy() for f in files])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="ogbn-products")
    ap.add_argument("--c-max", type=int, nargs="+", default=[5000, 10000, 20000, 40000])
    ap.add_argument("--store", default=os.path.expanduser("~/lakegrl/store_nk"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = f"{a.store}/{a.dataset}"
    linked = np.unique(col(f"{s}/edges", "src"))   # edges are stored both ways: every vertex with an edge is a src
    for c in a.c_max:
        ids, cid = col(f"{s}/communities/nk_leiden_c{c}", "id"), col(f"{s}/communities/nk_leiden_c{c}", "community_id")
        keep = np.isin(ids, linked)
        _, size = np.unique(cid[keep], return_counts=True)
        rec = dict(dataset=a.dataset, c_max=c, tag=f"nk_leiden_c{c}", vertices=len(ids), isolated=int((~keep).sum()),
                   communities=len(np.unique(cid)), units=len(size), units_lt100_core=int((size < 100).sum()),
                   units_ge_1000_core=int((size >= 1000).sum()), core_max=int(size.max()), core_p50=int(np.median(size)))
        assert rec["communities"] == rec["units"] + rec["isolated"], rec   # every isolated vertex is its own community
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
