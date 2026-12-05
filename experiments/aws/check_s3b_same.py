#!/usr/bin/env python3
"""
Stage 3b with the macro-graph cap and the memory fixes gives the same results on a graph below
the cap: two Stage 3b runs (old and new code, same seed, same view) leave per-unit results (each store's Phase 3b
checkpoint: every unit and the global model's minor rows) and run records that agree on everything but times, reads
and memory. Prints and appends one JSON line; rc 1 if anything differs.

    bash scripts/wsl_run.sh python experiments/aws/check_s3b_same.py --a <store, old> --b <store, new> \
        --ja <old run's --json-out> --jb <new run's --json-out>
"""
import argparse
import json
import os
import sys

import pandas as pd

UNIT = ["community_id", "n_nodes", "n_edges", "n_train", "n_val", "n_test", "n_boundary", "n_internal",
        "comm_test_acc", "comm_val_acc", "minor_scores", "acc_gnn_head", "acc_mlp_head", "head_used", "boundary_acc",
        "internal_acc", "comm_link_auc"]
RUN = ["stage3b_node_acc", "stage3b_node_val_acc", "stage3b_acc_minor_global", "stage3b_acc_minor_unit",
       "stage3b_n_test_scored", "n_units_stage3b", "n_test_all"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("a", "b", "ja", "jb"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--ckpt", default="gnn-bench-checkpoint/phase3b/run-all/ogbn-products_nk_leiden_sage_macro.parquet")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="results/aws/p100m/s3b_check.jsonl")
    args = ap.parse_args()
    ua, ub = (pd.read_parquet(os.path.join(s, args.ckpt))[UNIT] for s in (args.a, args.b))
    ua, ub = (u.sort_values(UNIT, kind="mergesort").reset_index(drop=True) for u in (ua, ub))
    ra, rb = (json.loads(open(j).readlines()[-1]) for j in (args.ja, args.jb))
    diff_cols = [c for c in UNIT if len(ua) != len(ub) or not ua[c].equals(ub[c])]
    diff_run = {k: (ra.get(k), rb.get(k)) for k in RUN if ra.get(k) != rb.get(k)}
    rec = {"note": args.note, "units": [len(ua), len(ub)], "unit_cols_differing": diff_cols, "run_differing": diff_run,
           "acc": [ra.get("stage3b_node_acc"), rb.get("stage3b_node_acc")],
           "git": [ra.get("git"), rb.get("git")], "macro_cap_b": rb.get("macro_cap"),
           "lean_b": rb.get("stage3b_macro_lean"),
           "stage3b_s": [r.get("phase_seconds", {}).get("('phase3b', 'ogbn-products', 'nk_leiden', 'sage')")
                         for r in (ra, rb)],
           "peak_mem_mb_max": [ra.get("stage3b_peak_mem_mb_max"), rb.get("stage3b_peak_mem_mb_max")]}
    rec["identical"] = not diff_cols and not diff_run
    print(json.dumps(rec))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    sys.exit(0 if rec["identical"] else 1)


if __name__ == "__main__":
    main()
