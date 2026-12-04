#!/usr/bin/env python3
"""
Training labels per unit and where the test accuracy goes (read only), from Stage 3b's per-unit records: ogbn-papers100M
(EMR, N = 4, seed 0) and ogbn-products (the Stage 3b check run on the same code, seed 0). Backs the 4.4 sentence on
papers100M's label sparsity (median training labels per major unit).

    python experiments/aws/label_breakdown.py --out results/4_aws_emr/papers100M/label_breakdown.jsonl
"""
import argparse
import json

import pandas as pd

RUNS = (("ogbn-papers100M", "results/4_aws_emr/papers100M/units/papers100M_N4_seed0.parquet"),
        ("ogbn-products", "results/4_aws_emr/papers100M/units/products_s3b_seed0.parquet"))
BINS = ((1, 10), (10, 50), (50, 200), (200, None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    with open(a.out, "w") as f:
        for ds, path in RUNS:
            u = pd.read_parquet(path)
            glob, major = u[u.community_id < 0], u[u.community_id >= 0]   # community_id < 0: the global model's row
            hit = u.comm_test_acc * u.n_test
            tr = major[major.n_train > 0]
            no_tr = major[major.n_train == 0]
            r = dict(dataset=ds, source=path, major_units=len(major), test_nodes=int(u.n_test.sum()),
                     test_acc=float(hit.sum() / u.n_test.sum()),
                     global_model_test_nodes=int(glob.n_test.sum()),
                     units_with_train_labels=len(tr), units_without_train_labels=len(no_tr),
                     test_nodes_in_units_without_labels=int(no_tr.n_test.sum()),
                     train_labels_per_major_unit_median=float(major.n_train.median()),
                     train_labels_per_labelled_unit_median=float(tr.n_train.median()),
                     by_train_labels=[])
            for lo, hi in BINS:
                b = tr[(tr.n_train >= lo) & ((tr.n_train < hi) if hi else True)]
                r["by_train_labels"].append(dict(lo=lo, hi=hi, units=len(b), test_nodes=int(b.n_test.sum()),
                                                 test_acc=float(hit[b.index].sum() / max(b.n_test.sum(), 1))))
            assert len(major) + len(glob) == len(u) and len(glob) == 1
            f.write(json.dumps(r) + "\n")
            print(json.dumps(r))


if __name__ == "__main__":
    main()
