#!/usr/bin/env python3
"""
Phase 2 without the halo-cap broadcast hint (needed for papers100M on EMR) writes the same view:
every table Phase 2 writes, in two stores (Phase 2 run with the hinted and the unhinted code on the same inputs), has
the same rows (EXCEPT ALL empty both ways, equal counts), features included. Prints and appends one JSON line; rc 1
if any table differs.

    bash scripts/wsl_run.sh python experiments/aws/check_p2_same.py --a <store, hinted> --b <store, unhinted>
"""
import argparse
import json
import os
import sys

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession

TABLES = ("p2_nodes", "p2_edges", "p2_macro_nodes", "p2_macro_edges", "p2_unit_plan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--dataset", default="ogbn-products")
    ap.add_argument("--tag", default="nk_leiden_c10000")
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default="results/aws/p100m/p2_check.jsonl")
    args = ap.parse_args()
    b = (SparkSession.builder.appName("check-p2-same").master("local[20]")
         .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
         .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
         .config("spark.driver.memory", "16g").config("spark.sql.shuffle.partitions", "80"))
    spark = configure_spark_with_delta_pip(b).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    rec = {"dataset": args.dataset, "tag": args.tag, "a": args.a, "b": args.b, "note": args.note}
    for t in TABLES:
        da, db = (spark.read.format("delta").load(f"file://{s}/{args.dataset}/{t}/{args.tag}/") for s in (args.a, args.b))
        assert da.columns == db.columns, f"{t}: columns {da.columns} vs {db.columns}"
        rec[t] = {"rows": [da.count(), db.count()], "a_not_b": da.exceptAll(db).count(), "b_not_a": db.exceptAll(da).count()}
        print(t, rec[t], flush=True)
    rec["identical"] = all(r["rows"][0] == r["rows"][1] and not r["a_not_b"] and not r["b_not_a"]
                           for r in (rec[t] for t in TABLES))
    print(json.dumps(rec))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    sys.exit(0 if rec["identical"] else 1)


if __name__ == "__main__":
    main()
