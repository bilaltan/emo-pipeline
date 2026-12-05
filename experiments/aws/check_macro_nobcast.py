#!/usr/bin/env python3
"""
The macro-graph without the broadcast hints on its per-node maps (needed for the papers100M Phase 2 on
EMR) is the one the hinted code built: utils.macro_graph.macro_tables at --old-rev (git show) and at the working tree,
on the same Phase 0 tables and T_pi as Phase 2 passes them, give the same rows (EXCEPT ALL empty both ways, equal
counts), super-node features included. Prints and appends one JSON line.

    bash scripts/wsl_run.sh python experiments/aws/check_macro_nobcast.py --old-rev <rev with the hints>
"""
import argparse
import json
import os
import subprocess
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from delta import configure_spark_with_delta_pip  # noqa: E402
from pyspark.sql import SparkSession, functions as F  # noqa: E402

from pipeline.utils import macro_graph as new  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-rev", required=True)
    ap.add_argument("--dataset", default="ogbn-products")
    ap.add_argument("--tag", default="nk_leiden_c10000")
    ap.add_argument("--store", default=os.path.expanduser("~/lakegrl/store_nk"))
    ap.add_argument("--min-size", type=int, default=100)
    ap.add_argument("--out", default="results/aws/p100m/macro_check.jsonl")
    args = ap.parse_args()
    src = subprocess.run(["git", "show", f"{args.old_rev}:utils/macro_graph.py"], capture_output=True, text=True,
                         check=True).stdout
    assert "F.broadcast(m.toDF" in src, f"{args.old_rev} has no hinted macro_tables"
    old = types.ModuleType("macro_graph_old")
    exec(compile(src, "macro_graph_old", "exec"), old.__dict__)

    b = (SparkSession.builder.appName("check-macro-nobcast").master("local[8]")
         .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
         .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
         .config("spark.driver.memory", "16g").config("spark.sql.shuffle.partitions", "16")
         # no size-based broadcast (as papers100M's 111M-row maps): the unhinted joins are sort-merge, hints still apply
         .config("spark.sql.autoBroadcastJoinThreshold", "-1")
         .config("spark.sql.execution.arrow.pyspark.enabled", "true")
         .config("spark.sql.execution.arrow.maxRecordsPerBatch", "500"))
    spark = configure_spark_with_delta_pip(b).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    base = f"file://{args.store}/{args.dataset}"
    rd = lambda t: spark.read.format("delta").load(f"{base}/{t}/")  # noqa: E731
    # as phase2_subgraph.run_phase2 passes them (tiny 'drop': with_minor)
    comms = rd(f"communities/{args.tag}")
    valid = comms.groupBy("community_id").agg(F.count("*").alias("comm_size")).filter(F.col("comm_size") >= args.min_size)
    inputs = (comms, valid, rd("nodes"), rd("masks"), rd("edges"))

    rec = {"dataset": args.dataset, "tag": args.tag, "old_rev": args.old_rev,
           "new_rev": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "new_dirty": bool(subprocess.run(["git", "-c", "core.autocrlf=true", "status", "--porcelain",
                                             "utils/macro_graph.py"],
                                            capture_output=True, text=True).stdout.strip())}
    built = {}
    for name, mod in (("old", old), ("new", new)):
        t0 = time.time()
        # not persisted: Spark's cache matches plans ignoring hints, so new would read old's rows
        built[name] = mod.macro_tables(*inputs, with_minor=True)
        plans = [d._jdf.queryExecution().sparkPlan().toString() for d in built[name]]   # Spark's plan, pre-AQE
        rec[f"{name}_joins"] = [{j: s.count(j) for j in ("BroadcastHashJoin", "SortMergeJoin")} for s in plans]
        rec[f"{name}_rows"] = [d.count() for d in built[name]]   # (nodes, edges)
        rec[f"{name}_s"] = round(time.time() - t0, 1)
    for i, t in enumerate(("nodes", "edges")):
        o, n = built["old"][i], built["new"][i]
        rec[f"{t}_old_not_new"] = o.exceptAll(n).count()
        rec[f"{t}_new_not_old"] = n.exceptAll(o).count()
    rec["identical"] = (rec["old_rows"] == rec["new_rows"]
                        and not any(rec[f"{t}_{k}"] for t in ("nodes", "edges") for k in ("old_not_new", "new_not_old")))
    print(json.dumps(rec))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    sys.exit(0 if rec["identical"] else 1)


if __name__ == "__main__":
    main()
