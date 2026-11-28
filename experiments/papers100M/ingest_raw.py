#!/usr/bin/env python3
"""
Phase 0 of a large OGB node dataset through the loader ogbn-products uses (scripts/run_local_pipeline.py
ingest_ogb_raw, called unmodified): OGB's library-agnostic files, the official split, edges as unique undirected
pairs. For ogbn-papers100M the pipeline's own dispatch would take its PyG loader instead, which
keeps the src < dst entries only (right for graphs stored in both directions, not for papers100M's one-way citations)
and draws a random split. run_local_pipeline.py then finds these tables and skips its Phase 0.

    LAKEGRL_STORE=... DATA_ROOT=... python experiments/papers100M/ingest_raw.py --dataset ogbn-papers100M --cores 16 --driver-mem 400g
"""
import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import run_local_pipeline as rlp  # noqa: E402
from delta import configure_spark_with_delta_pip  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, help="OGB name, e.g. ogbn-papers100M (files under DATA_ROOT/raw/ogb)")
ap.add_argument("--cores", type=int, default=8)
ap.add_argument("--driver-mem", default="16g")
ap.add_argument("--json-out", default=None)
args = ap.parse_args()

# run_local_pipeline.py's session (local mode)
builder = (SparkSession.builder.appName("lakegrl-ingest-raw")
           .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
           .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
           .config("spark.driver.memory", args.driver_mem)
           .config("spark.sql.shuffle.partitions", str(args.cores * 2))
           .config("spark.sql.execution.arrow.pyspark.enabled", "true")
           .config("spark.sql.parquet.columnarReaderBatchSize", "512")
           .config("spark.sql.execution.arrow.maxRecordsPerBatch", "500"))
spark = configure_spark_with_delta_pip(builder.master(f"local[{args.cores}]")).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

t0 = time.time()
n, m, c, f = rlp.ingest_ogb_raw(spark, args.dataset, args.dataset)
rec = {"dataset": args.dataset, "phase0_seconds": round(time.time() - t0, 1), "n_nodes": n, "n_edges_directed": m,
       "n_classes": c, "feat_dim": f, "store": rlp.STORE, "cores": args.cores, "driver_mem": args.driver_mem,
       "time": time.strftime("%Y-%m-%d %H:%M:%S")}
print(f"  Phase 0: {n:,} nodes, {m:,} directed edges -> Delta  [{rec['phase0_seconds']:.1f}s]")
print("PHASE0_RECORD " + json.dumps(rec))
if args.json_out:
    with open(args.json_out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
spark.stop()
