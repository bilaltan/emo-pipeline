"""Phase 1 check: leidenalg (single core, Phase 1's 'leiden') vs NetworKit ParallelLeiden ('nk_leiden')
on the same graph and machine. Edges as Phase 1 collects them (src < dst of the Delta edges table), seed 42 as
Phase 1. Per run: detection time, community count + size distribution, modularity, NMI vs labels and vs leidenalg,
communities whose members are not connected inside the community (ParallelLeiden does not guarantee connectivity),
and the C_max split (split_units, max_core = C_max / 2): leidenalg's (igraph, forked workers) on the leidenalg
partition, ParallelLeiden's on each ParallelLeiden partition: units, unit sizes, split time.
    python experiments/nk_leiden/compare.py --dataset ogbn-products --threads 1 8 20 --seeds 42 0 1 --out ...jsonl"""
import argparse
import json
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import normalized_mutual_info_score as nmi

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="ogbn-products")
ap.add_argument("--store", default=None)
ap.add_argument("--threads", type=int, nargs="+", default=[1, 8, 20])
ap.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1], help="extra seeds run at --seed-threads")
ap.add_argument("--seed-threads", type=int, default=8)
ap.add_argument("--max-core", type=int, default=5000, help="C_max / 2: communities above it are split in Phase 1")
ap.add_argument("--out", required=True)
args = ap.parse_args()

import os
store = args.store or os.environ.get("LAKEGRL_STORE", os.path.expanduser("~/lakegrl/store"))
from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession, functions as F
spark = configure_spark_with_delta_pip(
    SparkSession.builder.master("local[8]").config("spark.driver.memory", "12g")
    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")).getOrCreate()
e = (spark.read.format("delta").load(f"{store}/{args.dataset}/edges").filter(F.col("src") < F.col("dst"))
     .select(F.col("src").alias("u"), F.col("dst").alias("v")).toPandas())
lab = spark.read.format("delta").load(f"{store}/{args.dataset}/nodes").select("id", "label").toPandas()
spark.stop()
nids = np.union1d(e.u.values, e.v.values)
u, v = np.searchsorted(nids, e.u.values), np.searchsorted(nids, e.v.values)
del e
lab = lab.set_index("id").label.reindex(nids).values
n, m = len(nids), len(u)
deg = np.bincount(u, minlength=n) + np.bincount(v, minlength=n)
print(f"{args.dataset}: {n:,} nodes with edges, {m:,} undirected edges (src<dst)", flush=True)


def stats(memb):
    memb = np.unique(memb, return_inverse=True)[1]
    k = int(memb.max()) + 1
    size = np.bincount(memb, minlength=k)
    same = memb[u] == memb[v]
    q = same.sum() / m - ((np.bincount(memb, weights=deg, minlength=k) / (2 * m)) ** 2).sum()
    # components of the graph restricted to intra-community edges; a community is disconnected if it spans > 1
    _, comp = connected_components(coo_matrix((np.ones(same.sum(), np.int8), (u[same], v[same])), shape=(n, n)),
                                   directed=False)
    parts = np.bincount(np.unique(memb.astype(np.int64) * (int(comp.max()) + 1) + comp) // (int(comp.max()) + 1),
                        minlength=k)
    pct = np.percentile(size, [50, 90, 99])
    return memb, dict(communities=k, singletons=int((size == 1).sum()), below_100=int((size < 100).sum()),
                      nodes_in_below_100=int(size[size < 100].sum()), median=float(pct[0]), p90=float(pct[1]),
                      p99=float(pct[2]), max=int(size.max()), above_max_core=int((size > args.max_core).sum()),
                      nodes_above_max_core=int(size[size > args.max_core].sum()), modularity=round(float(q), 4),
                      disconnected=int((parts > 1).sum()), nmi_labels=round(float(nmi(lab, memb)), 4))


rows = []
from pipeline.phases.phase1_community import split_units


def split(row, memb, G):
    t = time.time()
    out, st = split_units(G, memb, args.max_core, 1.0, 42, processes=8 if G is not None else row["threads"],
                          edges=None if G is not None else (u, v))
    size = np.bincount(np.unique(out, return_inverse=True)[1])
    assert size.max() <= args.max_core and len(out) == n
    return dict(split_s=round(time.time() - t, 1), split_engine="leidenalg" if G is not None else "nk",
                units=int(len(size)), communities_split=st["split"], split_calls=st["leiden_calls"],
                unit_median=float(np.median(size)), unit_p90=float(np.percentile(size, 90)), unit_max=int(size.max()),
                units_above_1000=int((size > 1000).sum()))


def record(row, memb, G=None):
    memb, s = stats(memb)
    row.update(s)
    row.update(split(row, memb, G))
    if rows:
        row["nmi_vs_leidenalg"] = round(float(nmi(ref, memb)), 4)
    print(json.dumps(row), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(dict(row, dataset=args.dataset, nodes=n, edges=m, time=time.strftime("%F %T"))) + "\n")
    rows.append(row)
    return memb


import igraph as ig, leidenalg, random
t = time.time()
G = ig.Graph(n=n, edges=np.column_stack([u, v]), directed=False)
ig_s = time.time() - t
ig.set_random_number_generator(random.Random(42))
t = time.time()
part = leidenalg.find_partition(G, leidenalg.RBConfigurationVertexPartition, resolution_parameter=1.0, seed=42)
ref = record(dict(alg="leidenalg", threads=1, seed=42, build_s=round(ig_s, 1), detect_s=round(time.time() - t, 1)),
             np.asarray(part.membership), G)
del G, part

import networkit as nk
for th, sd in [(t_, 42) for t_ in args.threads] + [(args.seed_threads, s) for s in args.seeds if s != 42]:
    nk.setNumberOfThreads(th)
    nk.engineering.setSeed(sd, True)
    t = time.time()
    g = nk.Graph(n, weighted=False, directed=False)
    g.addEdges((u.astype(np.uint64), v.astype(np.uint64)))
    b = time.time() - t
    assert g.numberOfNodes() == n and g.numberOfEdges() == m, (g.numberOfNodes(), g.numberOfEdges(), n, m)
    t = time.time()
    pl = nk.community.ParallelLeiden(g, iterations=3, randomize=True, gamma=1.0)
    pl.run()
    record(dict(alg="nk_parallel_leiden", threads=nk.getMaxNumberOfThreads(), seed=sd, build_s=round(b, 1),
                detect_s=round(time.time() - t, 1)), np.asarray(pl.getPartition().getVector()))
    del g, pl
