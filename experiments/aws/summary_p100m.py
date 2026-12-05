#!/usr/bin/env python3
"""
ogbn-papers100M on EMR: Phase 2 (p100m_phase2.jsonl) and Phase 3 = 3 cold reads of the units
(p100m_read.jsonl) + Stage 3b seeds 0-2, 10 epochs (p100m_train.jsonl, units_seed*.parquet), as results/aws/p100m/
SUMMARY.md. Mean +- sample std over the runs.

    python experiments/aws/summary_p100m.py [DIR]   (DIR: results/aws/p100m, or results/aws/p100m/N8 for 8 nodes)
"""
import glob
import json
import os
import statistics as st
import sys

import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "results/aws/p100m"
K2 = str(("phase2", "ogbn-papers100M", "nk_leiden"))
K3 = str(("phase3b", "ogbn-papers100M", "nk_leiden", "sage"))


def ms(v, f=",.1f"):
    return f"{format(st.mean(v), f)} ± {format(st.stdev(v), f)}" if len(v) > 1 else format(v[0], f)


def each(v, f=".1f"):
    return ", ".join(format(x, f) for x in v)


def load(name):
    return [json.loads(line) for line in open(os.path.join(D, name))]


p2 = load("p100m_phase2.jsonl")[-1]
rd = load("p100m_read.jsonl")
tr = sorted({r["seed"]: r for r in load("p100m_train.jsonl") if r.get("stage3b_node_acc") is not None}.values(),
            key=lambda r: r["seed"])
units = {int(f.split("seed")[1].split(".")[0]): pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/units_seed*.parquet"))}
s0 = min(units)
u0 = units[s0]
major = u0[u0["community_id"] >= 0]
read_s = [r["wall_s"] for r in rd]
train_s = [r["phase_seconds"][K3] for r in tr]
acc = [100 * r["stage3b_node_acc"] for r in tr]
val = [100 * r["stage3b_node_val_acc"] for r in tr]
peak = [r["stage3b_peak_mem_mb_max"] for r in tr]
steps = ", ".join(f"{k} {v:,.1f}" for k, v in p2["phase2_steps"].items())

W = rd[0]["spark_executors"]
L = [f"# ogbn-papers100M on EMR ({W // 4} x m5.2xlarge core, W = {W} workers x 1 core x 4 GB + 1.5 GB overhead)", "",
     f"Phase 2 (code {p2['git']}): {p2['phase_seconds'][K2]:,.1f} s ({steps})", "",
     f"Phase 3 (code {tr[0]['git']}, macro-graph cap {tr[0]['macro_cap']}, seeds {[r['seed'] for r in tr]}, "
     f"{tr[0]['epochs']} epochs; cold reads: {len(rd)} runs, {rd[0]['procs']} Spark readers)", "",
     "| | mean ± std | runs |", "|---|---|---|",
     f"| Cold read of all units from S3 (s) | {ms(read_s)} | {each(read_s)} |",
     f"| Stage 3b, 10 epochs (s) | {ms(train_s)} | {each(train_s)} |",
     f"| Test accuracy (%) | {ms(acc, '.2f')} | {each(acc, '.2f')} |",
     f"| Validation accuracy (%) | {ms(val, '.2f')} | {each(val, '.2f')} |",
     f"| Unit worker peak RSS, max over units (MB) | {ms(peak, ',.0f')} | {each(peak, '.0f')} |", "",
     f"Cold read: {rd[0]['gets']:,} GETs, {rd[0]['bytes'] / 1e9:.2f} GB, {rd[0]['node_rows']:,} node rows, "
     f"{rd[0]['edge_rows']:,} edges, {rd[0]['items']:,} units in {rd[0]['bins']:,} bins; checksums "
     f"{sorted({r['check_md5'][:8] for r in rd})}.",
     f"Test nodes scored: {tr[0]['stage3b_n_test_scored']:,} of {tr[0]['n_test_all']:,}. Units: {len(major):,} major "
     f"({int((major['n_train'] > 0).sum()):,} with training labels, {int((major['n_test'] > 0).sum()):,} with test "
     f"nodes) + the global model for {int(u0.loc[u0['community_id'] < 0, 'n_nodes'].sum()):,} minor-community nodes.",
     f"Unit graphs (seed {s0}): edges median {int(major['n_edges'].median()):,}, max {int(major['n_edges'].max()):,}; "
     f"worker peak RSS median {major['peak_mem_mb'].median():,.0f} MB, max {major['peak_mem_mb'].max():,.0f} MB."]
open(f"{D}/SUMMARY.md", "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
print("\n".join(L))
