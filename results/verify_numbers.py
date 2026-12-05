#!/usr/bin/env python3
"""Recompute every result number of the paper (abstract, introduction, Section 3's one measured ratio, and all of
Section 4: setup, Tables 2-8, Figure 2 and the text) from the files in results/ and compare it with the paper.

    python verify_numbers.py            (Python 3.8+, standard library only)
    python verify_numbers.py --files    (also list the result files the checks read, and those they do not)

Each line prints OK or DIFF, the paper's value and the value recomputed from the records. Means are over the runs or
seeds of a cell, +- is the sample standard deviation (n - 1).

Phase 1 is NetworKit's ParallelLeiden; every run of a graph reuses one T_pi (ParallelLeiden is multi-threaded and not
reproducible run to run). Full-graph baselines (Table 4 rows 1-2, Table 6's full-graph columns) do not use Phase 1.
"""
import collections
import csv
import json
import math
import os
import statistics as st
import sys

R = os.path.dirname(os.path.abspath(__file__))  # results/
A, B, H, W = (os.path.join(R, d) for d in ("1_tableA_storage", "2_tableB_grl", "3_halo_and_preproc", "4_aws_emr"))
D0, L, M0 = os.path.join(R, "0_datasets"), os.path.join(R, "layout_checks"), os.path.join(R, "lp_m0")
BB, CM, CV = (os.path.join(R, d) for d in ("backbones", "cmax_sweep", "convergence"))
P1, E2, PM = os.path.join(H, "phase1_parallel_leiden"), os.path.join(W, "e2e"), os.path.join(W, "papers100M")
fails, used = [], set()


def path(*p):
    f = os.path.join(*p)
    used.add(os.path.relpath(f, R).replace(os.sep, "/"))
    return f


def load(*p):
    return [json.loads(l) for l in open(path(*p), encoding="utf-8") if l.strip()]


def rows(*p):
    return list(csv.DictReader(open(path(*p), encoding="utf-8")))


def ms(v, d=1):
    return f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}"


def check(what, paper, got):
    """got: one value, or a tuple of acceptable values (a ratio from the raw means, and from the table's rounded cells)"""
    ok = str(paper) in [str(x) for x in got] if isinstance(got, tuple) else str(paper) == str(got)
    shown = " / ".join(dict.fromkeys(str(x) for x in got)) if isinstance(got, tuple) else got
    print(f"{'OK  ' if ok else 'DIFF'} {what}: paper {paper} | records {shown}")
    if not ok:
        fails.append(what)


def section(t):
    print(f"\n== {t}")


def ph(r, p):
    s = r["phase_seconds"] if isinstance(r["phase_seconds"], dict) else json.loads(r["phase_seconds"])
    return next(v for k, v in s.items() if k.startswith(f"('{p}'"))


def x(a, b, ra, rb, d=1):
    """speedup a / b: from the raw means, and from the means rounded as the table shows them (ra, rb decimals)"""
    return (f"{a / b:.{d}f}x", f"{round(a, ra) / round(b, rb):.{d}f}x")


def row_of(r):
    return 3 if r["tiny_comm"] == "keep" else (4 if r["unit_split"] == "idmod" else 5)


DS = ("ogbn-arxiv", "reddit", "ogbn-products")

# ------------------------------------------------------------------------------------------------ records used below
base = load(B, "baselines.jsonl")
pipe = load(B, "pipeline.jsonl")
g = {r["dataset"]: r for r in base if r["baseline"] == "full_graph_sage"}
gp = {r["dataset"]: r for r in pipe if row_of(r) == 5}
p2s = {r["dataset"]: r for r in load(A, "write.jsonl") if r["kind"] == "phase2"}
csvs = {(r["dataset"], r["layout"]): r for r in rows(A, "summary_coalesce.csv")}
w = {(r["dataset"], r["layout"]): r for r in load(A, "write.jsonl") if r["kind"] == "layout"}
reads = {}
for r in load(A, "read_coalesce.jsonl"):
    reads.setdefault((r["dataset"], r["layout"]), []).append(r)
m = lambda ds, lay: st.mean(r["wall_s"] for r in reads[(ds, lay)])  # noqa: E731
acc = {}
for r in base:
    acc.setdefault((r["dataset"], 1 if r["baseline"] == "full_graph_sage" else 2), []).append(r["test_acc"] * 100)
for r in pipe:
    acc.setdefault((r["dataset"], row_of(r)), []).append((r["stage3a_node_acc"] if row_of(r) == 3 else r["stage3b_node_acc"]) * 100)
mean = lambda ds, row: st.mean(acc[(ds, row)])  # noqa: E731
pk = {r["label"]: r["peak_gpu_mb"] for r in load(B, "peak.jsonl")}
gpu = {1: [pk["ogbn-products full"]], 2: [pk["ogbn-products cluster"]]}
for row in (3, 4, 5):
    gpu[row] = [pk[f"ogbn-products row{row} seed{s}"] for s in range(3)]
ea = {}
for r in load(E2, "expA_read.jsonl"):
    ea.setdefault(r["layout"], []).append(r)
sm = lambda lay: st.mean(r["wall_s"] for r in ea[lay])  # noqa: E731
et, er = {}, {}
for r in load(E2, "e2e_train.jsonl"):
    et.setdefault((str(row_of(r)), r["spark_executors"]), []).append(r)
for r in load(E2, "e2e_read.jsonl"):
    er.setdefault((str(r["row"]), r["spark_executors"]), []).append(r)
p2 = lambda v: [ph(r, "phase2") for r in v if not r.get("stage3_only")]  # noqa: E731
e2e = {wk: (st.mean(p2(et[("5", wk)])), st.mean(r["wall_s"] for r in er[("5", wk)]),
            st.mean(ph(r, "phase3b") for r in et[("5", wk)])) for wk in (4, 8, 16, 32)}

# ---------------------------------------------------------------- abstract and introduction
section("Abstract and introduction")
c8b = csvs[("ogbn-products", "merged_blk")]
check("products read from S3, all units (s)", "15.8", f"{sm('merged_blk'):.1f}")
check("read amplification of row 8b (cost model)", "1.0x", f"{float(c8b['amplification']):.1f}x")
check("S3: faster than dynamic joins", "15.5x", x(sm("join"), sm("merged_blk"), 1, 1))
check("S3: faster than Hive partitioning", "40.6x", x(sm("hive"), sm("merged_blk"), 1, 1))
check("accuracy over full-graph GraphSAGE (arxiv, products)", "4.2 and 3.0",
      f"{mean('ogbn-arxiv', 5) - mean('ogbn-arxiv', 1):.1f} and {mean('ogbn-products', 5) - mean('ogbn-products', 1):.1f}")
check("less peak GPU memory than full-graph training", "4.5x", f"{st.mean(gpu[1]) / max(gpu[5]):.1f}x")
check("1 -> 8 EMR nodes: faster reads (ogbn-products)", "7.39x", x(e2e[4][1], e2e[32][1], 1, 1, 2))
check("1 -> 8 EMR nodes: faster training (ogbn-products)", "4.93x", x(e2e[4][2], e2e[32][2], 1, 1, 2))
check("concurrent workers at 8 nodes (products and papers100M)", "32",
      ",".join(sorted({str(k[1]) for k in et if k[1] == 32} | {str(r["spark_executors"]) for r in load(PM, "N8", "p100m_train.jsonl")})))
check("introduction: Z-order and Liquid clustering (rows 4, 5) read amplification over", "70x",
      f"{min(float(csvs[('ogbn-products', l)]['amplification']) for l in ('zorder', 'liquid')):.0f}x (min)"
      if min(float(csvs[('ogbn-products', l)]['amplification']) for l in ('zorder', 'liquid')) <= 70 else "70x")

# ---------------------------------------------------------------- Section 3
section("Section 3: id mod n units with 1-hop halos vs the recursive Leiden units, bytes read on ogbn-products")
rb = {}
for r in load(B, "read_units.jsonl"):
    if r["dataset"] == "ogbn-products":
        rb.setdefault(r["row"], []).append(r["bytes"])
eb = {k: st.mean(r["bytes"] for v in er.values() for r in v if str(r["row"]) == k) for k in ("4", "5")}
check("storage inflation, nearly 3x (local cost-model read; on EMR)", "2.7x",
      f"{st.mean(rb['4']) / st.mean(rb['5']):.1f}x (EMR {eb['4'] / eb['5']:.1f}x)")

# ---------------------------------------------------------------- 4.1 setup, Table 2
section("4.1 setup and Table 2 (datasets and their Phase 1 units at C_max = 10,000, rho = 100)")
t2 = {r["dataset"]: r for r in load(D0, "table2_counts.jsonl")}
fd = {r["dataset"]: r["feat_dim"] for r in load(D0, "dataset_dims.jsonl")}
pt = load(PM, "N4", "p100m_train.jsonl")
gn = {d: (g[d]["n_nodes"], g[d]["n_edges_undirected"], gp[d]["n_classes"]) for d in DS}
gn["ogbn-papers100M"] = (pt[0]["n_nodes"], pt[0]["n_edges"] // 2, pt[0]["n_classes"])
paper_stats = {"ogbn-arxiv": ("169,343", "1.16M", "128", "40", "60", "130", "0"),
               "reddit": ("232,965", "57.3M", "602", "41", "63", "2", "0"),
               "ogbn-products": ("2,449,029", "61.9M", "100", "47", "633", "4,510", "48,421"),
               "ogbn-papers100M": ("111,059,956", "1.6B", "128", "172", "26,954", "7,718", "0")}
for ds, (pv, pe, pf, pc, pmaj, pmin, piso) in paper_stats.items():
    nv, ne, nc = gn[ds]
    c = t2[ds]
    check(f"{ds} |V|", pv, f"{nv:,}")
    check(f"{ds} |E| (undirected)", pe, f"{ne / 1e9:.2g}B" if ne > 1e9 else f"{ne / 1e6:.3g}M")
    check(f"{ds} features", pf, f"{fd[ds]}")
    check(f"{ds} classes", pc, f"{nc}")
    check(f"{ds} major units", pmaj, f"{c['major']:,}")
    check(f"{ds} minor communities (1 < |C_i| < rho)", pmin, f"{c['minor']:,}")
    check(f"{ds} isolated vertices (|C_i| = 1, all of degree 0)", piso,
          f"{c['isolated']:,}" if c["isolated"] == c["singleton_degree0"] else "singletons with edges")
    check(f"{ds} T_pi covers every vertex", True, c["vertices"] == nv)
for ds in DS:
    check(f"{ds} T_E rows = 2|E|", True, gp[ds]["n_edges"] == 2 * g[ds]["n_edges_undirected"])
    check(f"{ds} major units = Table 4 row 5 Stage 3b units - 1 global model", True,
          all(r["n_units_stage3b"] - 1 == t2[ds]["major"] for r in pipe if r["dataset"] == ds and row_of(r) == 5))
    check(f"{ds} Phase 2 communities = major + minor + isolated of T_pi", True,
          p2s[ds]["communities"] == t2[ds]["communities"])
check("ogbn-papers100M major units = its Stage 3b units - 1", True, all(r["n_units_stage3b"] - 1 == t2["ogbn-papers100M"]["major"] for r in pt))
check("text: |V| / |E| of ogbn-products, ogbn-papers100M", "2.45M, 61.9M / 111M, 1.6B",
      f"{gn['ogbn-products'][0] / 1e6:.2f}M, {gn['ogbn-products'][1] / 1e6:.1f}M / "
      f"{gn['ogbn-papers100M'][0] / 1e6:.0f}M, {gn['ogbn-papers100M'][1] / 1e9:.1f}B")
check("text: ogbn-papers100M classes", "172", f"{gn['ogbn-papers100M'][2]}")
hs0 = load(H, "halo_storage_read.jsonl")
ha0 = load(H, "halo_auc.jsonl")
check("link prediction: held-out test edges per graph", "50,000", ",".join(sorted({f"{r['n_pos']:,}" for r in ha0})))
lk = [v for r in hs0 for k, v in r["leakage"].items() if k != "held_out_pairs"]
check("held-out pairs found in any stored table", "none of the 100,000", f"{sum(lk) or 'none'} of the {hs0[0]['leakage']['held_out_pairs']:,}")
tr = {json.dumps(r["train"], sort_keys=True) for r in base if r["baseline"] == "full_graph_sage"} | \
     {json.dumps(r["train"], sort_keys=True) for r in pipe}
cfg = [json.loads(t) for t in tr]
check("model: layers, hidden, dropout, lr, weight decay, epochs (every Table 4 run)", "2, 256, 0.5, 0.01, 0.0005, 100",
      ";".join(sorted({f"{c['num_layers']}, {c['hidden_dim']}, {c['dropout']}, {c['lr']}, {c['weight_decay']}, {c['epochs']}" for c in cfg})))
check("seeds of every Table 4 cell", "0, 1, 2", ";".join(sorted({",".join(str(r["seed"]) for r in pipe if r["dataset"] == d and row_of(r) == k)
                                                             .replace(",", ", ") for d in DS for k in (3, 4, 5)})))
check("S3 cost model: ms per GET, MB/s", "20, 80", ",".join(sorted({r["emu"] for v in reads.values() for r in v})).replace(",", ", "))
check("readers for every row but 4 and 5", "20", ",".join(sorted({str(r["procs"]) for (d, l), v in reads.items() if l not in ("zorder", "liquid") for r in v})))
check("EMR: cores per worker; workers per node", "1; 4",
      f"{','.join(sorted({str(r['spark_executor_cores']) for v in et.values() for r in v}))}; "
      f"{','.join(sorted({str(wk // n) for wk, n in ((4, 1), (8, 2), (16, 4), (32, 8)) if ('5', wk) in et}))}")

# ---------------------------------------------------------------- 4.2 Table 3
section("4.2 Table 3 (ogbn-products in full; ogbn-arxiv and Reddit read time)")
paper_products = {  # layout: write, files (<1 MB), read GB (amplification), read s
    "join": ("12.6 ± 0.4", "400 (244)", "637.3 (291x)", "318.5 ± 4.7"),
    "mv": ("20.1 ± 0.5", "400 (43)", "7.75 (3.5x)", "22.6 ± 0.9"),
    "hive": ("546.2 ± 20.3", "58,707 (58,124)", "2.40 (1.1x)", "298.5 ± 0.2"),
    "zorder": ("144.9 ± 3.6", "2 (0)", "1,366 (624x)", "~6,777"),
    "liquid": ("146.1 ± 3.5", "2 (0)", "1,369 (626x)", "~6,801"),
    "merged": ("40.1 ± 0.6", "1,268 (684)", "2.42 (1.1x)", "8.2 ± 0.1"),
    "merged_rg": ("47.0 ± 3.0", "1,268 (684)", "2.36 (1.1x)", "8.1 ± 0.1"),
    "merged_blk": ("35.4 ± 1.0", "1,268 (684)", "2.28 (1.0x)", "8.1 ± 0.0"),
}
for lay, (pw, pf, pg, pr) in paper_products.items():
    ds = "ogbn-products"
    c, rr = csvs[(ds, lay)], reads[(ds, lay)]
    k = rr[0].get("bin_sample", 1)       # Z-order / Liquid: every 10th bin read, time and bytes scaled by 10
    sto = w[(ds, lay)]["storage"]
    gb = st.mean(r["bytes"] for r in rr) * k / 1e9
    amp = float(c["amplification"])
    gbs = f"{gb:,.0f}" if gb > 100 and k > 1 else (f"{gb:.1f}" if gb > 100 else f"{gb:.2f}")
    check(f"products {lay} write (s)", pw, ms(w[(ds, lay)]["write_s"]))
    check(f"products {lay} files (<1 MB)", pf,
          f"{sum(s['files'] for s in sto.values()):,} ({sum(s['files_lt_1mb'] for s in sto.values()):,})")
    check(f"products {lay} read GB (ampl.)", pg, f"{gbs} ({amp:.0f}x)" if amp > 10 else f"{gbs} ({amp:.1f}x)")
    rs = [r["wall_s"] * k for r in rr]
    check(f"products {lay} read (s)", pr, f"~{st.mean(rs):,.0f}" if k > 1 else ms(rs))
for ds, vals in (("ogbn-arxiv", ("10.2 ± 0.3", "7.9 ± 0.3", "8.2 ± 0.0", "56.2 ± 0.1", "56.4 ± 0.2", "0.9 ± 0.0",
                                 "0.9 ± 0.0", "1.0 ± 0.0")),
                 ("reddit", ("38.7 ± 5.1", "9.8 ± 0.3", "6.0 ± 0.0", "370.1 ± 0.6", "370.7 ± 0.8", "6.3 ± 0.1",
                             "6.7 ± 0.3", "7.1 ± 0.4"))):
    for lay, p in zip(paper_products, vals):
        check(f"{ds} {lay} read (s)", p, ms([r["wall_s"] for r in reads[(ds, lay)]]))
check("products rows 4-5: 3 readers on every tenth work item, x 10 (the estimates)", "3, 10",
      f"{','.join(sorted({str(r['procs']) for l in ('zorder', 'liquid') for r in reads[('ogbn-products', l)]}))}, "
      f"{','.join(sorted({str(r['bin_sample']) for l in ('zorder', 'liquid') for r in reads[('ogbn-products', l)]}))}")
check("every row of Table 3 returns the same rows on each graph (check_md5)", True,
      all(len({r["check_md5"] for (d, l), v in reads.items() if d == ds for r in v if r.get("bin_sample", 1) == 1}) == 1
          for ds in DS))
# row 8a: unit order without the floor (written 3 times on ogbn-products, one session each)
r8a = {}
for r in load(A, "read_coalesce_8a.jsonl"):
    r8a.setdefault(r["dataset"], []).append(r)
c8a = {r["dataset"]: r for r in rows(A, "summary_row8a.csv") if r["layout"] == "merged_blk"}
w8a = [r for r in load(A, "write_8a_x3.jsonl") if r["kind"] == "layout"]
assert len(w8a) == 3 and all(r["dataset"] == "ogbn-products" and r["layout"] == "merged_blk" for r in w8a)
check("row 8a products write (s)", "39.9 ± 0.5", ms([x for r in w8a for x in r["write_s"]]))
check("row 8a products files (<1 MB), every write", "1,268 (622)",
      ",".join(sorted({f"{sum(s['files'] for s in r['storage'].values()):,} ({sum(s['files_lt_1mb'] for s in r['storage'].values()):,})" for r in w8a})))
check("row 8a products read GB (ampl.)", "2.42 (1.1x)",
      f"{st.mean(r['bytes'] for r in r8a['ogbn-products']) / 1e9:.2f} ({float(c8a['ogbn-products']['amplification']):.1f}x)")
for ds, p in (("ogbn-products", "8.4 ± 0.1"), ("ogbn-arxiv", "0.9 ± 0.1"), ("reddit", "6.8 ± 0.4")):
    check(f"row 8a {ds} read (s)", p, ms([r["wall_s"] for r in r8a[ds]]))
check("row 8a: same rows as rows 1-8 (check_md5)", True,
      all({r["check_md5"] for r in r8a[d]} == {csvs[(d, "merged_blk")]["check_md5"]} for d in DS))
# rows 3b-5b
lw = {(r["dataset"], r["layout"]): r for r in load(L, "write.jsonl") if r["kind"] == "layout"}
lr = {}
for r in load(L, "read_full20.jsonl"):
    lr.setdefault((r["dataset"], r["layout"]), []).append(r)
need = float(c8b["bytes_gb"]) / float(c8b["amplification"])   # GB the work items need, the same rows in every layout
paper_new = {"hive_coarse": ("27.1 ± 1.2", "1,268 (722)", "17.29 (7.9x)", "51.3 ± 0.3"),
             "zorder_2mb": ("194.0 ± 6.5", "2 (0)", "147.2 (67x)", "161.6 ± 0.3"),
             "liquid_2mb": ("187.4 ± 2.8", "2 (0)", "160.1 (73x)", "174.0 ± 0.1")}
for lay, (pw, pf, pg, pr) in paper_new.items():
    rr, lwr = lr[("ogbn-products", lay)], lw[("ogbn-products", lay)]
    sto = lwr["storage"]
    assert len(rr) == 3 and len(lwr["write_s"]) == 3
    gb = st.mean(r["bytes"] for r in rr) / 1e9
    check(f"products {lay} write (s)", pw, ms(lwr["write_s"]))
    check(f"products {lay} files (<1 MB)", pf,
          f"{sum(s['files'] for s in sto.values()):,} ({sum(s['files_lt_1mb'] for s in sto.values()):,})")
    check(f"products {lay} read GB (ampl.)", pg, f"{gb:.1f} ({gb / need:.0f}x)" if gb > 100 else f"{gb:.2f} ({gb / need:.1f}x)")
    check(f"products {lay} read (s)", pr, ms([r["wall_s"] for r in rr]))
for ds, vals in {"ogbn-arxiv": ("4.9 ± 0.1", "3.8 ± 0.1", "3.8 ± 0.0"), "reddit": ("7.2 ± 0.4", "12.6 ± 0.5", "12.1 ± 0.0")}.items():
    for lay, p in zip(paper_new, vals):
        check(f"{ds} {lay} read (s)", p, ms([r["wall_s"] for r in lr[(ds, lay)]]))
for ds in DS:
    for lay in paper_new:
        rr = lr[(ds, lay)]
        check(f"{ds} {lay}: 20 readers, every work item, same rows as rows 1-8", True,
              {r["procs"] for r in rr} == {20} and {r.get("bin_sample", 1) for r in rr} == {1}
              and {r["check_md5"] for r in rr} == {csvs[(ds, "merged_blk")]["check_md5"]})
rg = {(r["dir"].rstrip("/").split("/")[-1], r["layout"], r["table"]): r for r in load(L, "rg_sizes.jsonl")}
check("rows 4b-5b have ~2 MB row groups (all graphs)", True,
      all(1.5 <= r["compressed_mb_per_rg"]["median"] <= 2.5 for (d, l, _), r in rg.items() if l in ("zorder_2mb", "liquid_2mb")))
nb = {}
for ds, b in (("ogbn-products", 634), ("ogbn-arxiv", 61), ("reddit", 64)):
    nb[ds] = sum(s["files"] for s in w[(ds, "merged_blk")]["storage"].values()) // 2
    check(f"row 3b {ds}: unit id mod B, B = the directories of row 8b", b, nb[ds])
    check(f"row 3b {ds}: one row group per file, B files per table", True,
          all(r["files"] == r["row_groups"] == b for (d, l, _), r in rg.items() if l == "hive_coarse" and d == ds))

section("4.2 text")
check("join: amplification, GB read, GB needed", "291x, 637.3, 2.2",
      f"{float(csvs[('ogbn-products', 'join')]['amplification']):.0f}x, {float(csvs[('ogbn-products', 'join')]['bytes_gb']):.1f}, {need:.1f}")
check("join slower than LakeGRL (row 8b)", "39x", f"{m('ogbn-products', 'join') / m('ogbn-products', 'merged_blk'):.0f}x")
check("default MV amplification", "3.5x", f"{float(csvs[('ogbn-products', 'mv')]['amplification']):.1f}x")
check("partitionBy: amplification, files, under 1 MB, GETs, read (s)", "1.1x, 58,707, 58,124, 117,454, 298.5",
      f"{float(csvs[('ogbn-products', 'hive')]['amplification']):.1f}x, "
      f"{sum(s['files'] for s in w[('ogbn-products', 'hive')]['storage'].values()):,}, "
      f"{sum(s['files_lt_1mb'] for s in w[('ogbn-products', 'hive')]['storage'].values()):,}, "
      f"{reads[('ogbn-products', 'hive')][0]['gets']:,}, {m('ogbn-products', 'hive'):.1f}")
lm = lambda ds, lay: st.mean(r["wall_s"] for r in lr[(ds, lay)])  # noqa: E731
check("row 3b amplification, read (s)", "7.9x, 51.3", f"{st.mean(r['bytes'] for r in lr[('ogbn-products', 'hive_coarse')]) / 1e9 / need:.1f}x, "
      f"{lm('ogbn-products', 'hive_coarse'):.1f}")
amp_b = [st.mean(r["bytes"] for r in lr[("ogbn-products", l)]) / 1e9 / need for l in ("zorder_2mb", "liquid_2mb")]
check("rows 4b-5b: up to x amplification, over y s", "73x, 160",
      f"{max(amp_b):.0f}x, {math.floor(min(lm('ogbn-products', l) for l in ('zorder_2mb', 'liquid_2mb')) / 10) * 10}")
check("bucket merging: files 58,707 -> 1,268, read 298.5 -> 8.2 s, amplification", "58,707 -> 1,268, 298.5 -> 8.2, 1.1x",
      f"{sum(s['files'] for s in w[('ogbn-products', 'hive')]['storage'].values()):,} -> "
      f"{sum(s['files'] for s in w[('ogbn-products', 'merged')]['storage'].values()):,}, "
      f"{m('ogbn-products', 'hive'):.1f} -> {m('ogbn-products', 'merged'):.1f}, {float(csvs[('ogbn-products', 'merged')]['amplification']):.1f}x")
check("rows 7-8: amplification, GB read (row 8b)", "1.0x, 2.28", f"{float(c8b['amplification']):.1f}x, {float(c8b['bytes_gb']):.2f}")
rrb = {r["layout"]: r for r in rows(A, "summary_products_roundrobin.csv")}
check("round-robin order instead of the coalesced schedule: GB downloaded (amplification), rows 6-8b", "27 to 28 (12x)",
      f"{min(float(rrb[l]['bytes_gb']) for l in ('merged', 'merged_rg', 'merged_blk')):.1f} to "
      f"{max(float(rrb[l]['bytes_gb']) for l in ('merged', 'merged_rg', 'merged_blk')):.1f} "
      f"({min(float(rrb[l]['amplification']) for l in ('merged', 'merged_rg', 'merged_blk')):.1f}x to "
      f"{max(float(rrb[l]['amplification']) for l in ('merged', 'merged_rg', 'merged_blk')):.1f}x)")
check("coalesced schedule: read window (s)", "8.1", f"{m('ogbn-products', 'merged_blk'):.1f}")
ww = lambda lay: st.mean(w[("ogbn-products", lay)]["write_s"])  # noqa: E731
check("2 MB floor: Phase 2 write faster than row 7, row 8b write (s)", "25%, 35.4",
      f"{(1 - ww('merged_blk') / ww('merged_rg')) * 100:.0f}%, {ww('merged_blk'):.1f}")

# ---------------------------------------------------------------- 4.3 Table 4
section("4.3 Table 4 accuracy (%) (rows 1-2 do not use Phase 1)")
paper_acc = {1: ("64.02 ± 0.25", "95.15 ± 0.08", "73.17 ± 0.14"), 2: ("64.34 ± 0.66", "94.85 ± 0.18", "70.75 ± 0.09"),
             3: ("68.09 ± 0.14", "94.57 ± 0.02", "75.33 ± 0.02"), 4: ("65.14 ± 0.07", "91.42 ± 0.07", "68.89 ± 0.15"),
             5: ("68.22 ± 0.15", "94.71 ± 0.04", "76.20 ± 0.13")}
for row, vals in paper_acc.items():
    for ds, p in zip(DS, vals):
        assert len(acc[(ds, row)]) == 3
        check(f"row {row} {ds}", p, ms(acc[(ds, row)], 2))

section("4.3 Table 4 ogbn-products cost")
ds = "ogbn-products"
rf, ru = {}, {}
for r in load(B, "read_full.jsonl"):
    rf.setdefault((r["dataset"], r["row"]), []).append(r["wall_s"])
for r in load(B, "read_units.jsonl"):
    ru.setdefault((r["dataset"], r["row"]), []).append(r["wall_s"])
bt = {}
for r in base:
    if r["dataset"] == ds:
        bt.setdefault(r["baseline"], []).append(r)
wall = {}
for r in pipe:
    if r["dataset"] == ds:
        wall.setdefault(row_of(r), []).append(next(v for k, v in r["phase_seconds"].items() if k.startswith("('phase3")))
check("rows 1-2 read (s)", "2.3 ± 0.1", ms(rf[(ds, "1-2")]))
check("row 3 read (s)", "8.3 ± 0.2", ms(ru[(ds, "3")]))
check("row 4 read (s)", "12.2 ± 0.3 + 0.6 ± 0.0", f"{ms(ru[(ds, '4')])} + {ms(rf[(ds, '4 global')])}")
check("row 5 read (s)", "8.4 ± 0.3 + 0.5 ± 0.0", f"{ms(ru[(ds, '5')])} + {ms(rf[(ds, '5 global')])}")
check("row 1 train (s)", "114.3 ± 1.9", ms([r["train_seconds"] for r in bt["full_graph_sage"]]))
check("row 2 train (s)", "1,453.0 ± 6.1", f"{st.mean(r['train_seconds'] for r in bt['cluster_gcn']):,.1f} ± {st.stdev(r['train_seconds'] for r in bt['cluster_gcn']):.1f}")
check("row 2 METIS (s)", "265.7", f"{bt['cluster_gcn'][0]['partition_seconds']:.1f}")
for row, p in ((3, "240.4 ± 0.8"), (4, "272.0 ± 1.2"), (5, "297.4 ± 0.0")):
    check(f"row {row} train = Phase 3 wall (s)", p, ms(wall[row]))
for row, p in zip(range(1, 6), ("20.9 ± 0.0", "14.2 ± 0.0", "3.1 ± 0.0", "3.9 ± 0.0", "4.7 ± 0.0")):
    v = [x / 1000 for x in gpu[row]]
    check(f"row {row} peak GPU (GB, over seeds)", p, ms(v) if len(v) > 1 else f"{v[0]:.1f} (one measurement)")

section("4.3 text")
check("row 5 - row 1 (arxiv, products), row 1 - row 5 (Reddit)", "4.2, 3.0, 0.4",
      f"{mean('ogbn-arxiv', 5) - mean('ogbn-arxiv', 1):.1f}, {mean('ogbn-products', 5) - mean('ogbn-products', 1):.1f}, "
      f"{mean('reddit', 1) - mean('reddit', 5):.1f}")
b5 = {}
for r in load(B, "full_sage_500_epochs.jsonl"):
    assert r["train"]["epochs"] == 500
    b5.setdefault(r["dataset"], []).append(r["test_acc"] * 100)
for ds_, p in zip(DS, ("67.63 ± 0.17", "95.56 ± 0.06", "74.61 ± 0.15")):
    check(f"footnote: 500 epochs {ds_}", p, ms(b5[ds_], 2))
check("footnote: LakeGRL ahead (arxiv, products) and behind (Reddit) of 500-epoch training", "0.9 and 1.3, 0.9",
      f"{mean('ogbn-arxiv', 5) - st.mean(b5['ogbn-arxiv']):.1f} and {mean('ogbn-products', 5) - st.mean(b5['ogbn-products']):.1f}, "
      f"{st.mean(b5['reddit']) - mean('reddit', 5):.1f}")
one = {r["label"]: r["peak_gpu_mb"] for r in load(B, "one_worker", "peak.jsonl")}
check("peak GPU: full graph, 8 workers, 1 worker (GB, products)", "20.9, 4.7, 1.6",
      f"{st.mean(gpu[1]) / 1000:.1f}, {max(gpu[5]) / 1000:.1f}, {one['ogbn-products row5 seed0'] / 1000:.1f}")
check("less GPU memory: 8 workers, 1 worker", "4.5x, 13x",
      f"{st.mean(gpu[1]) / max(gpu[5]):.1f}x, {st.mean(gpu[1]) / one['ogbn-products row5 seed0']:.0f}x")
check("row 2 below row 1 on Reddit and products", True, all(mean(d, 2) < mean(d, 1) for d in ("reddit", "ogbn-products")))
check("row 5 - row 4 (arxiv, Reddit, products)", "3.1, 3.3, 7.3", ", ".join(f"{mean(d, 5) - mean(d, 4):.1f}" for d in DS))
check("row 5 - row 3 (macro-graph)", "0.1 to 0.9", f"{min(mean(d, 5) - mean(d, 3) for d in DS):.1f} to {max(mean(d, 5) - mean(d, 3) for d in DS):.1f}")
check("cost: full-graph train (s), peak GPU about (GB)", "114, 20",
      f"{st.mean(r['train_seconds'] for r in bt['full_graph_sage']):.0f}, {round(st.mean(gpu[1]) / 1000, -1):.0f}")
check("cost: Cluster-GCN train + METIS (s)", "1,453 + 266",
      f"{st.mean(r['train_seconds'] for r in bt['cluster_gcn']):,.0f} + {bt['cluster_gcn'][0]['partition_seconds']:.0f}")
check("cost: units read, units (s); macro-graph, map and plan (s); Stage 3 (s); peak GPU (GB); per worker about (GB)",
      "634, 8.4; 0.5; 297.4; 4.7; 0.6",
      f"{gp['ogbn-products']['n_units_stage3b']}, {st.mean(ru[(ds, '5')]):.1f}; {st.mean(rf[(ds, '5 global')]):.1f}; "
      f"{st.mean(wall[5]):.1f}; {max(gpu[5]) / 1000:.1f}; {max(gpu[5]) / 8 / 1000:.1f}")
check("workers at once (rows 3-5)", "8", ",".join(sorted({str(r["spark_executors"] * r["spark_executor_cores"]) for r in pipe})))
nk = {r["dataset"]: r for r in load(P1, "pipeline.jsonl") if r["seed"] == 0}   # the run whose T_pi every run reuses
check("the reused T_pi: its communities = those of every Table 3-4 run", True,
      all(nk[d]["n_communities_phase1"] == p2s[d]["communities"] == gp[d]["n_communities_phase1"] for d in DS))
check("Phase 1 (ParallelLeiden) on ogbn-products (s), faster than METIS", "~100, 2.6x",
      f"{ph(nk['ogbn-products'], 'phase1'):.1f}, {bt['cluster_gcn'][0]['partition_seconds'] / ph(nk['ogbn-products'], 'phase1'):.1f}x")

# ---------------------------------------------------------------- Figure 2 and 4.4 text
section("Figure 2 (ogbn-products): x = mean load of the method + mean training time at each epoch budget, y = mean test acc")
EP = (1, 5, 10, 20, 40, 60, 100)
fr = [r for r in load(CV, "full.jsonl") if r["dataset"] == "ogbn-products" and r["baseline"] == "full_graph_sage"]
lr_ = [r for r in load(CV, "pipeline.jsonl") if r["dataset"] == "ogbn-products" and r["model"] == "sage"]
check("runs: 3 seeds at every plotted epoch budget, both methods", True,
      all(sum(r["train"]["epochs"] == e for r in fr) == 3 == sum(r["epochs"] == e for r in lr_) for e in EP))
fl, ll = st.mean(r["load_seconds"] for r in fr), st.mean(r["stage3b_read_s"] for r in lr_)
fx = {e: fl + st.mean(r["train_seconds"] for r in fr if r["train"]["epochs"] == e) for e in EP}
fy = {e: st.mean(100 * r["test_acc"] for r in fr if r["train"]["epochs"] == e) for e in EP}
lx = {e: ll + st.mean(ph(r, "phase3b") - r["stage3b_read_s"] for r in lr_ if r["epochs"] == e) for e in EP}
ly = {e: st.mean(100 * r["stage3b_node_acc"] for r in lr_ if r["epochs"] == e) for e in EP}
check("full-graph points", "(27.7, 26.94)(32.9, 37.10)(39.5, 54.49)(53.0, 62.35)(79.7, 70.35)(106.6, 72.03)(139.6, 73.17)",
      "".join(f"({fx[e]:.1f}, {fy[e]:.2f})" for e in EP))
check("LakeGRL points", "(100.6, 69.41)(101.3, 73.44)(108.3, 74.76)(121.3, 75.82)(164.9, 76.23)(222.1, 76.35)(305.1, 76.21)",
      "".join(f"({lx[e]:.1f}, {ly[e]:.2f})" for e in EP))
check("load bands (s): full graph, LakeGRL", "25.5, 51.3", f"{fl:.1f}, {ll:.1f}")
check("labels: load (s), final accuracy (%)", "25, 51; 73.2, 76.2", f"{fl:.0f}, {ll:.0f}; {fy[100]:.1f}, {ly[100]:.1f}")
first = next(e for e in EP if ly[e] >= fy[100])
check("LakeGRL reaches the full graph's final accuracy at (s), sooner by", "101.3 vs 139.6, 1.4x",
      f"{lx[first]:.1f} vs {fx[100]:.1f}, {fx[100] / lx[first]:.1f}x")
check("text: LakeGRL 100 epochs (s); full graph 100 epochs (s) = load + train", "305; 140 = 25 + 114",
      f"{lx[100]:.0f}; {fx[100]:.0f} = {fl:.0f} + {fx[100] - fl:.0f}")
check("text: LakeGRL load (s), reaches the full graph's 73.2% in (s), sooner by", "51, 100, 1.4x",
      f"{ll:.0f}, {lx[first]:.0f}, {fx[100] / lx[first]:.1f}x")
check("text: LakeGRL final accuracy", "76.2%", f"{ly[100]:.1f}%")

# ---------------------------------------------------------------- 4.5 Table 5 halo
section("4.5 Table 5 halo sub-table (M0 = full graph, scored on the cross links of the same units)")
hs = {(r["dataset"], r["halo"]): r for r in hs0}
ha = {}
for r in ha0:
    ha.setdefault((r["dataset"], "capped" if r["halo_rows"] < r["subgraph_rows"] / 2 else "uncapped"), []).append(r)
paper_halo = {("reddit-lp", "uncapped"): ("2.42M", "6.40", "9.7", "0.938", "0.814"),
              ("reddit-lp", "capped"): ("0.23M", "1.12", "4.6", "0.825", "0.743"),
              ("ogbn-products-lp", "uncapped"): ("9.53M", "4.83", "14.2", "0.952", "0.872"),
              ("ogbn-products-lp", "capped"): ("2.35M", "1.93", "10.2", "0.903", "0.823")}
for key, (pr, pg, pt_, pa, pm) in paper_halo.items():
    s, a = hs[key], ha[key]
    assert len(a) == 3 and s["halo_rows"] == a[0]["halo_rows"]
    check(f"{key} halo rows", pr, f"{s['halo_rows'] / 1e6:.2f}M")
    check(f"{key} stored GB", pg, f"{s['bytes_stored'] / 1e9:.2f}")
    check(f"{key} read (s)", pt_, f"{s['read_wall_s']:.1f}")
    check(f"{key} cross AUC random", pa, f"{st.mean(r['auc_global_cross'] for r in a):.3f}")
    check(f"{key} cross AUC same-unit", pm, f"{st.mean(r['auc_matched_cross'] for r in a):.3f}")
m0 = {}
for r in load(M0, "m0.jsonl"):
    m0.setdefault(r["dataset"], []).append(r)
for d, (pa, pm) in (("reddit-lp", ("0.927", "0.725")), ("ogbn-products-lp", ("0.976", "0.761"))):
    a, ref = m0[d], ha[(d, "uncapped")][0]
    assert sorted(r["seed"] for r in a) == [0, 1, 2] and all(r["method"] == "M0" for r in a)
    check(f"{d} full graph (M0) cross AUC random", pa, f"{st.mean(r['auc_global_cross'] for r in a):.3f}")
    check(f"{d} full graph (M0) cross AUC same-unit", pm, f"{st.mean(r['auc_matched_cross'] for r in a):.3f}")
    check(f"{d} M0: same test links and settings as the halo rows", True,
          all(r["n_pos"] == ref["n_pos"] and r["n_cross"] == ref["n_cross"] and r["cfg"] == ref["cfg"] for r in a))
    check(f"{d} M0 same-unit AUC below both halo rows", True,
          all(st.mean(r["auc_matched_cross"] for r in a) < st.mean(r["auc_matched_cross"] for r in ha[(d, h)]) for h in ("uncapped", "capped")))

section("4.5 text")
check("cross links share of test links", "29 to 43%",
      f"{min(a[0]['n_cross'] / a[0]['n_pos'] for a in ha.values()) * 100:.0f} to {max(a[0]['n_cross'] / a[0]['n_pos'] for a in ha.values()) * 100:.0f}%")
check("Reddit uncapped halo rows / vertices", "10", f"{hs[('reddit-lp', 'uncapped')]['halo_rows'] / g['reddit']['n_nodes']:.0f}")
for d, p in (("reddit-lp", "5.7x storage, 2.1x read"), ("ogbn-products-lp", "2.5x storage")):
    u, c = hs[(d, "uncapped")], hs[(d, "capped")]
    check(f"{d} cap saves", p, f"{u['bytes_stored'] / c['bytes_stored']:.1f}x storage" +
          (f", {u['read_wall_s'] / c['read_wall_s']:.1f}x read" if d == "reddit-lp" else ""))
for d, p in (("reddit-lp", "0.07 to 0.11"), ("ogbn-products-lp", "about 0.05")):
    u, c = ha[(d, "uncapped")], ha[(d, "capped")]
    loss = [st.mean(r[k] for r in u) - st.mean(r[k] for r in c) for k in ("auc_global_cross", "auc_matched_cross")]
    check(f"{d} cross AUC loss from the cap", p, f"{min(loss):.2f} to {max(loss):.2f}" if d == "reddit-lp"
          else (f"about {min(loss):.2f}" if f"{min(loss):.2f}" == f"{max(loss):.2f}" else f"{min(loss):.2f} to {max(loss):.2f}"))
check("AUC std at most 0.01 (halo rows)", True,
      max(st.stdev(r[k] for r in a) for a in ha.values() for k in ("auc_global_cross", "auc_matched_cross")) <= 0.01)
check("M0 random (Reddit, products); same-unit (Reddit, products)", "0.927 and 0.976; 0.725 and 0.761",
      f"{st.mean(r['auc_global_cross'] for r in m0['reddit-lp']):.3f} and {st.mean(r['auc_global_cross'] for r in m0['ogbn-products-lp']):.3f}; "
      f"{st.mean(r['auc_matched_cross'] for r in m0['reddit-lp']):.3f} and {st.mean(r['auc_matched_cross'] for r in m0['ogbn-products-lp']):.3f}")

# ---------------------------------------------------------------- 4.5 Table 6 backbones
section("4.5 Table 6 backbones (LakeGRL: Stage 3b alone on the row 5 view; full graph: not rerun)")
fg_acc, fg_oom = {}, set()
for r in base:
    if r["baseline"] == "full_graph_sage":
        fg_acc.setdefault((r["dataset"], "sage"), []).append(r["test_acc"] * 100)
for mdl in ("gcn", "gatv2"):
    for r in load(BB, mdl, "baselines.jsonl"):
        if r.get("oom"):
            fg_oom.add((r["dataset"], mdl))
        else:
            fg_acc.setdefault((r["dataset"], mdl), []).append(r["test_acc"] * 100)
fg_pk = {(l.split()[0], "sage"): v for l, v in pk.items() if l.endswith(" full")}
for mdl in ("gcn", "gatv2"):
    for r in load(BB, mdl, "peak.jsonl"):
        if r["label"].endswith(" full"):
            if r.get("gpu_full"):
                fg_oom.add((r["label"].split()[0], mdl))
            else:
                fg_pk[(r["label"].split()[0], mdl)] = r["peak_gpu_mb"]
paper_bb = {  # full-graph acc, full-graph GPU GB, LakeGRL acc, LakeGRL train s, LakeGRL GPU GB (means, as the table)
    ("ogbn-arxiv", "sage"): ("64.02", "1.7", "68.20", "33.5", "3.4"),
    ("ogbn-arxiv", "gcn"): ("64.79", "1.5", "68.12", "35.9", "3.2"),
    ("ogbn-arxiv", "gatv2"): ("OOM", "OOM", "68.67", "93.0", "15.6"),
    ("reddit", "sage"): ("95.15", "11.4", "94.71", "92.2", "6.1"),
    ("reddit", "gcn"): ("92.16", "10.6", "93.54", "86.1", "5.7"),
    ("reddit", "gatv2"): ("OOM", "OOM", "OOM", "--", "OOM"),
    ("ogbn-products", "sage"): ("73.17", "20.9", "76.21", "299.0", "4.7"),
    ("ogbn-products", "gcn"): ("68.20", "22.4", "75.92", "328.8", "4.1"),
    ("ogbn-products", "gatv2"): ("OOM", "OOM", "OOM", "--", "OOM"),
}
bbm = {}
for (d, mdl), (pfa, pfg, pla, pls, plg) in paper_bb.items():
    lp = [r for r in load(BB, mdl, "pipeline.jsonl") if r["dataset"] == d]
    lk_ = [r for r in load(BB, mdl, "peak.jsonl") if r["label"].startswith(f"{d} row5")]
    full = (d, mdl) in fg_oom
    check(f"{d} {mdl} full graph acc", pfa, "OOM" if full else f"{st.mean(fg_acc[(d, mdl)]):.2f}")
    check(f"{d} {mdl} full graph peak GPU (GB)", pfg, "OOM" if full else f"{fg_pk[(d, mdl)] / 1000:.1f}")
    if lp:
        assert len(lp) == 3 and all(r["stage3_only"] for r in lp)
        bbm[(d, mdl)] = st.mean(r["stage3b_node_acc"] * 100 for r in lp)
        check(f"{d} {mdl} LakeGRL acc", pla, f"{bbm[(d, mdl)]:.2f}")
        check(f"{d} {mdl} LakeGRL train = Stage 3 (s)", pls, f"{st.mean(ph(r, 'phase3b') for r in lp):.1f}")
        check(f"{d} {mdl} LakeGRL peak GPU (GB)", plg, f"{max(r['peak_gpu_mb'] for r in lk_) / 1000:.1f}")
    else:   # no pipeline record: the run filled the card and was stopped
        check(f"{d} {mdl} LakeGRL", f"{pla}, {plg}", "OOM, OOM" if lk_ and all(r.get("gpu_full") for r in lk_) else "no record")
check("Reddit GATv2 LakeGRL also OOM with one worker", "OOM",
      "OOM" if all(r.get("gpu_full") for r in load(BB, "gatv2_one_worker", "peak.jsonl")) else "fits")
check("text: GCN on products, LakeGRL - full graph (points), the two accuracies", "7.7 (75.92 vs 68.20)",
      f"{bbm[('ogbn-products', 'gcn')] - st.mean(fg_acc[('ogbn-products', 'gcn')]):.1f} "
      f"({bbm[('ogbn-products', 'gcn')]:.2f} vs {st.mean(fg_acc[('ogbn-products', 'gcn')]):.2f})")
check("text: GATv2 OOM for all three full-graph baselines", True, all((d, "gatv2") in fg_oom for d in DS))
check("text: LakeGRL GATv2 on arxiv: accuracy, peak GPU (GB)", "68.67, 15.6",
      f"{bbm[('ogbn-arxiv', 'gatv2')]:.2f}, {max(r['peak_gpu_mb'] for r in load(BB, 'gatv2', 'peak.jsonl') if r['label'].startswith('ogbn-arxiv row5')) / 1000:.1f}")

# ---------------------------------------------------------------- 4.6 Table 7 C_max
section("4.6 Table 7 C_max sweep on ogbn-products (10,000 = Table 4 row 5 view; Stage 3, GPU, acc = Table 6 GraphSAGE)")
sto9 = {r["tag"]: r for r in load(CM, "storage.jsonl")}
sage = [r for r in load(BB, "sage", "pipeline.jsonl") if r["dataset"] == "ogbn-products"]
sage_pk = [r["peak_gpu_mb"] for r in load(BB, "sage", "peak.jsonl") if r["label"].startswith("ogbn-products row5")]
paper_c = {5000: ("1,198", "2.14", "11.1 ± 0.3", "571.3 ± 2.8", "4.9", "75.49 ± 0.06"),
           10000: ("633", "2.16", "8.9 ± 0.3", "299.0 ± 0.5", "4.7", "76.21 ± 0.13"),
           20000: ("332", "2.18", "8.3 ± 0.1", "221.4 ± 3.8", "5.3", "76.11 ± 0.17"),
           40000: ("193", "2.19", "8.8 ± 0.2", "205.8 ± 0.8", "7.9", "76.71 ± 0.17")}
t9 = {}
for c, (pu, pgb, prd, pst, pgp, pac) in paper_c.items():
    if c == 10000:
        runs, peaks = sage, sage_pk
        units = {r["n_units_stage3b"] - 1 for r in pipe if r["dataset"] == "ogbn-products" and row_of(r) == 5}
        u_, g_ = ru[("ogbn-products", "5")], rf[("ogbn-products", "5 global")]
    else:
        runs = load(CM, f"c{c}", "pipeline.jsonl")
        peaks = [r["peak_gpu_mb"] for r in load(CM, f"c{c}", "peak.jsonl")]
        units = {r["n_units_stage3b"] - 1 for r in runs}
        u_ = [r["wall_s"] for r in load(CM, f"c{c}", "read_units.jsonl") if r["row"] == "5"]
        g_ = [r["wall_s"] for r in load(CM, f"c{c}", "read_full.jsonl") if r["row"] == "5 global"]
        assert all(r["max_nodes"] == c for r in runs)
    assert len(runs) == 3 and len(units) == 1 and len(u_) == len(g_) == 3
    t9[c] = dict(units=units.pop(), gb=sto9[f"nk_leiden_c{c}"]["mv_unit_bytes"] / 1e9, read=st.mean(u_) + st.mean(g_),
                 s3=st.mean(ph(r, "phase3b") for r in runs), gpu=max(peaks) / 1000,
                 acc=st.mean(r["stage3b_node_acc"] * 100 for r in runs))
    check(f"C_max {c:,} major units", pu, f"{t9[c]['units']:,}")
    check(f"C_max {c:,} stored MV_unit (GB)", pgb, f"{t9[c]['gb']:.2f}")
    check(f"C_max {c:,} cold read, units + macro-graph (s; +- of the unit reads)", prd, f"{t9[c]['read']:.1f} ± {st.stdev(u_):.1f}")
    check(f"C_max {c:,} Stage 3 (s)", pst, ms([ph(r, "phase3b") for r in runs]))
    check(f"C_max {c:,} peak GPU (GB)", pgp, f"{t9[c]['gpu']:.1f}")
    check(f"C_max {c:,} accuracy (%)", pac, ms([r["stage3b_node_acc"] * 100 for r in runs], 2))
lo, hi = t9[5000], t9[40000]
check("text: major units, Stage 3 (s), peak GPU (GB), 5,000 -> 40,000", "1,198 -> 193, 571.3 -> 205.8, 4.9 -> 7.9",
      f"{lo['units']:,} -> {hi['units']}, {lo['s3']:.1f} -> {hi['s3']:.1f}, {lo['gpu']:.1f} -> {hi['gpu']:.1f}")
check("text: view size, cold read (s) ranges", "2.14 to 2.19, 8.3 to 11.1",
      f"{min(v['gb'] for v in t9.values()):.2f} to {max(v['gb'] for v in t9.values()):.2f}, "
      f"{min(v['read'] for v in t9.values()):.1f} to {max(v['read'] for v in t9.values()):.1f}")
check("text: accuracy from / peak, dip at 20,000", "75.49 / 76.71, yes",
      f"{lo['acc']:.2f} / {max(v['acc'] for v in t9.values()):.2f}, {'yes' if t9[20000]['acc'] < t9[10000]['acc'] else 'no'}")

# ---------------------------------------------------------------- 4.7 EMR: reads on real S3
section("4.7 reads on real S3 (N = 4 core nodes, 16 readers, 3 cold runs)")
for lay in ("join", "mv", "hive", "merged_rg", "merged_blk"):
    v = ea[lay]
    assert len(v) == 3 and {r["procs"] for r in v} == {16}
    check(f"S3 {lay}: the rows of Table 3", c8b["check_md5"], ",".join(sorted({r["check_md5"] for r in v})))
check("S3: readers, runs", "16, 3", f"{','.join(sorted({str(r['procs']) for l in ('join', 'mv', 'hive', 'merged_blk') for r in ea[l]}))}, "
      f"{','.join(sorted({str(len(ea[l])) for l in ('join', 'mv', 'hive', 'merged_blk')}))}")
check("S3 read (s): row 8b; join; MV; Hive", "15.8; 245.7; 37.9; 641.3",
      f"{sm('merged_blk'):.1f}; {sm('join'):.1f}; {sm('mv'):.1f}; {sm('hive'):.1f}")
for lay, p in (("join", "15.5x"), ("mv", "2.4x"), ("hive", "40.6x")):
    check(f"S3: row 8b faster than {lay}", p, x(sm(lay), sm("merged_blk"), 1, 1))
lq = ea["liquid"]
check("S3 Liquid: readers, sample of the work items, estimated read over (s)", "3, 10%, 6,100",
      f"{','.join(sorted({str(r['procs']) for r in lq}))}, {100 // lq[0]['bin_sample']}%, "
      f"{math.floor(st.mean(r['wall_s'] for r in lq) * lq[0]['bin_sample'] / 100) * 100:,}")
check("S3 Liquid sample: the rows of Table 3's sample", ",".join(sorted({r["check_md5"] for r in reads[("ogbn-products", "liquid")]})),
      ",".join(sorted({r["check_md5"] for r in lq})))
check("Liquid reader memory, > 7 GB per reader", ">7", "no record (readers' memory not logged)")
cl, up_ = load(E2, "counts_local_nk.jsonl"), load(E2, "upload_check.jsonl")
check("uploaded inputs: counted locally / same files and sizes on S3", "22 / 22", f"{len(cl)} / {sum(r['ok'] for r in up_)}")

# ---------------------------------------------------------------- 4.7 Table 8, products and papers100M
section("4.7 Table 8: Phase 2, cold read, Stage 3b (10 epochs) on N core nodes, W = 4N")
paper_e = {4: ("489.0 ± 11.2", "54.7 ± 4.7", "687.7 ± 5.2"), 8: ("302.2 ± 4.9", "26.9 ± 2.8", "365.0 ± 1.4"),
           16: ("205.3 ± 1.4", "15.9 ± 1.6", "204.7 ± 0.4"), 32: ("169.0 ± 4.8", "7.4 ± 0.6", "139.4 ± 2.5")}
for wk, (pp2, prd, ps3) in paper_e.items():
    v, rr = et[("5", wk)], er[("5", wk)]
    assert len(p2(v)) == 3 and len(v) == 3 and len(rr) == 3
    check(f"products N={wk // 4} (W={wk}) Phase 2 (s)", pp2, ms(p2(v)))
    check(f"products N={wk // 4} (W={wk}) cold read (s)", prd, ms([r["wall_s"] for r in rr]))
    check(f"products N={wk // 4} (W={wk}) Stage 3b (s)", ps3, ms([ph(r, "phase3b") for r in v]))
    check(f"products N={wk // 4} accuracy at 10 epochs, every seed (%)", "74.61",
          ",".join(sorted({f"{st.mean(r['stage3b_node_acc'] * 100 for r in v):.2f}"})))
check("products: every seed's accuracy is the same at every N", True,
      len({tuple(sorted((r["seed"], r["stage3b_node_acc"]) for r in v)) for (row_, _), v in et.items() if row_ == "5"}) == 1)
lr5 = {(r["node_rows"], r["edge_rows"]) for r in load(B, "read_units.jsonl") if r["dataset"] == "ogbn-products" and r["row"] == "5"}
check("EMR's Phase 2 wrote the units of the local Table 4 row 5 (rows read)", True,
      all({(r["node_rows"], r["edge_rows"]) for r in v} == lr5 for (row_, _), v in er.items() if row_ == "5"))
pm_ = {n: (load(PM, n, "p100m_phase2.jsonl"), load(PM, n, "p100m_read.jsonl"), load(PM, n, "p100m_train.jsonl")) for n in ("N4", "N8")}
for n, (pp2, prd, ps3) in (("N4", ("5,230.7", "513.3 ± 9.6", "3,658.4 ± 7.0")), ("N8", ("2,759.5", "258.5 ± 4.0", "1,924.4 ± 24.8"))):
    a2, ar, at = pm_[n]
    wk = 16 if n == "N4" else 32
    assert len(a2) == 1 and len(ar) == 3 and len(at) == 3
    assert {r["spark_executors"] for r in a2 + ar + at} == {wk}
    check(f"papers100M {n} (W={wk}) Phase 2 (s, one run)", pp2, f"{ph(a2[0], 'phase2'):,.1f}")
    check(f"papers100M {n} (W={wk}) cold read (s)", prd, ms([r["wall_s"] for r in ar]))
    check(f"papers100M {n} (W={wk}) Stage 3b (s)", ps3, f"{st.mean(ph(r, 'phase3b') for r in at):,.1f} ± {st.stdev(ph(r, 'phase3b') for r in at):.1f}")
check("papers100M: the cold reads of N = 4 and 8 return the same rows (check_md5)", True,
      len({r["check_md5"] for n in ("N4", "N8") for r in pm_[n][1]}) == 1)

section("4.7 text: end-to-end scaling (ogbn-products)")
tot = {wk: sum(v) for wk, v in e2e.items()}
rt = {wk: sum(round(v, 1) for v in e2e[wk]) for wk in e2e}   # the sum of the table's rounded cells
check("1 -> 4 nodes: end-to-end (s)", "1,231.4 -> 425.9", (f"{tot[4]:,.1f} -> {tot[16]:.1f}", f"{rt[4]:,.1f} -> {rt[16]:.1f}"))
check("1 -> 4 nodes: end-to-end speedup", "2.89x", x(tot[4], tot[16], 1, 1, 2))
for i, (what, p) in enumerate((("Phase 2", "2.38x"), ("cold read", "3.44x"), ("training", "3.36x"))):
    check(f"1 -> 4 nodes: {what} speedup", p, x(e2e[4][i], e2e[16][i], 1, 1, 2))
check("1 -> 4 nodes: training, % of linear", "84%", f"{e2e[4][2] / e2e[16][2] / 4 * 100:.0f}%")
check("8 nodes: end-to-end (s), Phase 2 (s), read (s), train (s)", "315.8, 169.0, 7.4, 139.4",
      (f"{tot[32]:.1f}, {e2e[32][0]:.1f}, {e2e[32][1]:.1f}, {e2e[32][2]:.1f}", f"{rt[32]:.1f}, {e2e[32][0]:.1f}, {e2e[32][1]:.1f}, {e2e[32][2]:.1f}"))
check("1 -> 8 nodes: end-to-end speedup", "3.90x", x(tot[4], tot[32], 1, 1, 2))
check("1 -> 8 nodes: read speedup", "7.39x", x(e2e[4][1], e2e[32][1], 1, 1, 2))
check("1 -> 8 nodes: training speedup", "4.93x", x(e2e[4][2], e2e[32][2], 1, 1, 2))
check("1 -> 8 nodes: training, % of linear", "62%", f"{e2e[4][2] / e2e[32][2] / 8 * 100:.0f}%")
old4 = [ph(r, "phase3b") for r in load(W, "expA_and_W_sweep", "expB_train.jsonl") if row_of(r) == 5 and r["spark_executors"] == 4]
old1 = [ph(r, "phase3b") for r in load(W, "node_scaling", "nodes_train.jsonl") if row_of(r) == 5 and r["spark_executors"] == 4]
check("one node vs the same 4 workers on 4 nodes: training slower by (EARLIER partition, leidenalg; one run on 4 nodes)",
      "6%", f"{(st.mean(old1) / st.mean(old4) - 1) * 100:.0f}%")

section("4.7 text: ogbn-papers100M")
pn = {n: (ph(pm_[n][0][0], "phase2"), st.mean(r["wall_s"] for r in pm_[n][1]), st.mean(ph(r, "phase3b") for r in pm_[n][2])) for n in pm_}
check("more edges than ogbn-products", "26.1x", f"{gn['ogbn-papers100M'][1] / gn['ogbn-products'][1]:.1f}x")
check("Phase 2 on 4 nodes (s)", "5,230.7", f"{pn['N4'][0]:,.1f}")
check("Phase 2 on 4 nodes, x ogbn-products on 4 nodes", "25.5x", x(pn["N4"][0], e2e[16][0], 1, 1))
scans = [open(path(PM, n, f)).read() for n, f in (("N4", "p100m_container_scan.txt"), ("N4", "p100m_p3_container_scan.txt"),
                                                  ("N8", "p100m_n8_container_scan.txt"))]
check("no out-of-memory failure on the 4 GB workers (YARN container logs of every run)", True,
      all(": 0" in s and "Lost executor" in s for s in scans))
check("8 nodes: Phase 2, read, Stage 3b (s)", "2,759.5, 258.5, 1,924.4", f"{pn['N8'][0]:,.1f}, {pn['N8'][1]:.1f}, {pn['N8'][2]:,.1f}")
for i, (what, p) in enumerate((("Phase 2", "1.90x"), ("cold read", "1.99x"), ("Stage 3b", "1.90x"))):
    check(f"4 -> 8 nodes: {what} speedup", p, x(pn["N4"][i], pn["N8"][i], 1, 1, 2))
check("macro-graph cap (super-nodes per unit)", "1,000", ",".join(sorted({f"{r['macro_cap']:,}" for n in pm_ for r in pm_[n][2]})))
chk = load(PM, "s3b_check.jsonl")[0]
check("ogbn-products super-nodes (= major units), below the cap: same units and accuracy with the cap", "633, identical",
      f"{t2['ogbn-products']['major']}, {'identical' if chk['identical'] and chk['macro_cap_b'] == 1000 else 'differs'}")
check("papers100M accuracy at both sizes (%)", "55.11 ± 0.04",
      ",".join(sorted({ms([r["stage3b_node_acc"] * 100 for r in pm_[n][2]], 2) for n in pm_})))
lb = {r["dataset"]: r for r in load(PM, "label_breakdown.jsonl")}
check("median training labels per unit (units with training labels): papers100M, products", "7, 297",
      f"{lb['ogbn-papers100M']['train_labels_per_labelled_unit_median']:.0f}, {lb['ogbn-products']['train_labels_per_labelled_unit_median']:.0f}")
print(f"     (over all major units, with or without training labels: {lb['ogbn-papers100M']['train_labels_per_major_unit_median']:.0f}, "
      f"{lb['ogbn-products']['train_labels_per_major_unit_median']:.0f}; units without training labels: "
      f"{lb['ogbn-papers100M']['units_without_train_labels']:,} of {lb['ogbn-papers100M']['major_units']:,} on papers100M)")

section("4.7 limitations: Phase 1 with ParallelLeiden")
pp = {r["run"].split()[0]: r for r in load(P1, "papers100M_phase1.jsonl")}
check("Phase 1: ogbn-products (s), ogbn-papers100M (h)", "~100, 1.74",
      f"{ph(nk['ogbn-products'], 'phase1'):.1f}, {pp['nk_leiden']['phase1_s'] / 3600:.2f}")

print(f"\n{len(fails)} DIFF" + (": " + "; ".join(fails) if fails else ""))
if "--files" in sys.argv:
    every = sorted(os.path.relpath(os.path.join(dp, f), R).replace(os.sep, "/") for dp, _, fs in os.walk(R) for f in fs)
    print("\nread by the checks:\n  " + "\n  ".join(sorted(used)))
    print("\nnot read by the checks:\n  " + "\n  ".join(f for f in every if f not in used))
