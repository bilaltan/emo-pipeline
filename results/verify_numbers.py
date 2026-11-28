#!/usr/bin/env python3
"""Recompute every number of Section 4 (setup and 4.1-4.4, Tables 8-9, Figure 2) from the files in results/ and compare
it with the paper.

    python verify_numbers.py        (Python 3.8+, standard library only)

Each line prints OK or DIFF, the paper's value and the value recomputed from the records. Means are over the
runs or seeds of a cell, +- is the sample standard deviation (n - 1).

Phase 1 is NetworKit's ParallelLeiden; every run of a graph reuses one T_pi (ParallelLeiden is multi-threaded and not
reproducible run to run). Sections marked "earlier T_pi" check text that still rests on records of the first
(single-threaded leidenalg) partition, which were not rerun.
"""
import collections
import csv
import json
import math
import os
import statistics as st

R = os.path.dirname(os.path.abspath(__file__))  # results/
A, B, H, W = (os.path.join(R, d) for d in ("1_tableA_storage", "2_tableB_grl", "3_halo_and_preproc", "4_aws_emr"))
L, M0 = os.path.join(R, "layout_checks"), os.path.join(R, "lp_m0")
BB, CM, CV = (os.path.join(R, d) for d in ("backbones", "cmax_sweep", "convergence"))
P1 = os.path.join(H, "phase1_parallel_leiden")
fails = []


def load(*p):
    return [json.loads(l) for l in open(os.path.join(*p), encoding="utf-8") if l.strip()]


def ms(v, d=1):
    return f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}"


def check(what, paper, got):
    ok = str(paper) == str(got)
    print(f"{'OK  ' if ok else 'DIFF'} {what}: paper {paper} | records {got}")
    if not ok:
        fails.append(what)


def section(t):
    print(f"\n== {t}")


def ph(r, p):
    return next(v for k, v in r["phase_seconds"].items() if k.startswith(f"('{p}'"))


def row_of(r):
    return 3 if r["tiny_comm"] == "keep" else (4 if r["unit_split"] == "idmod" else 5)


DS = ("ogbn-arxiv", "reddit", "ogbn-products")

# ---------------------------------------------------------------- 4 setup, Table 2
section("4 setup, Table 2 (datasets and their Phase 1 units at C_max = 10,000)")
g = {r["dataset"]: r for r in load(B, "baselines.jsonl") if r["baseline"] == "full_graph_sage"}
pipe = load(B, "pipeline.jsonl")
gp = {r["dataset"]: r for r in pipe if row_of(r) == 5}
fd = {r["dataset"].replace("-lp", ""): r["feat_dim"] for r in load(H, "halo_auc.jsonl")}
p2s = {r["dataset"]: r for r in load(A, "write.jsonl") if r["kind"] == "phase2"}
nz = {r["dataset"]: r["nodes"] for r in load(P1, "compare.jsonl")}   # vertices with an edge: the graph Phase 1 sees
paper_stats = {"ogbn-arxiv": ("169,343", "1.16M", "--", "40", "60", "130", "0"),  # 128 features: not in these records
               "reddit": ("232,965", "57.3M", "602", "41", "63", "2", "0"),
               "ogbn-products": ("2,449,029", "61.9M", "100", "47", "633", "4,510", "48,421")}
for ds, (pv, pe, pf, pc, pmaj, pmin, piso) in paper_stats.items():
    iso = g[ds]["n_nodes"] - nz[ds]          # every isolated vertex is its own Phase 2 community
    major = p2s[ds]["communities"] - p2s[ds]["minor"]
    check(f"{ds} |V|", pv, f"{g[ds]['n_nodes']:,}")
    check(f"{ds} |E| (undirected)", pe, f"{g[ds]['n_edges_undirected'] / 1e6:.3g}M")
    check(f"{ds} T_E rows = 2|E|", True, gp[ds]["n_edges"] == 2 * g[ds]["n_edges_undirected"])
    if pf != "--":
        check(f"{ds} features", pf, f"{fd[ds]}")
    check(f"{ds} classes", pc, f"{gp[ds]['n_classes']}")
    check(f"{ds} major units", pmaj, f"{major:,}")
    check(f"{ds} major units = Table 4 row 5 Stage 3b units - 1 global model", True,
          all(r["n_units_stage3b"] - 1 == major for r in pipe if r["dataset"] == ds and row_of(r) == 5))
    check(f"{ds} minor communities (without isolated vertices)", pmin, f"{p2s[ds]['minor'] - iso:,}")
    check(f"{ds} isolated vertices", piso, f"{iso:,}")

# ---------------------------------------------------------------- 4.1 Table 3
section("4.1 Table 3 (ogbn-products in full; ogbn-arxiv and Reddit read time)")
csvs = {(r["dataset"], r["layout"]): r for r in csv.DictReader(open(os.path.join(A, "summary_coalesce.csv")))}
w = {(r["dataset"], r["layout"]): r for r in load(A, "write.jsonl") if r["kind"] == "layout"}
reads = {}
for r in load(A, "read_coalesce.jsonl"):
    reads.setdefault((r["dataset"], r["layout"]), []).append(r)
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
    files = sum(s["files"] for s in sto.values())
    small = sum(s["files_lt_1mb"] for s in sto.values())
    gb = st.mean(r["bytes"] for r in rr) * k / 1e9
    amp = float(c["amplification"])
    gbs = f"{gb:,.0f}" if gb > 100 and k > 1 else (f"{gb:.1f}" if gb > 100 else f"{gb:.2f}")
    amps = f"{amp:.0f}x" if amp > 10 else f"{amp:.1f}x"
    check(f"products {lay} write (s)", pw, ms(w[(ds, lay)]["write_s"]))
    check(f"products {lay} files (<1 MB)", pf, f"{files:,} ({small:,})")
    check(f"products {lay} read GB (ampl.)", pg, f"{gbs} ({amps})")
    rs = [r["wall_s"] * k for r in rr]
    check(f"products {lay} read (s)", pr, f"~{st.mean(rs):,.0f}" if k > 1 else ms(rs))
for ds, vals in (("ogbn-arxiv", ("10.2 ± 0.3", "7.9 ± 0.3", "8.2 ± 0.0", "56.2 ± 0.1", "56.4 ± 0.2", "0.9 ± 0.0",
                                 "0.9 ± 0.0", "1.0 ± 0.0")),
                 ("reddit", ("38.7 ± 5.1", "9.8 ± 0.3", "6.0 ± 0.0", "370.1 ± 0.6", "370.7 ± 0.8", "6.3 ± 0.1",
                             "6.7 ± 0.3", "7.1 ± 0.4"))):
    for lay, p in zip(paper_products, vals):
        check(f"{ds} {lay} read (s)", p, ms([r["wall_s"] for r in reads[(ds, lay)]]))
check("every row of Table 3 returns the same rows on each graph (check_md5)", True,
      all(len({r["check_md5"] for (d, l), v in reads.items() if d == ds for r in v if r.get("bin_sample", 1) == 1}) == 1
          for ds in DS))
r8a = {}
for r in load(A, "read_coalesce_8a.jsonl"):
    r8a.setdefault(r["dataset"], []).append(r)
c8a = {r["dataset"]: r for r in csv.DictReader(open(os.path.join(A, "summary_row8a.csv"))) if r["layout"] == "merged_blk"}
w8a = [r for r in load(A, "write_8a_x3.jsonl") if r["kind"] == "layout"]
assert len(w8a) == 3 and all(r["dataset"] == "ogbn-products" and r["layout"] == "merged_blk" for r in w8a)
check("row 8a products write (s)", "39.9 ± 0.5", ms([x for r in w8a for x in r["write_s"]]))
check("row 8a products files (<1 MB), every write", "1,268 (622)",
      ",".join(sorted({f"{sum(s['files'] for s in r['storage'].values()):,} ({sum(s['files_lt_1mb'] for s in r['storage'].values()):,})" for r in w8a})))
check("row 8a products read GB (ampl.)", "2.42 (1.1x)",
      f"{st.mean(r['bytes'] for r in r8a['ogbn-products']) / 1e9:.2f} ({float(c8a['ogbn-products']['amplification']):.1f}x)")
for ds, p in (("ogbn-products", "8.4 ± 0.1"), ("ogbn-arxiv", "0.9 ± 0.1"), ("reddit", "6.8 ± 0.4")):
    check(f"row 8a {ds} read (s)", p, ms([r["wall_s"] for r in r8a[ds]]))
check("row 8a pure sqrt row groups on products (MB)", "0.25",
      next(r["rg_mb"] for r in load(A, "write_8a.jsonl") if r.get("layout") == "merged_blk" and r["dataset"] == "ogbn-products"))

section("4.1 text")
m = lambda ds, lay: st.mean(r["wall_s"] for r in reads[(ds, lay)])  # noqa: E731
check("join slower than 8b", "39x", f"{m('ogbn-products', 'join') / m('ogbn-products', 'merged_blk'):.0f}x")
check("partitionBy slower than 8b", "37x", f"{m('ogbn-products', 'hive') / m('ogbn-products', 'merged_blk'):.0f}x")
check("partitionBy GETs", "117,454", f"{reads[('ogbn-products', 'hive')][0]['gets']:,}")
check("Z-order estimated read (h)", "over 1.8", f"over {math.floor(m('ogbn-products', 'zorder') * 10 / 360) / 10}")
check("8b needed-bytes ratio", "1.04", f"{float(csvs[('ogbn-products', 'merged_blk')]['amplification']):.2f}")
p2 = p2s
check("minor communities arxiv / Reddit", "130 / 2", f"{p2['ogbn-arxiv']['minor']} / {p2['reddit']['minor']}")
check("Reddit partitionBy vs ours (s)", "6.0 vs 7.1", f"{m('reddit', 'hive'):.1f} vs {m('reddit', 'merged_blk'):.1f}")
check("arxiv ours vs partitionBy (s)", "1.0 vs 8.2", f"{m('ogbn-arxiv', 'merged_blk'):.1f} vs {m('ogbn-arxiv', 'hive'):.1f}")
check("Reddit partitionBy files", "130", f"{sum(s['files'] for s in w[('reddit', 'hive')]['storage'].values())}")
check("arxiv: ours faster than partitionBy", "9x", f"{m('ogbn-arxiv', 'hive') / m('ogbn-arxiv', 'merged_blk'):.0f}x")
amps = [float(csvs[(d, l)]["amplification"]) for d in ("ogbn-arxiv", "reddit") for l in ("join", "zorder", "liquid")]
check("small graphs: join and clustered layouts read", "28-59x", f"{min(amps):.0f}-{max(amps):.0f}x")
check("small graphs: default view slower than ours (Reddit, arxiv)", "1.4x, 8.2x",
      f"{m('reddit', 'mv') / m('reddit', 'merged_blk'):.1f}x, {m('ogbn-arxiv', 'mv') / m('ogbn-arxiv', 'merged_blk'):.1f}x")
check("readers for rows 4-5 (Z-order, Liquid) on all graphs", "3",
      ",".join(sorted({str(r["procs"]) for (d, l), v in reads.items() if l in ("zorder", "liquid") for r in v})))
check("readers for all other rows", "20",
      ",".join(sorted({str(r["procs"]) for (d, l), v in reads.items() if l not in ("zorder", "liquid") for r in v})))
check("products communities / minor in Phase 2", "53,564 / 52,931",
      f"{p2['ogbn-products']['communities']:,} / {p2['ogbn-products']['minor']:,}")

section("4.1 text: round-robin schedule, row-group floor sweep (ogbn-products), units vs C_max")
rr = {r["layout"]: r for r in csv.DictReader(open(os.path.join(A, "summary_products_roundrobin.csv")))}
check("round-robin rows 6-8 GB", "28-30", f"{min(float(rr[l]['bytes_gb']) for l in ('merged', 'merged_rg', 'merged_blk')):.0f}-"
      f"{max(float(rr[l]['bytes_gb']) for l in ('merged', 'merged_rg', 'merged_blk')):.0f}")
check("round-robin rows 6-8 amplification", "13-14x", f"{min(float(rr[l]['amplification']) for l in ('merged', 'merged_rg', 'merged_blk')):.0f}-"
      f"{max(float(rr[l]['amplification']) for l in ('merged', 'merged_rg', 'merged_blk')):.0f}x")
check("round-robin rows 6-8 read (s)", "about 30",
      f"about {st.mean(float(rr[l]['read_s_mean']) for l in ('merged', 'merged_rg', 'merged_blk')):.0f}")
fl = {f: [r for r in load(A, "rowgroup_floor_sweep", f"read_f{f}.jsonl") if r["layout"] == "merged_blk"] for f in (0, 2, 4, 8, 16)}
check("floor sweep GETs 0 MB -> 2 MB", "30,706 -> 4,958", f"{fl[0][0]['gets']:,} -> {fl[2][0]['gets']:,}")
check("floor sweep read 0 MB -> 2 MB (s)", "41.4 -> 28.8",
      f"{st.mean(r['wall_s'] for r in fl[0]):.1f} -> {st.mean(r['wall_s'] for r in fl[2]):.1f}")
print("     (4, 8, 16 MB floors: " + ", ".join(f"{st.mean(r['wall_s'] for r in fl[f]):.1f} s" for f in (4, 8, 16)) + ")")
up = {r["c_max"]: r for r in load(A, "unit_counts.jsonl") if r["dataset"] == "ogbn-products"}   # each C_max its own T_pi (Table 9)
check("units at C_max 5,000 / 40,000", "5,689 / 4,742", f"{up[5000]['units']:,} / {up[40000]['units']:,}")
check("units under 100 core vertices", "4,491-4,549", f"{min(u['units_lt100_core'] for u in up.values()):,}-{max(u['units_lt100_core'] for u in up.values()):,}")
check("C_max 10,000: units under 100 = Table 2 minor communities", True, up[10000]["units_lt100_core"] == p2s["ogbn-products"]["minor"] - up[10000]["isolated"])

section("4.1 Table 3 rows 3b-5b (results/layout_checks)")
lw = {(r["dataset"], r["layout"]): r for r in load(L, "write.jsonl") if r["kind"] == "layout"}
lr = {}
for r in load(L, "read_full20.jsonl"):
    lr.setdefault((r["dataset"], r["layout"]), []).append(r)
c8b = csvs[("ogbn-products", "merged_blk")]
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
    check(f"products {lay} read GB (ampl.)", pg,
          f"{gb:.1f} ({gb / need:.0f}x)" if gb > 100 else f"{gb:.2f} ({gb / need:.1f}x)")
    check(f"products {lay} read (s)", pr, ms([r["wall_s"] for r in rr]))
paper_small = {"ogbn-arxiv": ("4.9 ± 0.1", "3.8 ± 0.1", "3.8 ± 0.0"), "reddit": ("7.2 ± 0.4", "12.6 ± 0.5", "12.1 ± 0.0")}
for ds, vals in paper_small.items():
    for lay, p in zip(paper_new, vals):
        assert len(lr[(ds, lay)]) == 3 and len(lw[(ds, lay)]["write_s"]) == 3
        check(f"{ds} {lay} read (s)", p, ms([r["wall_s"] for r in lr[(ds, lay)]]))
for ds in DS:
    for lay in paper_new:
        rr = lr[(ds, lay)]
        check(f"{ds} {lay}: 20 readers, every work item", "20, 1",
              f"{','.join(sorted({str(r['procs']) for r in rr}))}, {','.join(sorted({str(r.get('bin_sample', 1)) for r in rr}))}")
        check(f"{ds} {lay}: same rows as rows 1-8", csvs[(ds, "merged_blk")]["check_md5"],
              ",".join(sorted({r["check_md5"] for r in rr})))
rg = {(r["dir"].rstrip("/").split("/")[-1], r["layout"], r["table"]): r for r in load(L, "rg_sizes.jsonl")}
med = lambda lays, dss=DS: [  # noqa: E731
    r["compressed_mb_per_rg"]["median"] for (d, l, _), r in rg.items() if l in lays and d in dss]
print("     (median MiB per row group: rows 4-5 on ogbn-products "
      + ", ".join(f"{v:.1f}" for v in med(("zorder", "liquid"), ("ogbn-products",)))
      + "; rows 4b-5b " + ", ".join(f"{v:.2f}" for v in med(("zorder_2mb", "liquid_2mb"))) + ")")
check("rows 4-5 have the default 128 MB row groups on ogbn-products (1 file per table)", True,
      all(127 <= v <= 130 for v in med(("zorder", "liquid"), ("ogbn-products",)))
      and all(r["files"] == 1 for (_, l, _), r in rg.items() if l in ("zorder", "liquid")))
check("rows 4b-5b have ~2 MB row groups (all graphs)", True, all(1.5 <= v <= 2.5 for v in med(("zorder_2mb", "liquid_2mb"))))
nb = {}
for ds, b in (("ogbn-products", 634), ("ogbn-arxiv", 61), ("reddit", 64)):
    nb[ds] = sum(s["files"] for s in w[(ds, "merged_blk")]["storage"].values()) // 2
    check(f"row 3b {ds}: B = directories of row 8b", b, nb[ds])
    check(f"row 3b {ds}: one row group per file, B files per table", True,
          all(r["files"] == r["row_groups"] == b for (d, l, _), r in rg.items() if l == "hive_coarse" and d == ds))
lm = lambda ds, lay: st.mean(r["wall_s"] for r in lr[(ds, lay)])  # noqa: E731
x8b = lambda ds, lay: lm(ds, lay) / m(ds, "merged_blk")  # noqa: E731
check("rows 4b-5b read (s), slower than 8b", "168, 21x",
      f"{st.mean([lm('ogbn-products', 'zorder_2mb'), lm('ogbn-products', 'liquid_2mb')]):.0f}, "
      f"{max(x8b('ogbn-products', 'zorder_2mb'), x8b('ogbn-products', 'liquid_2mb')):.0f}x")
check("rows 4-5 amplification, about", "620x",
      f"{round(st.mean(float(csvs[('ogbn-products', l)]['amplification']) for l in ('zorder', 'liquid')), -1):.0f}x")
check("row 3b: communities per directory, about", "84", f"{p2['ogbn-products']['communities'] / nb['ogbn-products']:.0f}")
check("row 3b slower than 8b", "6.3x", f"{x8b('ogbn-products', 'hive_coarse'):.1f}x")
span = lambda v: f"{min(v):.1f}" if f"{min(v):.1f}" == f"{max(v):.1f}" else f"{min(v):.1f}-{max(v):.1f}"  # noqa: E731
zl = ("zorder_2mb", "liquid_2mb")
check("arxiv rows 4b-5b read (s), x 8b", "3.8, 4.0x",
      f"{span([lm('ogbn-arxiv', l) for l in zl])}, {span([x8b('ogbn-arxiv', l) for l in zl])}x")
check("Reddit rows 4b-5b read (s), x 8b", "12.1-12.6, 1.7-1.8x",
      f"{span([lm('reddit', l) for l in zl])}, {span([x8b('reddit', l) for l in zl])}x")
check("arxiv row 3b read (s), x 8b", "4.9, 5.1x", f"{lm('ogbn-arxiv', 'hive_coarse'):.1f}, {x8b('ogbn-arxiv', 'hive_coarse'):.1f}x")
c2p = {r["dataset"]: r["comm_to_part"] for r in load(L, "hive_coarse_dirs.jsonl")}["reddit"]
per_dir = collections.Counter(c2p.values())
check("Reddit row 3b: communities alone in a directory / all", "63 / 65",
      f"{sum(per_dir[p] == 1 for p in c2p.values())} / {len(c2p)}")
check("Reddit row 3b: its communities = the Phase 2 communities", True, len(c2p) == p2["reddit"]["communities"])
check("Reddit row 3b vs ours (s)", "7.2 vs 7.1", f"{lm('reddit', 'hive_coarse'):.1f} vs {m('reddit', 'merged_blk'):.1f}")

# ---------------------------------------------------------------- 4.2 Table 4
section("4.2 Table 4 accuracy (%) (rows 1-2 do not use Phase 1)")
base = load(B, "baselines.jsonl")
acc = {}
for r in base:
    acc.setdefault((r["dataset"], 1 if r["baseline"] == "full_graph_sage" else 2), []).append(r["test_acc"] * 100)
for r in pipe:
    a = r["stage3a_node_acc"] if row_of(r) == 3 else r["stage3b_node_acc"]
    acc.setdefault((r["dataset"], row_of(r)), []).append(a * 100)
paper_acc = {1: ("64.02 ± 0.25", "95.15 ± 0.08", "73.17 ± 0.14"), 2: ("64.34 ± 0.66", "94.85 ± 0.18", "70.75 ± 0.09"),
             3: ("68.09 ± 0.14", "94.57 ± 0.02", "75.33 ± 0.02"), 4: ("65.14 ± 0.07", "91.42 ± 0.07", "68.89 ± 0.15"),
             5: ("68.22 ± 0.15", "94.71 ± 0.04", "76.20 ± 0.13")}
for row, vals in paper_acc.items():
    for ds, p in zip(DS, vals):
        assert len(acc[(ds, row)]) == 3
        check(f"row {row} {ds}", p, ms(acc[(ds, row)], 2))
mean = lambda ds, row: st.mean(acc[(ds, row)])  # noqa: E731
check("row 5 - row 1 (arxiv, products, Reddit)", "4.2, 3.0, -0.4",
      ", ".join(f"{mean(d, 5) - mean(d, 1):.1f}" for d in ("ogbn-arxiv", "ogbn-products", "reddit")))
check("row 5 - row 4 (arxiv, Reddit, products)", "3.1, 3.3, 7.3", ", ".join(f"{mean(d, 5) - mean(d, 4):.1f}" for d in DS))
check("row 5 - row 3 (macro-graph)", "0.1-0.9", f"{min(mean(d, 5) - mean(d, 3) for d in DS):.1f}-{max(mean(d, 5) - mean(d, 3) for d in DS):.1f}")

section("4.2 Table 4 ogbn-products cost")
ds = "ogbn-products"
rf = {}
for r in load(B, "read_full.jsonl"):
    rf.setdefault((r["dataset"], r["row"]), []).append(r["wall_s"])
ru = {}
for r in load(B, "read_units.jsonl"):
    ru.setdefault((r["dataset"], r["row"]), []).append(r["wall_s"])
check("rows 1-2 read (s)", "2.3", f"{st.mean(rf[(ds, '1-2')]):.1f}")
check("row 3 read (s)", "8.3", f"{st.mean(ru[(ds, '3')]):.1f}")
check("row 4 read (s)", "12.2 + 0.6", f"{st.mean(ru[(ds, '4')]):.1f} + {st.mean(rf[(ds, '4 global')]):.1f}")
check("row 5 read (s)", "8.4 + 0.5", f"{st.mean(ru[(ds, '5')]):.1f} + {st.mean(rf[(ds, '5 global')]):.1f}")
check("row 5 global read (s)", "0.55 ± 0.02", ms(rf[(ds, "5 global")], 2))
bt = {}
for r in base:
    if r["dataset"] == ds:
        bt.setdefault(r["baseline"], []).append(r)
check("row 1 train (s)", "114.3", f"{st.mean(r['train_seconds'] for r in bt['full_graph_sage']):.1f}")
check("row 2 train (s)", "1,453.0", f"{st.mean(r['train_seconds'] for r in bt['cluster_gcn']):,.1f}")
check("row 2 METIS (s)", "265.7", f"{bt['cluster_gcn'][0]['partition_seconds']:.1f}")
wall = {}
for r in pipe:
    if r["dataset"] == ds:
        wall.setdefault(row_of(r), []).append(next(v for k, v in r["phase_seconds"].items() if k.startswith("('phase3")))
for row, p in ((3, "240.4"), (4, "272.0"), (5, "297.4")):
    check(f"row {row} train = Stage 3 wall (s)", p, f"{st.mean(wall[row]):.1f}")
pk = {r["label"]: r["peak_gpu_mb"] for r in load(B, "peak.jsonl")}
gpu = {1: pk[f"{ds} full"], 2: pk[f"{ds} cluster"]}
for row in (3, 4, 5):
    gpu[row] = max(pk[f"{ds} row{row} seed{s}"] for s in range(3))
for row, p in zip(range(1, 6), ("20.9", "14.2", "3.1", "3.9", "4.7")):
    check(f"row {row} peak GPU (GB, max over seeds)", p, f"{gpu[row] / 1000:.1f}")
check("GPU memory: full vs 8 workers", "4.5x", f"{gpu[1] / gpu[5]:.1f}x")
check("GPU per worker with 8 workers (GB)", "about 0.6", f"about {gpu[5] / 8 / 1000:.1f}")
check("units + global read of row 5 (s)", "8.9", f"{st.mean(ru[(ds, '5')]) + st.mean(rf[(ds, '5 global')]):.1f}")
check("Cluster-GCN train + METIS (s)", "1,453 + 266", f"{st.mean(r['train_seconds'] for r in bt['cluster_gcn']):,.0f} + {bt['cluster_gcn'][0]['partition_seconds']:.0f}")
check("row 5 workers at once", "8", f"{pipe[-1]['spark_executors'] * pipe[-1]['spark_executor_cores']}")

section("4.2 one worker, earlier T_pi (not rerun)")
one = {r["label"]: r["peak_gpu_mb"] for r in load(B, "one_worker", "peak.jsonl")}
check("row 5 one worker peak GPU (GB)", "1.6", f"{one[f'{ds} row5 seed0'] / 1000:.1f}")
check("GPU memory: full vs 1 worker", "13x", f"{gpu[1] / one[f'{ds} row5 seed0']:.0f}x")

section("4.2 500-epoch full-graph GraphSAGE and community IDs (community IDs: earlier T_pi, not rerun)")
b5 = {}
for r in load(B, "full_sage_500_epochs.jsonl"):
    assert r["train"]["epochs"] == 500
    b5.setdefault(r["dataset"], []).append(r["test_acc"] * 100)
for ds_, p in zip(DS, ("67.63 ± 0.17", "95.56 ± 0.06", "74.61 ± 0.15")):
    check(f"500 epochs {ds_}", p, ms(b5[ds_], 2))
check("row 5 - 500-epoch SAGE (arxiv, products, Reddit)", "0.6, 1.6, -0.9",
      ", ".join(f"{mean(d, 5) - st.mean(b5[d]):.1f}" for d in ("ogbn-arxiv", "ogbn-products", "reddit")))
ci = {}
for r in load(B, "community_id", "baselines.jsonl"):
    assert r["comm_dim"] == 16 and r["min_size"] == 100 and r["train"]["epochs"] == 100
    ci.setdefault(r["dataset"], []).append(r["test_acc"] * 100)
for ds_, p in zip(DS, ("68.18 ± 0.17", "95.36 ± 0.02", "75.58 ± 0.16")):
    check(f"full-graph + community ID {ds_}", p, ms(ci[ds_], 2))
cp = {r["label"]: r["peak_gpu_mb"] for r in load(B, "community_id", "peak.jsonl")}
check("full-graph + community ID products peak GPU (GB)", "20.7", f"{cp['ogbn-products commid'] / 1000:.1f}")
check("community ID - row 5 on Reddit", "0.7", f"{st.mean(ci['reddit']) - mean('reddit', 5):.1f}")

# ---------------------------------------------------------------- 4.3 halo and one-time cost
section("4.3 Table 5 halo sub-table (M0 = full graph, scored on the cross links of the same units)")
hs = {(r["dataset"], r["halo"]): r for r in load(H, "halo_storage_read.jsonl")}
ha = {}
for r in load(H, "halo_auc.jsonl"):
    ha.setdefault((r["dataset"], "capped" if r["halo_rows"] < r["subgraph_rows"] / 2 else "uncapped"), []).append(r)
paper_halo = {("reddit-lp", "uncapped"): ("2.42M", "6.40", "9.7", "0.938", "0.814"),
              ("reddit-lp", "capped"): ("0.23M", "1.12", "4.6", "0.825", "0.743"),
              ("ogbn-products-lp", "uncapped"): ("9.53M", "4.83", "14.2", "0.952", "0.872"),
              ("ogbn-products-lp", "capped"): ("2.35M", "1.93", "10.2", "0.903", "0.823")}
for key, (pr, pg, pt, pa, pm) in paper_halo.items():
    s, a = hs[key], ha[key]
    assert len(a) == 3 and s["halo_rows"] == a[0]["halo_rows"]
    check(f"{key} halo rows", pr, f"{s['halo_rows'] / 1e6:.2f}M")
    check(f"{key} stored GB", pg, f"{s['bytes_stored'] / 1e9:.2f}")
    check(f"{key} read (s)", pt, f"{s['read_wall_s']:.1f}")
    check(f"{key} cross AUC random", pa, f"{st.mean(r['auc_global_cross'] for r in a):.3f}")
    check(f"{key} cross AUC same-unit", pm, f"{st.mean(r['auc_matched_cross'] for r in a):.3f}")
check("largest AUC std <= 0.01", True, max(st.stdev(r[m_] for r in a) for a in ha.values() for m_ in ('auc_global_cross', 'auc_matched_cross')) <= 0.01)
check("cross links share of test links", "28-42%",
      f"{min(a[0]['n_cross'] / a[0]['n_pos'] for a in ha.values()) * 100:.0f}-{max(a[0]['n_cross'] / a[0]['n_pos'] for a in ha.values()) * 100:.0f}%")
check("Reddit uncapped halo rows / vertices", "10", f"{hs[('reddit-lp', 'uncapped')]['halo_rows'] / 232965:.0f}")
for d, p in (("reddit-lp", "5.7x storage, 2.1x read"), ("ogbn-products-lp", "2.5x storage")):
    u, c = hs[(d, "uncapped")], hs[(d, "capped")]
    got = f"{u['bytes_stored'] / c['bytes_stored']:.1f}x storage" + (f", {u['read_wall_s'] / c['read_wall_s']:.1f}x read" if d == "reddit-lp" else "")
    check(f"{d} cap saves", p, got)
for d, p in (("reddit-lp", "0.07-0.11"), ("ogbn-products-lp", "0.05-0.05")):
    u, c = ha[(d, "uncapped")], ha[(d, "capped")]
    loss = [st.mean(r[m_] for r in u) - st.mean(r[m_] for r in c) for m_ in ("auc_global_cross", "auc_matched_cross")]
    check(f"{d} cross AUC loss from the cap", p, f"{min(loss):.2f}-{max(loss):.2f}")
m0 = {}
for r in load(M0, "m0.jsonl"):
    m0.setdefault(r["dataset"], []).append(r)
for d, (pa, pm) in (("reddit-lp", ("0.926", "0.715")), ("ogbn-products-lp", ("0.976", "0.755"))):
    a, ref = m0[d], ha[(d, "uncapped")][0]
    assert sorted(r["seed"] for r in a) == [0, 1, 2] and all(r["method"] == "M0" for r in a)
    check(f"{d} full graph (M0) cross AUC random", pa, f"{st.mean(r['auc_global_cross'] for r in a):.3f}")
    check(f"{d} full graph (M0) cross AUC same-unit", pm, f"{st.mean(r['auc_matched_cross'] for r in a):.3f}")
    check(f"{d} M0: same test links and settings as the halo rows", True,
          all(r["n_pos"] == ref["n_pos"] and r["n_cross"] == ref["n_cross"] and r["cfg"] == ref["cfg"] for r in a))
    check(f"{d} M0 same-unit AUC below both halo rows", True,
          all(st.mean(r["auc_matched_cross"] for r in a) < st.mean(r["auc_matched_cross"] for r in ha[(d, h)])
              for h in ("uncapped", "capped")))
check("M0 AUC std <= 0.01", True,
      max(st.stdev(r[k] for r in a) for a in m0.values() for k in ("auc_global_cross", "auc_matched_cross")) <= 0.01)
check("M0 ogbn-products peak GPU (GB, PyTorch allocation)", "22.1",
      f"{max(r['peak_gpu_mb'] for r in m0['ogbn-products-lp']) / 1000:.1f}")
lk = [v for r in load(H, "halo_storage_read.jsonl") for k, v in r["leakage"].items() if k != "held_out_pairs"]
check("held-out pairs found in any stored table", "0 of 100,000",
      f"{sum(lk)} of {load(H, 'halo_storage_read.jsonl')[0]['leakage']['held_out_pairs']:,}")

section("4.3 Phase 1 with ParallelLeiden (NetworKit) vs the earlier leidenalg")
cmp_ = {}
for r in load(P1, "compare.jsonl"):
    cmp_.setdefault((r["dataset"], r["alg"], r["threads"]), []).append(r)
for d, p in (("ogbn-arxiv", "14.9 -> 0.3"), ("reddit", "531.3 -> 3.5"), ("ogbn-products", "1,044.5 -> 15.5")):
    check(f"{d} community detection, leidenalg (1 thread) -> ParallelLeiden (20 threads) (s)", p,
          f"{cmp_[(d, 'leidenalg', 1)][0]['detect_s']:,.1f} -> {cmp_[(d, 'nk_parallel_leiden', 20)][0]['detect_s']:,.1f}")
nk = {r["dataset"]: r for r in load(P1, "pipeline.jsonl") if r["seed"] == 0}   # seed 0 runs Phase 1; seeds 1-2 reuse it
for d, p in (("ogbn-arxiv", "6.7 / 29.0"), ("reddit", "70.4 / 145.4"), ("ogbn-products", "151.0 / 390.0")):
    check(f"{d} Phase 1 / Phase 2 with ParallelLeiden (s)", p, f"{ph(nk[d], 'phase1'):.1f} / {ph(nk[d], 'phase2'):.1f}")
check("the reused T_pi: Phase 2 communities of the 3-dataset check = those of every Table 3-4 run", True,
      all(nk[d]["n_communities_phase1"] == p2[d]["communities"] == gp[d]["n_communities_phase1"] for d in DS))
pp = {r["run"].split()[0]: r for r in load(P1, "papers100M_phase1.jsonl")}
check("ogbn-papers100M Phase 1, leidenalg -> ParallelLeiden (s)", "172,361 -> 6,265 (27.5x)",
      f"{pp['leidenalg']['phase1_s']:,.0f} -> {pp['nk_leiden']['phase1_s']:,.0f} "
      f"({pp['leidenalg']['phase1_s'] / pp['nk_leiden']['phase1_s']:.1f}x)")
check("ogbn-papers100M units, T_pi files (ParallelLeiden)", "34,672, 64",
      f"{pp['nk_leiden']['units']:,}, {pp['nk_leiden']['tpi_files']}")

section("4.3 one-time cost of Phases 1-2, earlier T_pi (leidenalg; not rerun)")
t2 = {r["dataset"]: r for r in load(H, "phase12_timing_parallel_split.jsonl")}
t1 = {r["dataset"]: r for r in load(H, "phase12_timing_sequential_split.jsonl")}
pr_ = t2["ogbn-products"]
check("products Phases 1-2 (s)", "1,782", f"{ph(pr_, 'phase1') + ph(pr_, 'phase2'):,.0f}")
check("products Phase 1 / Phase 2 (s)", "1,354.7 / 427.5", f"{ph(pr_, 'phase1'):,.1f} / {ph(pr_, 'phase2'):.1f}")
check("macro-graph write (s)", "21.9", f"{pr_['phase2_steps']['macro_s']:.1f}")
check("first Leiden pass (s)", "1,145", f"{pr_['phase1_steps']['leiden_s']:,.0f}")
check("recursive split 1 worker -> 8 (s)", "584 -> 111",
      f"{t1['ogbn-products']['phase1_steps']['split_s']:.0f} -> {pr_['phase1_steps']['split_s']:.0f}")
check("split processes", 8, pr_["split_units"]["processes"])
check("arxiv / Reddit Phases 1-2 (s)", "60 / 911",
      " / ".join(f"{ph(t2[d], 'phase1') + ph(t2[d], 'phase2'):.0f}" for d in ("ogbn-arxiv", "reddit")))
check("one-time cost / METIS", "6.7x", f"{(ph(pr_, 'phase1') + ph(pr_, 'phase2')) / bt['cluster_gcn'][0]['partition_seconds']:.1f}x")

# ---------------------------------------------------------------- Table 8, Table 9, Figure 2
section("Table 8 backbones (LakeGRL: Stage 3b alone on the row 5 view; full graph: not rerun)")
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
paper_bb = {  # full-graph acc, full-graph GPU GB, LakeGRL acc, LakeGRL Stage 3 s, LakeGRL GPU GB
    ("ogbn-arxiv", "sage"): ("64.02 ± 0.25", "1.7", "68.20 ± 0.03", "33.5 ± 0.5", "3.4"),
    ("ogbn-arxiv", "gcn"): ("64.79 ± 0.26", "1.5", "68.12 ± 0.09", "35.9 ± 1.1", "3.2"),
    ("ogbn-arxiv", "gatv2"): ("OOM", "OOM", "68.67 ± 0.09", "93.0 ± 1.0", "15.6"),
    ("reddit", "sage"): ("95.15 ± 0.08", "11.4", "94.71 ± 0.04", "92.2 ± 1.0", "6.1"),
    ("reddit", "gcn"): ("92.16 ± 0.01", "10.6", "93.54 ± 0.06", "86.1 ± 1.6", "5.7"),
    ("reddit", "gatv2"): ("OOM", "OOM", "OOM", "--", "OOM"),
    ("ogbn-products", "sage"): ("73.17 ± 0.14", "20.9", "76.21 ± 0.13", "299.0 ± 0.5", "4.7"),
    ("ogbn-products", "gcn"): ("68.20 ± 0.11", "22.4", "75.92 ± 0.22", "328.8 ± 0.9", "4.1"),
    ("ogbn-products", "gatv2"): ("OOM", "OOM", "OOM", "--", "OOM"),
}
for (d, mdl), (pfa, pfg, pla, pls, plg) in paper_bb.items():
    lp = [r for r in load(BB, mdl, "pipeline.jsonl") if r["dataset"] == d]
    lk_ = [r for r in load(BB, mdl, "peak.jsonl") if r["label"].startswith(f"{d} row5")]
    full = (d, mdl) in fg_oom
    check(f"{d} {mdl} full graph acc", pfa, "OOM" if full else ms(fg_acc[(d, mdl)], 2))
    check(f"{d} {mdl} full graph peak GPU (GB)", pfg, "OOM" if full else f"{fg_pk[(d, mdl)] / 1000:.1f}")
    if lp:
        assert len(lp) == 3 and all(r["stage3_only"] for r in lp)
        check(f"{d} {mdl} LakeGRL acc", pla, ms([r["stage3b_node_acc"] * 100 for r in lp], 2))
        check(f"{d} {mdl} LakeGRL Stage 3 (s)", pls, ms([ph(r, "phase3b") for r in lp]))
        check(f"{d} {mdl} LakeGRL peak GPU (GB)", plg, f"{max(r['peak_gpu_mb'] for r in lk_) / 1000:.1f}")
    else:   # no pipeline record: the run filled the card and was stopped
        check(f"{d} {mdl} LakeGRL", f"{pla}, {plg}", "OOM, OOM" if lk_ and all(r.get("gpu_full") for r in lk_) else "no record")
check("Reddit GATv2 LakeGRL with one worker", "OOM",
      "OOM" if all(r.get("gpu_full") for r in load(BB, "gatv2_one_worker", "peak.jsonl")) else "fits")

section("Table 9 C_max sweep on ogbn-products (10,000 = Table 4 row 5 view; Stage 3, GPU, acc = Table 8 GraphSAGE)")
sto9 = {r["tag"]: r for r in load(CM, "storage.jsonl")}
sage = [r for r in load(BB, "sage", "pipeline.jsonl") if r["dataset"] == "ogbn-products"]
sage_pk = [r["peak_gpu_mb"] for r in load(BB, "sage", "peak.jsonl") if r["label"].startswith("ogbn-products row5")]
paper_c = {5000: ("1,198", "2.14", "11.1 (10.5 ± 0.3 + 0.59 ± 0.00)", "571.3 ± 2.8", "4.9", "75.49 ± 0.06"),
           10000: ("633", "2.16", "8.9 (8.4 ± 0.3 + 0.55 ± 0.02)", "299.0 ± 0.5", "4.7", "76.21 ± 0.13"),
           20000: ("332", "2.18", "8.3 (7.7 ± 0.1 + 0.58 ± 0.01)", "221.4 ± 3.8", "5.3", "76.11 ± 0.17"),
           40000: ("193", "2.19", "8.8 (8.2 ± 0.2 + 0.59 ± 0.01)", "205.8 ± 0.8", "7.9", "76.71 ± 0.17")}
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
    check(f"C_max {c:,} major units", pu, f"{units.pop():,}")
    check(f"C_max {c:,} stored MV_unit (GB)", pgb, f"{sto9[f'nk_leiden_c{c}']['mv_unit_bytes'] / 1e9:.2f}")
    check(f"C_max {c:,} cold read units + global (s)", prd, f"{st.mean(u_) + st.mean(g_):.1f} ({ms(u_)} + {ms(g_, 2)})")
    check(f"C_max {c:,} Stage 3 (s)", pst, ms([ph(r, "phase3b") for r in runs]))
    check(f"C_max {c:,} peak GPU (GB)", pgp, f"{max(peaks) / 1000:.1f}")
    check(f"C_max {c:,} accuracy (%)", pac, ms([r["stage3b_node_acc"] * 100 for r in runs], 2))

section("Figure 2 convergence (x = load + train; the one-time Phases 1-2 are not on the x-axis)")
for d, (pload, pfin) in (("ogbn-products", ("25.5 / 51.3", "73.17 / 76.21")), ("reddit", ("20.9 / 40.3", "95.18 / 94.71"))):
    fr = [r for r in load(CV, "full.jsonl") if r["dataset"] == d and r["baseline"] == "full_graph_sage"]
    lr_ = [r for r in load(CV, "pipeline.jsonl") if r["dataset"] == d and r["model"] == "sage"]
    es = sorted({r["epochs"] for r in lr_})
    check(f"{d} epoch budgets, 3 seeds each (both methods)", "1,2,5,10,20,40,60,80,100",
          ",".join(str(e) for e in es) if all(sum(r["epochs"] == e for r in lr_) == 3 == sum(r["train"]["epochs"] == e for r in fr)
                                              for e in es) else "missing runs")
    check(f"{d} load (s): full graph / LakeGRL", pload,
          f"{st.mean(r['load_seconds'] for r in fr):.1f} / {st.mean(r['stage3b_read_s'] for r in lr_):.1f}")
    check(f"{d} accuracy at E = 100 (%): full graph / LakeGRL", pfin,
          f"{st.mean(r['test_acc'] * 100 for r in fr if r['train']['epochs'] == 100):.2f} / "
          f"{st.mean(r['stage3b_node_acc'] * 100 for r in lr_ if r['epochs'] == 100):.2f}")

# ---------------------------------------------------------------- 4.4 AWS
E2 = os.path.join(W, "e2e")
section("4.4 Table 6 on real S3 (ParallelLeiden partition; N = 4, 16 readers, 3 cold runs)")
ea = {}
for r in load(E2, "expA_read.jsonl"):
    ea.setdefault(r["layout"], []).append(r)
paper_a = {"join": ("245.7 ± 10.3", "35,459", "637.2"), "mv": ("37.9 ± 12.4", "7,715", "7.64"),
           "hive": ("641.3 ± 133.5", "117,446", "2.40"), "merged_rg": ("16.1 ± 3.1", "2,587", "2.36"),
           "merged_blk": ("15.8 ± 2.9", "2,587", "2.28")}
for lay, (pt, pgets, pgb) in paper_a.items():
    v = ea[lay]
    assert len(v) == 3 and {r["procs"] for r in v} == {16}
    check(f"S3 {lay} read (s)", pt, ms([r["wall_s"] for r in v]))
    check(f"S3 {lay} GETs", pgets, f"{round(st.mean(r['gets'] for r in v)):,}")
    check(f"S3 {lay} GB", pgb, f"{st.mean(r['bytes'] for r in v) / 1e9:.{1 if lay == 'join' else 2}f}")
    check(f"S3 {lay}: the rows of Table 3", c8b["check_md5"], ",".join(sorted({r["check_md5"] for r in v})))
lq = ea["liquid"]
k = lq[0]["bin_sample"]  # every k-th work item read; the table row shows k x the measured values
check("S3 Liquid sample: readers, work items", "3, every 10th", f"{','.join(sorted({str(r['procs']) for r in lq}))}, every {k}th")
check("S3 Liquid sample: read (s), GETs, GB", "616.5, 2,265, 136.9",
      f"{st.mean(r['wall_s'] for r in lq):.1f}, {round(st.mean(r['gets'] for r in lq)):,}, {st.mean(r['bytes'] for r in lq) / 1e9:.1f}")
check("S3 Liquid row: read (s), GETs, GB", "~6,165, ~22,650, ~1,369",
      f"~{st.mean(r['wall_s'] for r in lq) * k:,.0f}, ~{round(st.mean(r['gets'] for r in lq)) * k:,}, "
      f"~{st.mean(r['bytes'] for r in lq) * k / 1e9:,.0f}")
check("S3 Liquid sample: the rows of Table 3's sample", ",".join(sorted({r["check_md5"] for r in reads[("ogbn-products", "liquid")]})),
      ",".join(sorted({r["check_md5"] for r in lq})))
sm = lambda lay: st.mean(r["wall_s"] for r in ea[lay])  # noqa: E731
check("8b vs MV / join / partitionBy", "2.4x / 16x / 41x",
      f"{sm('mv') / sm('merged_blk'):.1f}x / {sm('join') / sm('merged_blk'):.0f}x / {sm('hive') / sm('merged_blk'):.0f}x")
check("row 7 vs 8b: bytes, GETs", "1.038, same",
      f"{st.mean(r['bytes'] for r in ea['merged_rg']) / st.mean(r['bytes'] for r in ea['merged_blk']):.3f}, "
      f"{'same' if {r['gets'] for r in ea['merged_rg']} == {r['gets'] for r in ea['merged_blk']} else 'differ'}")
cl = load(E2, "counts_local_nk.jsonl")
up_ = load(E2, "upload_check.jsonl")
check("uploaded inputs: tables counted locally / same files and sizes on S3", "22 / 22",
      f"{len(cl)} / {sum(r['ok'] for r in up_)}")

section("4.4 end-to-end on EMR: Phase 2 and Stage 3b on N = 1, 2, 4, 8 core nodes (W = 4N)")
et, er = {}, {}
for r in load(E2, "e2e_train.jsonl"):
    et.setdefault((str(row_of(r)), r["spark_executors"]), []).append(r)
for r in load(E2, "e2e_read.jsonl"):
    er.setdefault((str(r["row"]), r["spark_executors"]), []).append(r)
paper_e = {  # W: Phase 2, P2 speedup, Stage 3b, S3b speedup, read, accuracy (row 5)
    4: ("489.0 ± 11.2", "1.00", "687.7 ± 5.2", "1.00", "54.7 ± 4.7", "74.61 ± 0.14"),
    8: ("302.2 ± 4.9", "1.62", "365.0 ± 1.4", "1.88", "26.9 ± 2.8", "74.61 ± 0.14"),
    16: ("205.3 ± 1.4", "2.38", "204.7 ± 0.4", "3.36", "15.9 ± 1.6", "74.61 ± 0.14"),
    32: ("169.0 ± 4.8", "2.89", "139.4 ± 2.5", "4.93", "7.4 ± 0.6", "74.61 ± 0.14")}
p2 = lambda v: [ph(r, "phase2") for r in v if not r.get("stage3_only")]  # noqa: E731
b5 = (st.mean(p2(et[("5", 4)])), st.mean(ph(r, "phase3b") for r in et[("5", 4)]))
for wk, (pp2, ps2, ps3, pss, prd, pac) in paper_e.items():
    v, rr = et[("5", wk)], er[("5", wk)]
    assert len(p2(v)) == 3 and len(v) == 3 and len(rr) == 3
    check(f"row 5 W={wk} Phase 2 on EMR (s)", pp2, ms(p2(v)))
    check(f"row 5 W={wk} Phase 2 speedup", ps2, f"{b5[0] / st.mean(p2(v)):.2f}")
    check(f"row 5 W={wk} Stage 3b (s)", ps3, ms([ph(r, "phase3b") for r in v]))
    check(f"row 5 W={wk} Stage 3b speedup", pss, f"{b5[1] / st.mean(ph(r, 'phase3b') for r in v):.2f}")
    check(f"row 5 W={wk} cold read of its units (s)", prd, ms([r["wall_s"] for r in rr]))
    check(f"row 5 W={wk} accuracy (%)", pac, ms([r["stage3b_node_acc"] * 100 for r in v], 2))
lr5 = {(r["node_rows"], r["edge_rows"]) for r in load(B, "read_units.jsonl") if r["dataset"] == "ogbn-products" and r["row"] == "5"}
check("EMR's Phase 2 wrote the units of the local Table 4 row 5 (rows read)", True,
      all({(r["node_rows"], r["edge_rows"]) for r in v} == lr5 for (row_, _), v in er.items() if row_ == "5"))
st8 = {k: (st.mean(r["phase2_steps"][k] for r in et[("5", 4)] if r.get("phase2_steps")),
           st.mean(r["phase2_steps"][k] for r in et[("5", 32)] if r.get("phase2_steps"))) for k in ("write_s", "build_s", "plan_s", "macro_s")}
check("Phase 2 steps 1 -> 8 nodes: write, build, plan, macro-graph (s)", "257 -> 71, 107 -> 37, 87 -> 37, 38 -> 25",
      ", ".join(f"{a:.0f} -> {b:.0f}" for a, b in st8.values()))
for wk, (pp2, ps3, prd) in {4: ("344.8", "532.9 ± 4.1", "54.4 ± 2.6"), 32: ("124.5", "107.4 ± 2.4", "9.2 ± 0.2")}.items():
    v = et[("4", wk)]
    check(f"row 4 W={wk} Phase 2 (s, one run)", pp2, ",".join(f"{x:.1f}" for x in p2(v)))
    check(f"row 4 W={wk} Stage 3b (s)", ps3, ms([ph(r, "phase3b") for r in v]))
    check(f"row 4 W={wk} read (s)", prd, ms([r["wall_s"] for r in er[("4", wk)]]))
check("row 4 Stage 3b speedup 1 -> 8 nodes, accuracy", "4.96, 67.76 ± 0.17",
      f"{st.mean(ph(r, 'phase3b') for r in et[('4', 4)]) / st.mean(ph(r, 'phase3b') for r in et[('4', 32)]):.2f}, "
      f"{ms([r['stage3b_node_acc'] * 100 for r in et[('4', 32)]], 2)}")
check("Table 5 Phase 2 on EMR, ogbn-products-lp, W = 16 (s)", "180.6",
      ",".join(f"{ph(r, 'phase2'):.1f}" for r in load(E2, "lp_phase2.jsonl") if r["spark_executors"] == 16))

section("4.4 W = 1 to 16 workers on 4 nodes (earlier T_pi, Stage 3 only; not rerun)")
ebt = {}
for r in load(W, "expA_and_W_sweep", "expB_train.jsonl"):
    ebt[(str(row_of(r)), r["spark_executors"])] = ph(r, "phase3b")
ebr = {}
for r in load(W, "expA_and_W_sweep", "expB_read.jsonl"):
    ebr.setdefault((r["row"], r["spark_executors"]), []).append(r["wall_s"])
check("W = 1 -> 16 on 4 nodes, train (s)", "2,507.4 -> 212.6 (11.79x)",
      f"{ebt[('5', 1)]:,.1f} -> {ebt[('5', 16)]:.1f} ({ebt[('5', 1)] / ebt[('5', 16)]:.2f}x)")
check("W = 1 -> 16 on 4 nodes, read (s)", "210.6 -> 15.9 (13.23x)",
      f"{st.mean(ebr[('5', 1)]):.1f} -> {st.mean(ebr[('5', 16)]):.1f} ({st.mean(ebr[('5', 1)]) / st.mean(ebr[('5', 16)]):.2f}x)")

print(f"\n{len(fails)} DIFF" + (": " + "; ".join(fails) if fails else ""))
