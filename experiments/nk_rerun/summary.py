#!/usr/bin/env python3
"""
Tables of experiments/nk_rerun/run.sh (the local experiments on the ParallelLeiden T_pi), in the
paper's layout, every cell "new (old)". Old = the numbers of the earlier partition (Tables 2-5, earlier draft) and
results/backbones, results/cmax_sweep, results/convergence (Tables 8-9, Figure 2). Mean ± sample std over seeds 0-2
or 3 cold runs; peak GPU = the largest peak.sh value over the seeds, as before.

    python experiments/nk_rerun/summary.py        # -> results/nk_rerun/SUMMARY.md
"""
import csv
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "nk_rerun")
DS = ("ogbn-arxiv", "reddit", "ogbn-products")
NAME = {"ogbn-arxiv": "ogbn-arxiv", "reddit": "Reddit", "ogbn-products": "ogbn-products"}
ISOLATED = {"ogbn-arxiv": 0, "reddit": 0, "ogbn-products": 48421}   # a property of the graph, not of Phase 1

# ---- old numbers (earlier partition) ----
OLD_T2 = {"ogbn-arxiv": (58, 99), "reddit": (61, 2), "ogbn-products": (610, 4366)}   # major units, minor comm.
OLD_T3 = {  # row: products write, files (<1 MB), read GB (ampl.), read s; arxiv read s; Reddit read s
    "1": ("12.8 ± 0.3", "400 (248)", "614.4 (280x)", "318.2 ± 1.9", "8.6 ± 0.1", "40.5 ± 1.6"),
    "2": ("21.0 ± 0.6", "400 (46)", "7.53 (3.4x)", "28.6 ± 0.9", "6.5 ± 0.1", "10.0 ± 0.3"),
    "3": ("508.7 ± 18.2", "58,373 (57,792)", "2.40 (1.1x)", "303.0 ± 1.7", "6.2 ± 0.0", "5.8 ± 0.1"),
    "3b": ("33.4 ± 6.4", "1,222 (676)", "17.29 (7.9x)", "49.7 ± 0.1", "4.8 ± 0.1", "7.3 ± 0.5"),
    "4": ("143.5 ± 3.2", "2 (0)", "1,305 (579x)", "≈6,552", "49.3 ± 0.2", "348.5 ± 0.4"),
    "4b": ("205.8 ± 14.5", "2 (0)", "151.7 (69x)", "164.9 ± 0.2", "3.2 ± 0.0", "12.2 ± 0.4"),
    "5": ("143.3 ± 2.0", "2 (0)", "1,314 (583x)", "≈6,591", "49.5 ± 0.0", "346.9 ± 0.6"),
    "5b": ("211.6 ± 2.7", "2 (0)", "152.5 (69x)", "164.9 ± 0.1", "3.2 ± 0.1", "11.2 ± 0.1"),
    "6": ("40.9 ± 0.7", "1,222 (640)", "2.42 (1.1x)", "13.5 ± 0.3", "0.8 ± 0.0", "6.5 ± 0.5"),
    "7": ("45.7 ± 0.7", "1,222 (640)", "2.35 (1.1x)", "12.3 ± 0.2", "0.9 ± 0.0", "6.4 ± 0.2"),
    "8a": ("--", "--", "2.42 (1.1x)", "13.5 ± 0.9", "0.9 ± 0.0", "7.0 ± 0.3"),
    "8b": ("36.4 ± 1.4", "1,222 (640)", "2.28 (1.0x)", "12.7 ± 0.1", "0.9 ± 0.0", "6.8 ± 0.1"),
}
OLD_T4 = {  # row: acc arxiv, Reddit, products; products read, train s, peak GPU GB
    3: ("68.38 ± 0.19", "94.52 ± 0.05", "75.51 ± 0.04", "12.7", "242.1", "3.1"),
    4: ("65.47 ± 0.00", "92.29 ± 0.09", "68.67 ± 0.14", "12.6 + 0.6", "286.2", "3.9"),
    5: ("68.49 ± 0.07", "94.62 ± 0.01", "75.95 ± 0.08", "7.9 + 0.6", "301.1", "4.6"),
}
OLD_T5 = {  # (graph, halo): halo rows, stored GB, read s, cross AUC random, same-unit
    ("reddit-lp", "uncapped"): ("2.37M", "6.29", "10.8", "0.941", "0.818"),
    ("reddit-lp", "capped"): ("0.23M", "1.12", "4.4", "0.825", "0.748"),
    ("ogbn-products-lp", "uncapped"): ("9.63M", "4.88", "14.1", "0.954", "0.877"),
    ("ogbn-products-lp", "capped"): ("2.36M", "1.94", "9.6", "0.902", "0.823"),
}
OLD_T8 = {  # (dataset, model): LakeGRL acc, Stage 3 s, peak GPU GB (results/backbones/SUMMARY.md)
    ("ogbn-arxiv", "sage"): ("68.48 ± 0.02", "36.4 ± 1.9", "3.4"), ("ogbn-arxiv", "gcn"): ("68.49 ± 0.02", "36.8 ± 0.1", "3.2"),
    ("ogbn-arxiv", "gatv2"): ("68.60 ± 0.11", "93.4 ± 0.2", "17.0"),
    ("reddit", "sage"): ("94.60 ± 0.02", "96.2 ± 1.1", "5.7"), ("reddit", "gcn"): ("93.49 ± 0.02", "89.9 ± 0.4", "5.5"),
    ("reddit", "gatv2"): ("OOM", "--", "OOM"),
    ("ogbn-products", "sage"): ("75.96 ± 0.06", "297.9 ± 0.7", "4.6"),
    ("ogbn-products", "gcn"): ("75.28 ± 0.11", "327.9 ± 1.3", "4.1"), ("ogbn-products", "gatv2"): ("OOM", "--", "OOM"),
}
OLD_T9 = {  # C_max: major units, stored GB, read units + global, Stage 3 s, peak GPU GB, acc
    5000: ("1,188", "2.14", "11.5", "578.1 ± 2.7", "4.8", "75.66 ± 0.03"),
    10000: ("610", "2.16", "8.5", "297.9 ± 0.7", "4.6", "75.96 ± 0.06"),
    20000: ("317", "2.18", "8.3", "225.1 ± 3.8", "5.2", "76.31 ± 0.13"),
    40000: ("171", "2.20", "9.1", "205.6 ± 3.8", "7.5", "76.62 ± 0.11"),
}


def load(*p):
    f = os.path.join(R, *p)
    return [json.loads(l) for l in open(f, encoding="utf-8")] if os.path.exists(f) else []


def ms(v, d=1, k=1.0):
    v = [x * k for x in v]
    return "--" if not v else f"{st.mean(v):,.{d}f}" if len(v) == 1 else f"{st.mean(v):,.{d}f} ± {st.stdev(v):,.{d}f}"


def last(recs, key):   # the latest record per key (a rerun replaces the run before)
    out = {}
    for r in recs:
        out[key(r)] = r
    return list(out.values())


def cell(new, old):
    return f"{new} ({old})"


def row_of(r):
    return 3 if r["tiny_comm"] == "keep" else 4 if r["unit_split"] == "idmod" else 5


def p3_wall(r):
    return next(v for k, v in r["phase_seconds"].items() if k.startswith("('phase3"))


def gpu_gb(pk, ds, row=5):
    v = [pk[f"{ds} row{row} seed{s}"]["peak_gpu_mb"] for s in range(3) if f"{ds} row{row} seed{s}" in pk]
    return f"{max(v) / 1000:.1f}" if v else "--"


def peaks(*d):
    return {r["label"]: r for r in load(*d, "peak.jsonl")}


def pipe(*d, row=5, model=None):
    rs = [r for r in load(*d, "pipeline.jsonl") if row_of(r) == row and (model is None or r["model"] == model)]
    return last(rs, lambda r: (r["dataset"], r["max_nodes"], r.get("epochs"), r["seed"]))


def reads(d, f, ds, row):
    return [r["wall_s"] for r in last([r for r in load(*d, f) if r["dataset"] == ds and r["row"] == row],
                                      lambda r: r["seed"])]


def table2():
    L = ["## Table 2: Phase 1 units at C_max = 10,000", "",
         "| Graph | Major units | Minor comm. | Isolated vertices |", "|---|---|---|---|"]
    for ds in DS:
        rs = [r for r in pipe("tableB") if r["dataset"] == ds]
        if not rs:
            continue
        major = rs[-1]["n_units_stage3b"] - 1   # + 1 = the global model
        minor = rs[-1]["n_communities_phase1"] - major - ISOLATED[ds]
        L.append(f"| {NAME[ds]} | {cell(f'{major:,}', OLD_T2[ds][0])} | {cell(f'{minor:,}', f'{OLD_T2[ds][1]:,}')} | "
                 f"{ISOLATED[ds]:,} |")
    return L


def table3():
    rows = [("1", "join", "", "1. Join at read time"), ("2", "mv", "", "2. Default MV"),
            ("3", "hive", "", "3. partitionBy unit"), ("3b", "hive_coarse", "_checks", "3b. Coarse-key Hive (unit id mod B)"),
            ("4", "zorder", "", "4. Z-order"), ("4b", "zorder_2mb", "_checks", "4b. Z-order (2 MB RG)"),
            ("5", "liquid", "", "5. Liquid clustering"), ("5b", "liquid_2mb", "_checks", "5b. Liquid (2 MB RG)"),
            ("6", "merged", "", "6. Ours: bucket merging"), ("7", "merged_rg", "", "7. + sqrt row group"),
            ("8a", "merged_blk", "_8a", "8a. + unit order, no floor"), ("8b", "merged_blk", "", "8b. + unit order, 2 MB floor")]
    csvs = {}
    for ds in DS:
        for sfx in ("", "_checks", "_8a"):
            f = os.path.join(R, "tableA", f"tableA{sfx}_{ds}.csv")
            if os.path.exists(f):
                for r in csv.DictReader(open(f, encoding="utf-8")):
                    csvs[(ds, sfx, r["layout"])] = r
    F = lambda x: float(x) if x not in ("", None) else None  # noqa: E731
    pm = lambda r, k: f"{F(r[k + '_mean']):,.1f} ± {F(r[k + '_std']):.1f}" if r and F(r.get(k + "_mean")) is not None else "--"  # noqa: E731
    L = ["## Table 3: storage layout ablation (coalesced schedule, S3 cost model)", "",
         "| Layout | products Write (s) | Files (<1 MB) | Read GB (ampl.) | Read (s) | arxiv Read (s) | Reddit Read (s) |",
         "|---|---|---|---|---|---|---|"]
    for key, lay, sfx, name in rows:
        p = csvs.get(("ogbn-products", sfx, lay))
        old = OLD_T3[key]
        if p:
            est = "≈" if F(p.get("bin_sample")) and F(p["bin_sample"]) > 1 else ""
            w = "--" if key == "8a" else pm(p, "write_s")
            files = "--" if key == "8a" or F(p.get("files")) is None else f"{int(F(p['files'])):,} ({int(F(p['files_lt_1mb'])):,})"
            gb = f"{F(p['bytes_gb']):,.2f} ({F(p['amplification']):.1f}x)" if F(p.get("bytes_gb")) is not None else "--"
            rd = (f"{est}{F(p['read_s_mean']):,.0f}" if est else pm(p, "read_s"))
        else:
            w = files = gb = rd = "pending"
        small = [pm(csvs.get((d, sfx, lay)), "read_s") if csvs.get((d, sfx, lay)) else "pending"
                 for d in ("ogbn-arxiv", "reddit")]
        L.append(f"| {name} | {cell(w, old[0])} | {cell(files, old[1])} | {cell(gb, old[2])} | {cell(rd, old[3])} | "
                 f"{cell(small[0], old[4])} | {cell(small[1], old[5])} |")
    return L


def table4():
    L = ["## Table 4: node classification (rows 1-2 do not use Phase 1: unchanged)", "",
         "| Method | arxiv acc (%) | Reddit acc (%) | products acc (%) | products Read (s) | Train (s) | Peak GPU (GB) |",
         "|---|---|---|---|---|---|---|"]
    names = {3: "3. Local units only (no macro)", 4: "4. LakeGRL, id mod n units", 5: "5. LakeGRL"}
    pk = peaks("tableB")
    for k in (3, 4, 5):
        rs = pipe("tableB", row=k)
        stg = "stage3a" if k == 3 else "stage3b"
        acc = [ms([r[f"{stg}_node_acc"] for r in rs if r["dataset"] == ds], 2, 100) for ds in DS]
        pr = [r for r in rs if r["dataset"] == "ogbn-products"]
        u, g = reads(("tableB",), "read_units.jsonl", "ogbn-products", str(k)), \
            reads(("tableB",), "read_full.jsonl", "ogbn-products", f"{k} global")
        rd = "--" if not u else f"{st.mean(u):.1f}" + (f" + {st.mean(g):.1f}" if g else "")
        o = OLD_T4[k]
        L.append(f"| {names[k]} | {cell(acc[0], o[0])} | {cell(acc[1], o[1])} | {cell(acc[2], o[2])} | {cell(rd, o[3])} | "
                 f"{cell(ms([p3_wall(r) for r in pr]), o[4])} | {cell(gpu_gb(pk, 'ogbn-products', k), o[5])} |")
    for ds in DS:   # every test vertex must be scored (minor + isolated by the global model)
        for r in pipe("tableB", row=5):
            if r["dataset"] == ds:
                assert r["stage3b_n_test_scored"] == r["n_test_all"], (ds, r["seed"])
    return L


def table5():
    L = ["## Table 5: uncapped vs capped halo, link prediction (M0 full graph rescored on the same units' cross links)", "",
         "| Graph | Halo | Halo rows | Stored GB | Read (s) | Cross AUC random | Cross AUC same-unit | Units | n_cross |",
         "|---|---|---|---|---|---|---|---|---|"]
    halo = {(r["dataset"], r["halo"]): r for r in load("halo", "halo.jsonl")}
    auc = last(load("halo", "halo_auc.jsonl"), lambda r: (r["dataset"], r["halo_rows"], r["seed"]))
    small = {g: min(r["halo_rows"] for r in auc if r["dataset"] == g) for g in {r["dataset"] for r in auc}}
    # the records do not store --halo-budget: the capped run is the one with the smaller halo
    for g in ("reddit-lp", "ogbn-products-lp"):
        for h in ("uncapped", "capped"):
            hr = halo.get((g, h))
            a = [r for r in auc if r["dataset"] == g and (r["halo_rows"] == small[g]) == (h == "capped")]
            o = OLD_T5[(g, h)]
            rows = f"{hr['halo_rows'] / 1e6:.2f}M" if hr else "pending"
            gb = f"{hr['bytes_stored'] / 1e9:.2f}" if hr else "pending"
            rd = f"{hr['read_wall_s']:.1f}" if hr else "pending"
            L.append(f"| {g} | {h} | {cell(rows, o[0])} | {cell(gb, o[1])} | {cell(rd, o[2])} | "
                     f"{cell(ms([r['auc_global_cross'] for r in a], 3), o[3])} | "
                     f"{cell(ms([r['auc_matched_cross'] for r in a], 3), o[4])} | "
                     f"{a[0]['units'] if a else '--'} | {a[0]['n_cross'] if a else '--'} |")
    m0 = load("halo", "m0.jsonl")   # its cross links come from the units, so it is rescored on these
    for g, o in (("reddit-lp", ("0.927", "0.725")), ("ogbn-products-lp", ("0.976", "0.761"))):
        a = [r for r in m0 if r["dataset"] == g]
        L.append(f"| {g} | full graph (M0) | -- | -- | -- | {cell(ms([r['auc_global_cross'] for r in a], 3), o[0])} | "
                 f"{cell(ms([r['auc_matched_cross'] for r in a], 3), o[1])} | -- | {a[0]['n_cross'] if a else '--'} |")
    return L


def table8():
    L = ["## Table 8: backbones, LakeGRL side (Stage 3b alone on the stored view; full-graph cells unchanged)", "",
         "| Dataset | Backbone | LakeGRL acc (%) | Stage 3 (s) | Peak GPU (GB) |", "|---|---|---|---|---|"]
    for ds in DS:
        for m, name in (("sage", "GraphSAGE"), ("gcn", "GCN"), ("gatv2", "GATv2")):
            pk = peaks("backbones", m)
            rs = [r for r in pipe("backbones", m, model=m) if r["dataset"] == ds]
            killed = any(pk.get(f"{ds} row5 seed{s}", {}).get("gpu_full") == 1 for s in range(3))
            o = OLD_T8[(ds, m)]
            if killed:
                acc, s3, gpu = "OOM", "--", "OOM (> 23.5)"
            elif rs:
                acc, s3, gpu = ms([r["stage3b_node_acc"] for r in rs], 2, 100), ms([p3_wall(r) for r in rs]), gpu_gb(pk, ds)
            else:
                acc = s3 = gpu = "pending"
            L.append(f"| {NAME[ds]} | {name} | {cell(acc, o[0])} | {cell(s3, o[1])} | {cell(gpu, o[2])} |")
    pk = peaks("backbones", "gatv2_1worker")
    if pk:
        r = pk.get("reddit row5 seed0", {})
        L += ["", f"Reddit GATv2 with 1 worker: {'OOM (card full)' if r.get('gpu_full') == 1 else r}"]
    return L


def table9():
    L = ["## Table 9: C_max sweep, ogbn-products row 5 (10,000: units/storage/reads = Table 4, Stage 3 = bb sage)", "",
         "| C_max | Major units | Stored MV_unit (GB) | Read units + global (s) | Stage 3 (s) | Peak GPU (GB) | Acc (%) |",
         "|---|---|---|---|---|---|---|"]
    size = {r["tag"]: r for r in load("cmax", "storage.jsonl")}
    ds = "ogbn-products"
    for c in (5000, 10000, 20000, 40000):
        d = ("tableB",) if c == 10000 else ("cmax", f"c{c}")
        s3 = ("backbones", "sage") if c == 10000 else d
        rs = [r for r in pipe(*s3, model="sage") if r["dataset"] == ds and r["max_nodes"] == c]
        units = [r for r in pipe(*d) if r["dataset"] == ds and r["max_nodes"] == c]
        major = ", ".join(f"{u:,}" for u in sorted({r["n_units_stage3b"] - 1 for r in units})) or "pending"
        u, g = reads(d, "read_units.jsonl", ds, "5"), reads(d, "read_full.jsonl", ds, "5 global")
        rd = f"{st.mean(u) + st.mean(g):.1f} ({ms(u)} + {ms(g, 2)})" if u and g else "pending"
        sz = f"{size[f'nk_leiden_c{c}']['mv_unit_bytes'] / 1e9:.2f}" if f"nk_leiden_c{c}" in size else "pending"
        o = OLD_T9[c]
        L.append(f"| {c:,} | {cell(major, o[0])} | {cell(sz, o[1])} | {cell(rd, o[2])} | "
                 f"{cell(ms([p3_wall(r) for r in rs]) if rs else 'pending', o[3])} | {cell(gpu_gb(peaks(*s3), ds), o[4])} | "
                 f"{cell(ms([r['stage3b_node_acc'] for r in rs], 2, 100) if rs else 'pending', o[5])} |")
    return L


if __name__ == "__main__":
    out = ["# Local experiments on the ParallelLeiden T_pi", "",
           "Every cell: new (old). experiments/nk_rerun/run.sh + summary.py; one T_pi per graph reused by every run "
           "(communities/nk_leiden_c10000 of the 3-dataset check). Figure 2: convergence/SUMMARY.md.", ""]
    for f in (table2, table3, table4, table5, table8, table9):
        out += f() + [""]
    text = "\n".join(out)
    print(text)
    open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write(text)
