#!/usr/bin/env python3
"""
Convergence curves of experiments/convergence/run.sh: test accuracy against wall-clock seconds incl. data loading per
epoch budget E, mean ± sample std over seeds 0-2. x = load + train. Load is one fixed cost per method and dataset (its
mean over all runs; per-run read times vary by ~10 s and would make the curve zigzag): full graph load_seconds (the
cached tensors; the one-time Delta export is not counted), LakeGRL stage3b_read_s (the stored view). Train: full graph
train_seconds; LakeGRL Stage 3b wall (phase_seconds phase3b) minus its read.

    python experiments/convergence/plot.py      # writes results/convergence/convergence.{png,pdf}, SUMMARY.md
"""
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = os.environ.get("CV_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "convergence")
DS = {"ogbn-products": "ogbn-products", "reddit": "Reddit"}


def load(f):
    p = os.path.join(R, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def curves(ds):
    """{method: {E: [(load s, train s, acc %), ...]}}"""
    c = {"Full-graph GraphSAGE": {}, "LakeGRL GraphSAGE": {}}
    for r in load("full.jsonl"):
        if r["dataset"] == ds and r["baseline"] == "full_graph_sage":
            c["Full-graph GraphSAGE"].setdefault(r["train"]["epochs"], []).append(
                (r["load_seconds"], r["train_seconds"], 100 * r["test_acc"]))
    for r in load("pipeline.jsonl"):
        if r["dataset"] == ds and r["model"] == "sage":
            s3 = next(v for k, v in r["phase_seconds"].items() if k.startswith("('phase3b'"))
            c["LakeGRL GraphSAGE"].setdefault(r["epochs"], []).append(
                (r["stage3b_read_s"], s3 - r["stage3b_read_s"], 100 * r["stage3b_node_acc"]))
    return c


def ms(v, d):
    return f"{st.mean(v):.{d}f}" + (f" ± {st.stdev(v):.{d}f}" if len(v) > 1 else "")


fig, axes = plt.subplots(1, len(DS), figsize=(5.2 * len(DS), 3.8))
md = ["# Convergence: test accuracy vs wall-clock seconds incl. data loading", "",
      "One run per epoch budget E, seeds 0-2 (mean ± sample std). x = load + train, load = the method's mean over all "
      "its runs. Full graph: load_seconds (cached tensors; one-time Delta export not counted) + train_seconds. LakeGRL: "
      "stage3b_read_s (stored view, 8 workers) + Stage 3b wall minus read. experiments/convergence/run.sh, plot.py.", ""]
NL = chr(10)
STYLE = {"Full-graph GraphSAGE": ("#1f77b4", "o"), "LakeGRL GraphSAGE": ("#d62728", "s")}
for ax, (ds, name) in zip(axes, DS.items()):
    md += [f"## {name}", "", "| E | Full-graph load + train s | Full-graph acc (%) | LakeGRL load + train s | "
           "LakeGRL acc (%) |", "|---|---|---|---|---|"]
    c = curves(ds)
    load_s = {m: st.mean(l for v in pts.values() for l, _, _ in v) for m, pts in c.items()}
    for m, pts in c.items():
        es = sorted(pts)
        short = [e for e in es if len(pts[e]) != 3]
        if short:
            print(f"warning: {name} {m}: E = {short} do not have 3 seeds")
        x = [load_s[m] + st.mean(t for _, t, _ in pts[e]) for e in es]
        y = [st.mean(a for _, _, a in pts[e]) for e in es]
        yerr = [st.stdev(a for _, _, a in pts[e]) if len(pts[e]) > 1 else 0 for e in es]
        col, mk = STYLE[m]
        ax.errorbar(x, y, yerr=yerr, color=col, marker=mk, ms=5, capsize=2, lw=1.8, label=m)
    for e in sorted(set(c["Full-graph GraphSAGE"]) | set(c["LakeGRL GraphSAGE"])):
        cell = [(f"{load_s[m]:.1f} + " + ms([t for _, t, _ in c[m][e]], 1), ms([a for _, _, a in c[m][e]], 2))
                if e in c[m] else ("--", "--") for m in c]
        md.append(f"| {e} | {cell[0][0]} | {cell[0][1]} | {cell[1][0]} | {cell[1][1]} |")
    md += ["", "Load: " + ", ".join(f"{m} {v:.1f} s" for m, v in load_s.items()), ""]
    ax.set(title=name, xlabel="Wall-clock time incl. data loading (s)", ylabel="Test accuracy (%)", xlim=(0, None))
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.92))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(R, f"convergence.{ext}"), dpi=200)
open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write(NL.join(md) + NL)
print(NL.join(md))
