#!/usr/bin/env python3
"""
Tables of the EMR end-to-end run (experiments/aws/run.sh e2e / expA-nk / lp-p2) from
results/aws/e2e: Phase 2 and Stage 3b on N = 1, 2, 4, 8 core nodes (W = 4N workers), the cold unit reads, Table 6 on
the ParallelLeiden partition (incl. row 7), and Table 5's Phase 2. Mean ± sample std; speedups vs N = 1.

    python experiments/aws/summary_e2e.py            # -> results/aws/e2e/SUMMARY.md
"""
import json
import os
import statistics as st

R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results", "aws", "e2e")


def load(f):
    p = os.path.join(R, f)
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip().startswith("{")] if os.path.exists(p) else []


def ph(r, p):
    return next((v for k, v in r["phase_seconds"].items() if k.startswith(f"('{p}'")), None)


def ms(v, d=1):
    return f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}" if len(v) > 1 else (f"{v[0]:.{d}f}" if v else "--")


tr = load("e2e_train.jsonl")
rd = load("e2e_read.jsonl")
row = lambda r: "4" if r["unit_split"] == "idmod" else "5"  # noqa: E731
L = ["# EMR end-to-end run, ogbn-products (ParallelLeiden partition)", "",
     "1 x m5.xlarge primary + N x m5.2xlarge core nodes, W = 4N workers (1 core, 4 GB each). Phase 2 on EMR from the "
     "uploaded Phase 0 tables and T_pi; Stage 3b 10 epochs on the view Phase 2 wrote; reads = the run's units read cold "
     "from S3 by W Spark readers. Row 5 = LakeGRL, row 4 = id mod n.", ""]
for r_ in ("5", "4"):
    L += [f"## Row {r_}", "", "| N | W | Phase 2 (s) | P2 speedup | Stage 3b (s) | S3b speedup | Read (s) | Read GB | GETs | Acc (%) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    base = {}
    for n in (1, 2, 4, 8):
        w = 4 * n
        t = [r for r in tr if row(r) == r_ and r["spark_executors"] == w]
        p2 = [ph(r, "phase2") for r in t if not r.get("stage3_only") and ph(r, "phase2")]
        s3 = [ph(r, "phase3b") for r in t]
        ac = [r["stage3b_node_acc"] * 100 for r in t]
        rr = [r for r in rd if str(r["row"]) == r_ and r["spark_executors"] == w]   # as nodes_read.jsonl
        if not t:
            continue
        if n == 1:
            base = {"p2": st.mean(p2) if p2 else None, "s3": st.mean(s3)}
        sp = lambda b, v: f"{b / st.mean(v):.2f}" if b and v else "--"  # noqa: E731
        L.append(f"| {n} | {w} | {ms(p2)} | {sp(base['p2'], p2)} | {ms(s3)} | {sp(base['s3'], s3)} | "
                 f"{ms([r['wall_s'] for r in rr])} | {st.mean(r['bytes'] for r in rr) / 1e9:.2f} | "
                 f"{round(st.mean(r['gets'] for r in rr)):,} | {ms(ac, 2)} |" if rr else
                 f"| {n} | {w} | {ms(p2)} | {sp(base['p2'], p2)} | {ms(s3)} | {sp(base['s3'], s3)} | -- | -- | -- | {ms(ac, 2)} |")
    L.append("")
ea = {}
for r in load("expA_read.jsonl"):
    ea.setdefault(r["layout"], []).append(r)
L += ["## Table 6 on the new partition: cold reads on real S3, N = 4 (16 readers; Liquid 3 readers, every 10th work item, x10)", "",
      "| Layout | Read (s) | GETs | GB | check |", "|---|---|---|---|---|"]
for lay, name in (("join", "1. Join"), ("mv", "2. Default MV"), ("hive", "3. partitionBy"), ("liquid", "5. Liquid"),
                  ("merged_rg", "7. + sqrt row group"), ("merged_blk", "8b. Ours")):
    v = ea.get(lay, [])
    if not v:
        continue
    k = v[0].get("bin_sample", 1)
    L.append(f"| {name} | {ms([r['wall_s'] * k for r in v]) if k == 1 else '≈' + format(st.mean(r['wall_s'] for r in v) * k, ',.0f')} | "
             f"{('≈' if k > 1 else '') + format(round(st.mean(r['gets'] for r in v)) * k, ',')} | "
             f"{('≈' if k > 1 else '') + format(st.mean(r['bytes'] for r in v) * k / 1e9, ',.2f')} | "
             f"{','.join(sorted({r['check_md5'][:8] for r in v}))} |")
lp = load("lp_phase2.jsonl")
if lp:
    L += ["", f"## Table 5 Phase 2 on EMR (ogbn-products-lp, N = 4, W = 16): {ph(lp[-1], 'phase2'):.1f} s"]
open(os.path.join(R, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
