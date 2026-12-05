# LakeGRL: Topology-Aware Lakehouse Storage and Disaggregated Execution for Scalable GNN Training

LakeGRL trains graph neural networks on graphs stored as Delta Lake tables on a cloud object store. Storage and
compute are separate: the graph and everything derived from it are transactional tables, and training runs on
stateless workers that read these tables and do not exchange data with each other.

## Pipeline

| Stage | What it does | Code |
|---|---|---|
| Phase 0 | Writes the raw tables: vertices with features and labels (T_V), edges (T_E) and the split (T_S). For link prediction, the validation and test edges are held out here, before Phase 1. | `phases/phase0_ingestion.py`, `scripts/run_local_pipeline.py` |
| Phase 1 | Bounded recursive Leiden with NetworKit's ParallelLeiden (`--alg nk_leiden`). ParallelLeiden runs once on the whole graph; every community with more than C_max/2 core vertices (5,000 for C_max = 10,000) is split again by ParallelLeiden on its own edges, and the resolution is doubled when a piece does not split. `--alg leiden` does the same with single-threaded leidenalg. | `phases/phase1_community.py` |
| Phase 2 | Writes the unit view MV_unit (each unit's core vertices, its degree-capped 1-hop halo and its edges) in the topology-aware layout: one partition per major unit, minor units packed into shared buckets, rows sorted by unit, square-root row groups with a 2 MB floor. The same pass writes the macro-graph view MV_macro (super-nodes, super-edges, minor vertices) and the unit plan. | `phases/phase2_subgraph.py`, `utils/partition_layout.py`, `utils/macro_graph.py` |
| Stage 3 | Packs consecutive minor units into coalesced work items, reads each one with contiguous range reads, and trains the two-level CaaN model: Global GRL on the stored macro-graph and Local GRL on every major unit, with the other communities as super-nodes. | `phases/phase3b_caan.py` |

Every model uses the training setting `TRAIN` in `experiment_config.py` (100 epochs, lr 0.01, weight decay 5e-4,
2 layers, hidden size 256, dropout 0.5).

## Setup

The local runs use Python 3.11, OpenJDK 17, Spark 3.5 and Delta Lake 3.2, as on Amazon EMR 7.5.0. The exact
package versions are in `requirements-local.txt`; GPU training uses the CUDA 12.8 build of PyTorch.

The code imports the repository as the package `pipeline`, a symlink to the repository root. `scripts/wsl_run.sh`
runs a command in the micromamba environment `lakegrl` (`~/mamba/envs/lakegrl`) with this symlink, Java and Spark set
up, and writes the Delta tables under `$LAKEGRL_STORE` (default `~/lakegrl/store`). On Windows, run it in WSL.

Phase 0 reads the raw datasets from `$DATA_ROOT/raw` (default `/mnt/c/data/raw`): the OGB graphs in `ogb/` (the
`ogb` package downloads them there on first use) and Reddit as the DGL-format `reddit/reddit_data.npz` and
`reddit/reddit_graph.npz`. Phase 1's optional METIS mode (`phases/metis_runner.py`) also needs DGL; the paper does
not use it.

LakeGRL on one dataset (`ogbn-arxiv`, `reddit` or `ogbn-products`), as in Table B row 5:

```bash
bash scripts/wsl_run.sh python scripts/run_local_pipeline.py --dataset ogbn-arxiv --alg nk_leiden \
  --unit-split leiden --tiny-comm drop --c-max 10000 \
  --p2-layout hive_merged --p2-rg-floor-mb 2 --p2-one-file --device cuda --seed 0
```

## Experiments in the paper

Every result in `results/` is on the ParallelLeiden partition. ParallelLeiden is multi-threaded and not reproducible
run to run, so Phase 1 runs once per graph (`experiments/nk_leiden/run.sh`, which also compares it with leidenalg)
and every experiment reuses that T_pi (`--reuse-phase1`); the link-prediction graphs and each C_max of the sweep get
their own, once. `experiments/nk_rerun/run.sh <step>` runs the experiments on the store `~/lakegrl/store_nk` and
writes to `results/nk_rerun/`; `results/MANIFEST.txt` maps those files to the folders of `results/`. In the code, the
storage layout ablation is "Table A" (`experiments/tableA/`, Table 3 of the paper) and node classification is
"Table B" (`experiments/tableB/`, Table 4). Every timed local read goes through an S3 cost model (20 ms + 80 MB/s per
GET) with the page cache dropped first. `<ds>` is `ogbn-arxiv`, `reddit` or `ogbn-products`.

```bash
bash experiments/nk_leiden/run.sh                  # Phase 1 on the three graphs, leidenalg vs ParallelLeiden
bash experiments/nk_rerun/run.sh prep              # Phase 0 tables of the link-prediction graphs
# Section 4.2, Table 3: rows 1-8b and 3b-5b (3 writes, 3 coalesced cold reads each), row 8a
bash experiments/nk_rerun/run.sh tableA <ds>
bash experiments/nk_rerun/run.sh row8a-r3          # row 8a written 3 times (ogbn-products)
bash experiments/nk_rerun/run.sh rr-read           # rows 6-8 with the first (round-robin) schedule
# Section 4.3, Table 4: rows 3-5 (seeds 0-2, cold reads, GPU peaks), one worker (seed 0)
bash experiments/nk_rerun/run.sh tableB <ds>
bash experiments/nk_rerun/run.sh one-worker <ds>
# Section 4.5, Table 5: Phases 1-2 of the link-prediction graphs, halo storage and read, cross AUC, full graph (M0)
bash experiments/nk_rerun/run.sh halo-inputs; bash experiments/nk_rerun/run.sh halo-table
bash experiments/nk_rerun/run.sh halo-auc; bash experiments/nk_rerun/run.sh halo-m0
# Backbones (Table 6), C_max sweep (Table 7), convergence (Figure 2)
bash experiments/nk_rerun/run.sh bb <ds> <sage|gcn|gatv2> [workers]
bash experiments/nk_rerun/run.sh cmax <5000|10000|20000|40000>
bash experiments/nk_rerun/run.sh cv <ogbn-products|reddit>
CV_DIR=results/nk_rerun/convergence bash scripts/wsl_run.sh python experiments/convergence/plot.py
python experiments/nk_rerun/summary.py             # every table as "new (old)"
```

Rows 1-2 of Table 4 do not use Phase 1: `experiments/baselines/node_baselines.py` (full-graph GraphSAGE,
Cluster-GCN), run by `bash experiments/tableB/run.sh <ds>`; the 500-epoch footnote is
`node_baselines.py --dataset <ds> --method full --cache ~/lakegrl/store/<ds>/tableB_full --device cuda --epochs 500`.
The full-graph backbones of Table 6 are `node_baselines.py --model gcn|gatv2`, and Figure 2's full-graph curve is
`experiments/convergence/run.sh`. ogbn-papers100M's Phase 0 is `experiments/papers100M/ingest_raw.py`; its Phase 1
is `run_local_pipeline.py` with Table B row 5's flags and `--alg nk_leiden` on one 64-core node, stopped when
Phase 2 starts (Phase 2 runs on EMR).

**Section 4.7, Amazon EMR.** `experiments/aws/README.md` lists the steps: upload the inputs
(`experiments/aws/upload.sh tables-nk`, then `code`), create the cluster with `scripts/emr_cluster.sh`, then run
`experiments/aws/run.sh smoke-nk`, `e2e N` for N = 1, 2, 4, 8 core nodes (resizing the cluster between them),
`expA-nk` and `lp-p2 N`; `experiments/aws/summary_e2e.py` builds the tables. ogbn-papers100M: `upload.sh tables-p100m`,
then on N = 4 and 8 core nodes `smoke-p100m N`, `p100m-p2 N`, `p100m-p3 S N` for seeds 0-2 and `p100m-read N`;
`experiments/aws/summary_p100m.py` builds its summary. Stage 3b caps the macro-graph at 1,000 super-nodes per unit
(`run_local_pipeline.py --macro-cap`, default 1,000); ogbn-arxiv, Reddit and ogbn-products are below the cap.

## Results

`results/` holds the records behind every number of Section 4, one folder per subsection. `results/README.md` says
which file feeds which table, and `python results/verify_numbers.py` recomputes every number and compares it with
the paper's text.
