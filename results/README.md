# Result records behind the paper

The records that produce every result number of the paper: the abstract and introduction, Section 3's storage ratio,
and all of Section 4 (setup, Tables 2-8, Figure 2 and the text), one folder per part of the evaluation.
`MANIFEST.txt` lists where each file was written by the scripts and which records were removed as the paper changed.

Phase 1 is NetworKit's ParallelLeiden. It is multi-threaded and not reproducible run to run, so every run on a
graph reuses one T_pi: the one of the 3-dataset check in `3_halo_and_preproc/phase1_parallel_leiden/`. The
link-prediction graphs and each C_max of the sweep have their own T_pi, computed once; ogbn-papers100M's T_pi is
`papers100M_phase1.jsonl`'s ParallelLeiden run. One sentence of Section 4.7 (four workers on one node vs on four
nodes) rests on two records of the first, single-threaded leidenalg partition, kept in
`4_aws_emr/expA_and_W_sweep/` and `4_aws_emr/node_scaling/`; `verify_numbers.py` marks that check "EARLIER partition".
Every number is the mean ± sample standard deviation (n - 1) over seeds 0-2 or over 3 cold runs, and every record
states its Spark executors x cores (`spark_executors`, `spark_executor_cores`) or its reader count (`procs`).

Recompute every number from these files (Python 3.8+, standard library only):

```bash
python results/verify_numbers.py            # prints OK / DIFF per number and the DIFF count
python results/verify_numbers.py --files    # also lists the files the checks read
```

Table paths inside the records were written on the experiment machines; the user's home folder is shown as
`/home/user` and the code folder on EMR as `/opt/lakegrl/lakegrl-code`. Nothing else in the records was changed.

## 0_datasets: Table 2 (datasets and their Phase 1 units)

| File | Contents |
|---|---|
| `table2_counts.jsonl` | Per graph, from its stored T_pi (`experiments/nk_rerun/table2_counts.py`): communities by core size, major (>= rho = 100), minor (1 < size < rho), isolated (size 1), and that every isolated vertex has degree 0 |
| `dataset_dims.jsonl` | Length of the stored feature vector (`experiments/nk_rerun/dataset_dims.py`) |

|V| and |E| come from `2_tableB_grl/baselines.jsonl` (`n_nodes`, `n_edges_undirected`; `pipeline.jsonl` `n_edges` =
2|E|, the rows of the edge table) and, for ogbn-papers100M, from its EMR records (`n_nodes`, `n_edges` / 2); classes
from `pipeline.jsonl` (`n_classes`).

## 1_tableA_storage: Section 4.2, the storage layout ablation (Table 3)

| File | Contents |
|---|---|
| `write.jsonl` | Write time, files, small files and storage of the 8 layouts on 3 datasets; also the Phase 2 records |
| `read_coalesce.jsonl` | Cold reads with the coalesced schedule, all three graphs (8 layouts x 3 runs) |
| `read.jsonl` | Rows 6-8 of ogbn-products read with a round-robin schedule instead: the redundant downloads of the text |
| `read_coalesce_8a.jsonl`, `write_8a.jsonl` | Row 8a (pure square-root rule, no floor): the reads, and the write of the tables they read |
| `write_8a_x3.jsonl` | Row 8a on ogbn-products written 3 more times (one Spark session each): its write time and files in Table 3 |
| `summary_*.csv` | Not raw: built by `experiments/tableA/summary.py` from the records above and the tables' Parquet metadata (needed for the amplification column) |

Rows 4-5 (Z-order, Liquid clustering) use 3 readers. On ogbn-products they read every tenth work item
(`bin_sample` = 10), and their time and bytes are scaled by 10 (the "~" values).

## 2_tableB_grl: Section 4.3, node classification (Table 4 and its footnote)

| File | Contents |
|---|---|
| `baselines.jsonl` | Rows 1-2: full-graph GraphSAGE and Cluster-GCN (`partition_seconds` = METIS) |
| `pipeline.jsonl` | Rows 3-5: accuracy; Phase 3 wall time = `phase_seconds` `phase3` / `phase3b`. Row 3: `tiny_comm` keep; row 4: `unit_split` idmod; row 5: `unit_split` leiden, `tiny_comm` drop |
| `read_units.jsonl` | Cold read of the units of rows 3-5 (S3 cost model) |
| `read_full.jsonl` | Cold read of rows 1-2 (raw vertex, edge and split tables) and the "+" part of rows 4-5 (stored macro-graph, community map, unit plan) |
| `peak.jsonl` | Peak GPU memory by nvidia-smi, 8 workers sharing the GPU (rows 1-2: one measurement each) |
| `one_worker/` | Rows 3-5, seed 0, one worker: ogbn-products row 5 peaks at 1.7 GB |
| `full_sage_500_epochs.jsonl` | Full-graph GraphSAGE for 500 epochs (footnote) |

## 3_halo_and_preproc: link prediction (Section 4.5, Table 5) and Phase 1

| File | Contents |
|---|---|
| `halo_storage_read.jsonl` | Halo sub-table (Table 5): rows, stored GB, cold read; also the leakage check (0 of the 100,000 held-out link pairs in any stored edge table) |
| `halo_auc.jsonl` | Link prediction cross AUC, 3 seeds x {Reddit, ogbn-products} x {uncapped, capped} |
| `halo_inputs.jsonl` | Phases 1-2 of the link-prediction graphs (their own T_pi) |
| `phase1_parallel_leiden/pipeline.jsonl` | The 3-dataset run whose T_pi every run reuses (Phase 1 and 2 times, seeds 0-2) |
| `phase1_parallel_leiden/papers100M_phase1.jsonl` | ogbn-papers100M Phase 1 on a 64-core node (ParallelLeiden; the earlier leidenalg run for comparison) |

## 4_aws_emr: Section 4.7, Amazon EMR 7.5.0 with the tables on S3

1 x m5.xlarge primary + N x m5.2xlarge core nodes, W = 4N workers (1 core, 4 GB each). Phase 2 runs on EMR from the
uploaded Phase 0 tables and T_pi and writes the unit view to S3; Stage 3b trains on it (10 epochs, seeds 0-2); the
units are read cold by W Spark readers (3 runs).

| File | Contents |
|---|---|
| `e2e/e2e_train.jsonl` | ogbn-products, N = 1, 2, 4, 8 (one cluster, resized): Phase 2 (`phase_seconds` `phase2`, seeds 0-2) and Stage 3b (`phase3b`, `stage3b_node_acc`) of row 5 (LakeGRL) and row 4 (id mod n), `spark_executors` = W |
| `e2e/e2e_read.jsonl` | The units each N's Phase 2 wrote, read cold from S3 by W readers, 3 runs |
| `e2e/expA_read.jsonl` | Reads on real S3 (N = 4, 16 readers, 3 cold runs): Table 3's rows 8b, 7, 2, 3, 1 and 5 (Liquid: 3 readers, every tenth work item) |
| `e2e/counts_local_nk.jsonl`, `upload_check.jsonl`, `logs/smoke-nk.log` | The 22 uploaded inputs: same files and sizes on S3 as locally, and Spark on EMR counts the same rows |
| `papers100M/N4/`, `papers100M/N8/` | ogbn-papers100M on 4 and 8 core nodes: Phase 2 (`p100m_phase2.jsonl`, one run), cold reads of the whole view (`p100m_read.jsonl`, 3 runs), Stage 3b with the macro-graph cap of 1,000 super-nodes per unit (`p100m_train.jsonl`, seeds 0-2), S3 sizes, and the YARN container-log scans (no OOM, lost executor or failed task) |
| `papers100M/label_breakdown.jsonl` | Training labels per unit and accuracy by label count (`experiments/aws/label_breakdown.py`), from the per-unit records in `papers100M/units/` (papers100M N = 4 and ogbn-products, seed 0) |
| `papers100M/counts_local_p100m.jsonl`, `upload_check.jsonl` | The 4 uploaded ogbn-papers100M inputs: the row counts Spark on EMR must find (the `smoke-p100m` logs), and the same files and sizes on S3 as locally |
| `papers100M/s3b_check.jsonl` | ogbn-products Stage 3b with and without the macro-graph cap and the lean path (`experiments/aws/check_s3b_same.py`): identical units and accuracy (its 633 super-nodes are below the cap) |
| `papers100M/p2_check.jsonl`, `macro_check.jsonl` | The code of the papers100M runs (no broadcast hints in the halo cap and the macro-graph) writes the same Phase 2 tables and macro-graph on ogbn-products as the code of the other runs (`check_p2_same.py`, `check_macro_nobcast.py`) |
| `expA_and_W_sweep/expB_train.jsonl`, `node_scaling/nodes_train.jsonl` | EARLIER partition (leidenalg): four workers on 4 nodes vs on one node, for the one sentence that compares them |
| `*/logs/`, `*/SUMMARY.md` | Step logs, and the tables as first summarized |

## layout_checks: Table 3 rows 3b-5b

Coarse-key Hive (unit id mod B, B = the directory count of rows 6-8: 634, 61, 64) and Z-order / Liquid clustering
with 2 MB row groups on all three graphs, written from the same Phase 2 rows and read with the same work items as
rows 1-8, all read in full with 20 readers. Also the row-group sizes. `layout_checks/README.md` lists the files.

## lp_m0: the "full graph (M0)" rows of Table 5

Full-graph GraphSAGE link prediction, 3 seeds x {Reddit, ogbn-products}, with the same test links and settings as the
halo rows. `lp_m0/README.md` has the details.

## backbones: GraphSAGE, GCN and GATv2 on one stored view (Table 6)

Each backbone trained by Stage 3b alone on the stored Phase 2 view of Table 4 row 5 (C_max = 10,000), against the
same layers on the full graph, 3 graphs x 3 seeds on one 24 GB GPU; OOM where the card fills. `backbones/README.md`
has the setup and the table.

## cmax_sweep: C_max = 5,000 to 40,000 on ogbn-products (Table 7)

Table 4 row 5 at C_max = 5,000, 20,000 and 40,000 (Phases 1-2 rerun): units, stored MV_unit, cold read, Stage 3,
peak GPU and accuracy; the 10,000 row is Table 4's view. `cmax_sweep/README.md` has the setup and the table.

## convergence: Figure 2

Test accuracy against wall-clock seconds (load + train) for E = 1 to 100 epochs, full-graph GraphSAGE vs LakeGRL
GraphSAGE on ogbn-products (and Reddit), seeds 0-2. `convergence/README.md` has the files.
