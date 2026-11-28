# Result records behind the paper

Only the records that produce the numbers of Section 4 (Tables 2-7 and their text), in one folder per subsection;
`layout_checks/` and `lp_m0/` hold rows that were added to Tables 3 and 5 later; `backbones/` and `cmax_sweep/`
hold the backbone comparison (GraphSAGE, GCN, GATv2) and the C_max sweep.
`MANIFEST.txt` lists where each file was written by the scripts and which superseded records were left out.

Phase 1 is NetworKit's ParallelLeiden. It is multi-threaded and not reproducible run to run, so every run on a
graph reuses one T_pi: the one of the 3-dataset check in `3_halo_and_preproc/phase1_parallel_leiden/`. The
link-prediction graphs and each C_max of the sweep have their own T_pi, computed once. A few records that only
back text, not tables, are from the first, single-threaded leidenalg partition and were not rerun:
`2_tableB_grl/one_worker/` and `community_id/`, `3_halo_and_preproc/phase12_timing_*`, and `4_aws_emr/`. `verify_numbers.py` marks their checks "earlier T_pi".
Every number is the mean ± sample standard deviation (n - 1) over seeds 0-2 or over 3 cold runs, and every record
states its Spark executors x cores (`spark_executors`, `spark_executor_cores`) or its reader count (`procs`).

Recompute every number of Section 4 from these files (Python 3.8+, standard library only):

```bash
python results/verify_numbers.py      # prints OK / DIFF per number; ends with "0 DIFF"
```

Table paths inside the records were written on the experiment machines; the user's home folder is shown as
`/home/user` and the code folder on EMR as `/opt/lakegrl/lakegrl-code`. Nothing else in the records was changed.

Table 2 (datasets and Phase 1 units, Section 4 setup) comes from these records too: |V| and |E| from
`2_tableB_grl/baselines.jsonl` (`n_nodes`, `n_edges_undirected`; `pipeline.jsonl` `n_edges` = 2|E|, the rows of the
edge table), classes from `pipeline.jsonl`, features from `3_halo_and_preproc/halo_auc.jsonl` (ogbn-arxiv: 128, the
dataset's own), units from the Phase 2 records of `1_tableA_storage/write.jsonl`, isolated vertices = |V| minus the
vertices with an edge (`nodes` of `3_halo_and_preproc/phase1_parallel_leiden/compare.jsonl`).

## 1_tableA_storage: Section 4.1, the storage layout ablation (Table 3)

| File | Contents |
|---|---|
| `write.jsonl` | Write time, files, small files and storage of the 8 layouts on 3 datasets |
| `read_coalesce.jsonl` | Cold reads with the coalesced schedule, all three graphs (8 layouts x 3 runs) |
| `read.jsonl` | Rows 6-8 of ogbn-products read with the first (round-robin) schedule: the "before coalescing" numbers of the text |
| `read_coalesce_8a.jsonl`, `write_8a.jsonl` | Row 8a (pure square-root rule, no floor): the reads, and the write of the tables they read |
| `write_8a_x3.jsonl` | Row 8a on ogbn-products written 3 more times (one Spark session each): its write time and files in Table 3 |
| `rowgroup_floor_sweep/` | Row-group floor 0/2/4/8/16 MB on ogbn-products (GETs 30,706 -> 4,958, read 41.4 -> 28.8 s at 2 MB) |
| `unit_counts.jsonl` | Units (isolated vertices not counted) and units under 100 core vertices in each T_pi of the C_max sweep (Table 9), for "Why the tail and not C_max" |
| `summary_*.csv` | Not raw: built by `experiments/tableA/summary.py` from the records above and the tables' Parquet metadata (needed for the amplification column) |

Rows 4-5 (Z-order, Liquid clustering) use 3 readers: a single reader of these layouts needs up to 7.2 GB. On
ogbn-products they read every tenth work item (`bin_sample` = 10), and their time and bytes are scaled by 10.

## 2_tableB_grl: Section 4.2, node classification (Table 4, its footnote, the community-ID paragraph)

| File | Contents |
|---|---|
| `baselines.jsonl` | Rows 1-2: full-graph GraphSAGE and Cluster-GCN (`partition_seconds` = METIS) |
| `pipeline.jsonl` | Rows 3-5: accuracy; Stage 3 wall time = `phase_seconds` `phase3` / `phase3b`. Row 3: `tiny_comm` keep; row 4: `unit_split` idmod; row 5: `unit_split` leiden, `tiny_comm` drop |
| `read_units.jsonl` | Cold read of the units of rows 3-5 (S3 cost model) |
| `read_full.jsonl` | Cold read of rows 1-2 (raw vertex, edge and split tables) and the "+ global" part of rows 4-5 (stored macro-graph, community map, unit plan) |
| `peak.jsonl` | Peak GPU memory by nvidia-smi, 8 workers sharing the GPU |
| `one_worker/` | Earlier T_pi: rows 3-5, seed 0, one worker: ogbn-products row 5 peaks at 1.6 GB |
| `full_sage_500_epochs.jsonl` | Full-graph GraphSAGE for 500 epochs (footnote) |
| `community_id/` | Earlier T_pi: full-graph GraphSAGE + a learned 16-dim embedding of the Phase 1 community, 3 seeds x 3 datasets, and its GPU peak |

## 3_halo_and_preproc: Section 4.3, one view for two tasks and the one-time cost

| File | Contents |
|---|---|
| `halo_storage_read.jsonl` | Halo sub-table (Table 5): rows, stored GB, cold read; also the leakage check (0 of the 100,000 held-out link pairs in any stored edge table) |
| `halo_auc.jsonl` | Link prediction cross AUC, 3 seeds x {Reddit, ogbn-products} x {uncapped, capped} |
| `halo_inputs.jsonl` | Phases 1-2 of the link-prediction graphs (their own T_pi) |
| `phase1_parallel_leiden/` | Phase 1 with ParallelLeiden: `compare.jsonl` (community detection, leidenalg vs ParallelLeiden at 1/8/20 threads, all three graphs), `pipeline.jsonl` (the 3-dataset check, seeds 0-2: Phases 1-2 times, the T_pi every run reuses), `papers100M_phase1.jsonl` (ogbn-papers100M Phase 1 on a 64-core node, leidenalg vs ParallelLeiden) |
| `phase12_timing_parallel_split.jsonl` | Earlier T_pi: Phases 1-2 with the 8-process recursive split (ogbn-products: Phase 1 1,354.7 s, Phase 2 427.5 s) |
| `phase12_timing_sequential_split.jsonl` | Earlier T_pi: the same with the sequential split |

## 4_aws_emr: Section 4.4, Amazon EMR 7.5.0 with the tables on S3

`e2e/` is the end-to-end run on the ParallelLeiden partition: 1 x m5.xlarge primary + N x m5.2xlarge core nodes,
N = 1, 2, 4, 8 by resizing one cluster, W = 4N workers (1 core, 4 GB). Phase 2 runs on EMR from the uploaded Phase 0
tables and T_pi and writes the unit view to S3; Stage 3b trains on it (10 epochs, seeds 0-2); the run's units are
read cold by W Spark readers (3 runs). The other folders are from the earlier partition (Phase 2 not on EMR).

| File | Contents |
|---|---|
| `e2e/e2e_train.jsonl` | Rows 5 (LakeGRL) and 4 (id mod n) at every N: Phase 2 (`phase_seconds` `phase2`, `phase2_steps`; row 5 seeds 0-2, row 4 seed 0) and Stage 3b (`phase3b`, `stage3b_node_acc`; seeds 0-2), `spark_executors` = W |
| `e2e/e2e_read.jsonl` | The units each N's Phase 2 wrote, read cold from S3 by W readers, 3 runs |
| `e2e/expA_read.jsonl` | Table 6 on the new partition (N = 4, 16 readers, 3 cold runs): Table 3's rows 8b, 7, 2, 3, 1 and 5 (Liquid: 3 readers, every tenth work item) |
| `e2e/lp_phase2.jsonl` | Table 5's Phase 2 on EMR (ogbn-products-lp, N = 4) |
| `e2e/counts_local_nk.jsonl`, `upload_check.jsonl`, `logs/smoke-nk.log` | The 22 uploaded inputs: same files and sizes on S3 as locally, and Spark on EMR counts the same rows |
| `e2e/logs/`, `e2e/SUMMARY.md` | Step logs, and the tables as first summarized |
| `expA_and_W_sweep/expA_read.jsonl` | Earlier partition: cold reads on real S3 (superseded by `e2e/expA_read.jsonl`) |
| `expA_and_W_sweep/expB_read.jsonl`, `expB_train.jsonl` | Earlier partition: W = 1 to 16 workers on 4 nodes (text: 11.79x training, 13.23x read) |
| `expA_and_W_sweep/counts_local.jsonl`, `logs/smoke.log` | Spark on EMR counts the same rows as locally for all 27 tables |
| `node_scaling/nodes_read.jsonl`, `nodes_train.jsonl` | Earlier partition (superseded by `e2e/`): 1, 2, 4 and 8 core nodes x 4 workers (Table 7; N = 8 on a second cluster): cold reads (3 runs) and Stage 3, 10 epochs, seeds 0-2 |
| `*/logs/`, `*/SUMMARY.md` | Step logs, and the tables as first summarized |

## layout_checks: Table 3 rows 3b-5b

Coarse-key Hive (unit id mod B, B = the directory count of rows 6-8: 634, 61, 64) and Z-order / Liquid clustering
with 2 MB row groups on all three graphs, written from the same Phase 2 rows and read with the same work items as
rows 1-8, all read in full with 20 readers. Also the row-group sizes of rows 4-5 (1 file per table, default row
groups). `layout_checks/README.md` lists the files.

## lp_m0: the "full graph (M0)" rows of Table 5

Full-graph GraphSAGE link prediction, 3 seeds x {Reddit, ogbn-products}, with the same test links and settings as the
halo rows. `lp_m0/README.md` has the details.

## backbones: GraphSAGE, GCN and GATv2 on one stored view

Each backbone trained by Stage 3b alone on the stored Phase 2 view of Table 4 row 5 (C_max = 10,000), against the
same layers on the full graph, 3 graphs x 3 seeds on one 24 GB GPU; OOM where the card fills. `backbones/README.md`
has the setup and the table.

## cmax_sweep: C_max = 5,000 to 40,000 on ogbn-products

Table 4 row 5 at C_max = 5,000, 20,000 and 40,000 (Phases 1-2 rerun): units, stored MV_unit, cold read, Stage 3,
peak GPU and accuracy; the 10,000 row is Table 4's view. `cmax_sweep/README.md` has the setup and the table.

## convergence: Figure 2

Test accuracy against wall-clock seconds (load + train) for E = 1 to 100 epochs, full-graph GraphSAGE vs LakeGRL
GraphSAGE on ogbn-products and Reddit, seeds 0-2. `convergence/README.md` has the files.
