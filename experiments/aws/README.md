# AWS validation (Section 4.7)

One EMR cluster (emr-7.5.0, us-east-1): 1 x m5.xlarge primary + 4 x m5.2xlarge core nodes, at most 6 h and $20,
idle auto-termination 30 min, terminated when the runs are done. No Phase 1-2 on AWS: the verified local
ogbn-products tables are uploaded first. Results go to `results/aws/`.

| Step | Where | Command |
|---|---|---|
| 1. Local reference counts | WSL | `bash scripts/wsl_run.sh python experiments/aws/check_upload.py --root ~/lakegrl --spark 'local[8]' > results/aws/counts_local.jsonl` |
| 2. Upload tables (~16 GB) | WSL | `bash experiments/aws/upload.sh tables` |
| 3. Check the upload | WSL | `bash scripts/wsl_run.sh python experiments/aws/check_upload.py --root s3://us-east-1-s3-gnn/LakeGRL --local ~/lakegrl` |
| 4. Upload the code | WSL | `bash experiments/aws/upload.sh code` |
| 5. Create the cluster | WSL | see `scripts/emr_cluster.sh` (MASTER_TYPE, TYPE, IDLE, CONFIGS, BOOTSTRAP, CODE, KEY, SUBNET) |
| 6. Smoke test | primary | `cd /opt/lakegrl/lakegrl-code && bash experiments/aws/run.sh smoke` |
| 7. Experiment A | primary | `bash experiments/aws/run.sh expA` |
| 8. Experiment B | primary | `bash experiments/aws/run.sh expB-read`, then `bash experiments/aws/run.sh expB-train` (W = 16, 8, 4, 2, then 1) |
| 9. Save, terminate | primary, then WSL | `bash experiments/aws/run.sh save`; `scripts/emr_cluster.sh terminate <id>`; copy `s3://.../results/aws` back |

On the primary, set `LOCAL_ROOT` to the table root of the machine that wrote and uploaded the tables (for
example `/home/<user>/lakegrl`): the Table B work files record table paths under it, and `run.sh` maps them to S3.

Exp A: Table A rows 1 (join), 2 (MV), 3 (partitionBy, 58,373 files), 5 (Liquid; Z-order uploaded as a fallback) and
8b (1,222 files), coalesced schedule, 3 cold runs, 16 readers (one Spark task each, 4 per core node), Liquid 3 readers
on every 10th bin as in Table A. Exp B: Table B rows 5 (LakeGRL full) and 4 (id mod n), W executors x 1 core x 4 GB,
1 torch thread, 10 epochs, seed 0; cold reads with W readers, 3 runs. GETs and bytes are counted by the reader as in
Table A (ranged GETs; HEAD and LIST not counted); each reader reads the footers of the files it opens, so the counts
grow a little with the number of readers.

Local checks: Spark readers read the same rows as Table A (arxiv checksum 6f0bd443, products 7c6cd7d4) with
the same GETs and bytes as the process pool at the same reader count; products row 8b through the emulator: 16 Spark
readers 9.7-10.0 s vs 16 processes 9.2-9.3 s. `--stage3-only` trains Stage 3b on the stored arxiv tables (54.4 % at
10 epochs; Phase 1-2 skipped).

## End-to-end run on the ParallelLeiden partition (results/aws/e2e)

The same cluster types, N = 1, 2, 4, 8 core nodes by resizing one cluster, W = 4N workers. This time Phase 2 runs on
EMR: only the Phase 0 tables, the ParallelLeiden T_pi and Table 3's layouts are uploaded (~15 GB, under
`$P/nk`, a mirror of the local table root).

| Step | Where | Command |
|---|---|---|
| 1. Local reference counts | WSL | `bash scripts/wsl_run.sh python experiments/aws/check_upload.py --set nk --root ~/lakegrl --spark 'local[8]' > results/aws/e2e/counts_local_nk.jsonl` |
| 2. Upload the inputs | WSL | `bash experiments/aws/upload.sh tables-nk` |
| 3. Check the upload | WSL | `bash scripts/wsl_run.sh python experiments/aws/check_upload.py --set nk --root s3://us-east-1-s3-gnn/LakeGRL/nk --local ~/lakegrl` |
| 4. Upload the code, create the cluster (1 core node) | WSL | as steps 4-5 above |
| 5. Smoke test | primary | `bash experiments/aws/run.sh smoke-nk` (EMR's row counts of the 22 inputs = step 1) |
| 6. Phase 2 + Stage 3b | primary | `bash experiments/aws/run.sh e2e N` for N = 1, then resize to 2, 4, 8 (`scripts/emr_cluster.sh resize`) |
| 7. Reads on real S3 and Table 5's Phase 2 | primary, N = 4 | `bash experiments/aws/run.sh expA-nk`, `bash experiments/aws/run.sh lp-p2 4` |
| 8. Terminate, tables | WSL | `scripts/emr_cluster.sh terminate <id>`; copy `s3://.../results/aws/e2e` back; `python experiments/aws/summary_e2e.py` |

`e2e N`: row 5 (LakeGRL) runs Phase 2 + Stage 3b for seeds 0-2 (three Phase 2 times), row 4 (id mod n) Phase 2 once
and Stage 3b for seeds 0-2; after each row's seed 0 its units are read cold by W Spark readers, 3 runs. Stage 3b
trains 10 epochs on the view this N's Phase 2 wrote.

## ogbn-papers100M (results/aws/p100m)

1 x m5.xlarge primary + N x m5.2xlarge core nodes with one 500 GB gp2 volume each (`EBS_GB=500`, for the shuffle),
W = 4N workers; N = 4 and N = 8 (records of N = 8 in `results/aws/p100m/N8/`). Phases 0-1 run locally
(`experiments/papers100M/ingest_raw.py`, then Phase 1 on one 64-core node); only the Phase 0 tables and the
ParallelLeiden T_pi are uploaded (~79 GB, under `$P/p100m`). Phase 2 and Stage 3b run on EMR with Table 4 row 5's
flags; Stage 3b keeps at most 1,000 super-nodes per unit (`run_local_pipeline.py --macro-cap`, default 1,000: the
super-nodes its cut edges reach most) and reads the stored macro-graph in each worker instead of a broadcast.

| Step | Where | Command |
|---|---|---|
| 1. Upload the inputs | WSL | `P100M=<local papers100M root> bash experiments/aws/upload.sh tables-p100m` |
| 2. Check the upload | WSL | `bash scripts/wsl_run.sh python experiments/aws/check_upload.py --set p100m --root s3://us-east-1-s3-gnn/LakeGRL/p100m --local <local papers100M root> > results/aws/p100m/upload_check.jsonl` |
| 3. Upload the code, create the cluster | WSL | as steps 4-5 above, with `EBS_GB=500` and N core nodes |
| 4. Smoke test | EMR step | `scripts/emr_cluster.sh step <id> smoke-p100m N` (EMR's row counts of the 4 inputs = `results/aws/p100m/counts_local_p100m.jsonl`) |
| 5. Phase 2 | EMR step | `p100m-p2 N`: Phase 2 alone with the macro-graph, 2,000 shuffle partitions, then the size of every table on S3 |
| 6. Stage 3b and cold reads | EMR steps | `p100m-p3 0 N`, `p100m-read N` (seed 0's units, 3 cold runs), `p100m-p3 1 N`, `p100m-p3 2 N` |
| 7. Terminate, tables | WSL | `scripts/emr_cluster.sh terminate <id>`; copy `s3://.../results/aws/p100m` back; `python experiments/aws/summary_p100m.py [results/aws/p100m/N8]` |

The papers100M code (no broadcast hints in Phase 2's halo cap and in the macro-graph, the macro-graph cap and the
lean Stage 3b path) leaves the other graphs' runs unchanged. On ogbn-products, Phase 2 with and without the hints
writes identical tables (`check_p2_same.py` -> `p2_check.jsonl`; `check_macro_nobcast.py` -> `macro_check.jsonl`), and
Stage 3b with the cap and the lean path gives identical per-unit results and accuracy (`check_s3b_same.py` ->
`s3b_check.jsonl`; its 633 super-nodes are below the cap). `check_macro_cap.py` is a self-check of the lean path's
helpers (no Spark). In this repository these records are in `results/4_aws_emr/papers100M/`.

