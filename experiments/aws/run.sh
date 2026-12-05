#!/usr/bin/env bash
# AWS validation, Section 4.7, on the EMR primary after the bootstrap (experiments/aws/README.md):
#   bash experiments/aws/run.sh smoke|expA|expB-read|expB-train|save|nodes N|smoke-nk|e2e N|expA-nk|lp-p2 N
# smoke   : Spark's Delta reader counts every uploaded table (= local counts); one row 8b read with 16 Spark readers
# expA    : Table A rows 8b, 2 MV, 3 partitionBy, 1 join with 16 readers (4 per core node), 5 Liquid with 3 readers on
#           every 10th bin (as Table A), 3 cold runs each; coalesced schedule as Table A
# expB-*  : Table B rows 5 (LakeGRL full) and 4 (id mod n), W = 16, 8, 4, 2, then 1 (W = 1 last).
#           read = the run's bins read cold by W Spark readers, 3 runs; train = Stage 3b alone on the uploaded tables,
#           W executors x 1 core x 4 GB, 1 torch thread, EPOCHS (10) epochs, seed 0
# nodes N : node scaling on N core nodes with 4 workers each, W = 4N: rows 5 and 4, the bins read
#           cold by W Spark readers (3 runs), then Stage 3b with W executors, seeds 0-2. yarn_workers' 5.5 GB containers
#           fit at most 4 per m5.2xlarge, so W = 4N puts exactly 4 on every node. Output: results/aws/nodes/.
# End-to-end run, ogbn-products on the ParallelLeiden partition, inputs under $P/nk (a mirror
# of ~/lakegrl: Phase 0 tables, T_pi, Table 3's layouts; experiments/aws/upload.sh tables-nk). Output: results/aws/e2e/.
# smoke-nk: Spark's Delta reader counts every uploaded input on YARN (= results/aws/e2e/counts_local_nk.jsonl)
# e2e N   : on N core nodes, W = 4N workers. Phase 2 runs on EMR (YARN, W executors) from the uploaded Phase 0
#           tables and T_pi (--reuse-phase1) and writes the row 8b view to S3; Stage 3b trains on it, 10 epochs.
#           Row 5 (LakeGRL): Phase 2 + Stage 3b for seeds 0-2 (3 Phase 2 times); row 4 (id mod n): Phase 2 +
#           Stage 3b seed 0, Stage 3b alone seeds 1-2. After each row's seed 0 its units are read cold by W Spark
#           readers, 3 runs.
# expA-nk : reads on real S3 of Table 3's tables (new partition): rows 8b, 7, 2, 3, 1 with 16 readers, 5 Liquid with 3
#           readers on every 10th work item, 3 cold runs each, coalesced schedule
# lp-p2 N : Table 5's Phase 2 on EMR: ogbn-products-lp (the held-out links) from its uploaded T_pi, W = 4N
# ogbn-papers100M on EMR, inputs under $P/p100m (experiments/aws/upload.sh tables-p100m: Phase 0 tables + the
# ParallelLeiden T_pi of Phase 1 on one 64-core node). Output: results/aws/p100m/.
# Node counts other than 4 (smoke-p100m N, p100m-p2 N, p100m-p3 S N, p100m-read N) write to results/aws/p100m/N<N>/.
# smoke-p100m: Spark's Delta reader counts the 4 inputs on YARN (= counts_local_p100m.jsonl, the local Delta logs' stats)
# p100m-p2 N : Phase 2 alone (--stop-after 2) with Table B row 5's flags and the macro-graph (--p2-macro, as the
#              products run's Phase 2) on N core nodes, W = 4N workers as the products run, 2,000 shuffle partitions
#              (--cores 1000); then the size of every table on S3
# p100m-p3 S [N]: Stage 3b alone on the stored view, seed S, 10 epochs, W = 4N workers (N = 4 by default),
#              macro-graph cap 1,000 (run_local_pipeline.py --macro-cap); its units' results to units_seedS.parquet
# p100m-read N: the bins of the p100m-p3 runs read cold by W = 4N Spark readers, 3 runs
# Every read counts GETs and bytes in the reader (--emu count / --s3-emu count), as Table A. Output: results/aws/.
set -eo pipefail
cd "$(dirname "$0")/../.."
P=s3://${BUCKET:-us-east-1-s3-gnn}/${PREFIX:-LakeGRL}
export SPARK_HOME=/usr/lib/spark PYSPARK_PYTHON=/usr/bin/python3.11 PYSPARK_DRIVER_PYTHON=/usr/bin/python3.11
export PYTHONPATH=$PWD:$SPARK_HOME/python:$(ls $SPARK_HOME/python/lib/py4j-*-src.zip | head -1)   # EMR also has py4j-src.zip
export LAKEGRL_GIT=$(cat GIT 2>/dev/null) PYTHONUNBUFFERED=1 OUTDATED_IGNORE=1
O=results/aws; [ "${1:-}" = nodes ] && O=results/aws/nodes   # its own folder, apart from the Exp. A / B files
case "${1:-}" in smoke-nk|e2e|expA-nk|lp-p2) O=results/aws/e2e ;; smoke-p100m|p100m-p2|p100m-p3|p100m-read) O=results/aws/p100m ;; esac
case "${1:-}" in smoke-p100m|p100m-p2|p100m-read) n=${2:-4} ;; p100m-p3) n=${3:-4} ;; *) n=4 ;; esac
[[ "${1:-}" == *p100m* && "$n" != 4 ]] && O=$O/N$n   # other node counts in their own folder: the N = 4 records stay
mkdir -p $O/logs
exec > >(tee -a "$O/logs/${1:-none}${2:-}.log") 2>&1
trap 'aws s3 sync --only-show-errors $O $P/$O' EXIT   # results and logs reach S3 even if a step fails
echo "== $(date -u +%FT%TZ) $1 (code $LAKEGRL_GIT)"
PY=/usr/bin/python3.11
case "${1:-}" in smoke|expA|expB-read|nodes|expA-nk)   # only these read table paths recorded on the local machine
    : "${LOCAL_ROOT:?set LOCAL_ROOT to the table root the tables were written under}" ;; esac
MAP="--map ${LOCAL_ROOT:-}=$P"   # recorded paths -> S3
READ_A="$PY experiments/tableA/read_layouts.py --dataset ogbn-products --out-dir $P/tableA/rleiden_c10000_v2
        --coalesce-minor --plan-from merged_blk --emu count $MAP"
declare -A ROW=([5]="--unit-split leiden" [4]="--unit-split idmod")
PN=$P/nk; ST=$PN/store_nk   # end-to-end run: the S3 mirror of ~/lakegrl
PP=$P/p100m                  # ogbn-papers100M

case "${1:-}" in
smoke)
    yarn node -list -showDetails
    $PY experiments/aws/check_upload.py --root $P --spark yarn --expect $O/counts_local.jsonl
    $READ_A --layouts merged_blk --runs 1 --spark 16 --out $O/smoke_read.jsonl
    ;;
expA)
    $READ_A --layouts merged_blk mv hive join --runs 3 --spark 16 --out $O/expA_read.jsonl
    $READ_A --layouts liquid --runs 3 --spark 3 --bin-sample 10 --out $O/expA_read.jsonl
    ;;
expB-read)
    for W in ${WS:-16 8 4 2 1}; do for r in 5 4; do
        $PY experiments/tableB/read_units.py --work results/tableB/work/ogbn-products_row$r.json --row $r \
            --dataset ogbn-products --runs 3 --spark $W --emu count $MAP --out $O/expB_read.jsonl
    done; done
    ;;
expB-train)
    for W in ${WS:-16 8 4 2 1}; do for r in 5 4; do
        echo "== $(date -u +%FT%TZ) train row $r W=$W"
        $PY scripts/run_local_pipeline.py --dataset ogbn-products --alg leiden ${ROW[$r]} --tiny-comm drop \
            --c-max 10000 --p2-layout hive_merged --p2-rg-floor-mb 2 --p2-one-file --stage3-only --store $P/store \
            --executors $W --epochs ${EPOCHS:-10} --s3-emu count --seed 0 --driver-mem 10g \
            --json-out $O/expB_train.jsonl
    done; done
    ;;
nodes)
    N=${2:?core nodes}; W=$((4 * N))
    yarn node -list   # the log shows the N RUNNING core nodes
    for r in 5 4; do
        $PY experiments/tableB/read_units.py --work results/tableB/work/ogbn-products_row$r.json --row $r \
            --dataset ogbn-products --runs 3 --spark $W --emu count $MAP --out $O/nodes_read.jsonl
    done
    for s in 0 1 2; do for r in 5 4; do
        echo "== $(date -u +%FT%TZ) train row $r N=$N W=$W seed $s"
        $PY scripts/run_local_pipeline.py --dataset ogbn-products --alg leiden ${ROW[$r]} --tiny-comm drop \
            --c-max 10000 --p2-layout hive_merged --p2-rg-floor-mb 2 --p2-one-file --stage3-only --store $P/store \
            --executors $W --epochs ${EPOCHS:-10} --s3-emu count --seed $s --driver-mem 10g \
            --json-out $O/nodes_train.jsonl
    done; done
    ;;
smoke-nk)
    yarn node -list -showDetails
    $PY experiments/aws/check_upload.py --set nk --root $PN --spark yarn --expect $O/counts_local_nk.jsonl
    ;;
e2e)
    N=${2:?core nodes}; W=$((4 * N)); mkdir -p $O/work
    yarn node -list   # the log shows the N RUNNING core nodes
    for r in 5 4; do for s in 0 1 2; do
        only=""; if [ $r = 4 ] && [ $s -gt 0 ]; then only=--stage3-only; fi   # row 4: Phase 2 once per N
        wk=$O/work/ogbn-products_row${r}_N$N.json
        echo "== $(date -u +%FT%TZ) row $r N=$N W=$W seed $s ${only:-Phase 2 + Stage 3b}"
        $PY scripts/run_local_pipeline.py --dataset ogbn-products --alg nk_leiden ${ROW[$r]} --tiny-comm drop \
            --c-max 10000 --p2-layout hive_merged --p2-rg-floor-mb 2 --p2-one-file --reuse-phase1 $only \
            --store $ST --executors $W --epochs ${EPOCHS:-10} --s3-emu count --seed $s --driver-mem 10g \
            --work-out $wk --json-out $O/e2e_train.jsonl
        if [ $s = 0 ]; then
            $PY experiments/tableB/read_units.py --work $wk --row $r --dataset ogbn-products --runs 3 --spark $W \
                --emu count --out $O/e2e_read.jsonl
        fi
    done; done
    ;;
expA-nk)
    RD="$PY experiments/tableA/read_layouts.py --dataset ogbn-products --out-dir $PN/tableA/nk_c10000
        --coalesce-minor --plan-from merged_blk --emu count --map $LOCAL_ROOT=$PN"
    $RD --layouts merged_blk merged_rg mv hive join --runs 3 --spark 16 --out $O/expA_read.jsonl
    $RD --layouts liquid --runs 3 --spark 3 --bin-sample 10 --out $O/expA_read.jsonl
    ;;
lp-p2)
    N=${2:?core nodes}; W=$((4 * N))
    $PY scripts/run_local_pipeline.py --dataset ogbn-products --alg nk_leiden --link-split 50000 --link-seed 0 \
        --stop-after 2 --tiny-comm misc --unit-split leiden --c-max 10000 --reuse-phase1 --store $ST \
        --executors $W --driver-mem 10g --json-out $O/lp_phase2.jsonl
    ;;
smoke-p100m)
    yarn node -list -showDetails
    $PY experiments/aws/check_upload.py --set p100m --root $PP --spark yarn --expect results/aws/p100m/counts_local_p100m.jsonl
    ;;
p100m-p2)
    N=${2:?core nodes}; W=$((4 * N))
    yarn node -list
    $PY scripts/run_local_pipeline.py --dataset ogbn-papers100M --alg nk_leiden --unit-split leiden --tiny-comm drop \
        --c-max 10000 --p2-layout hive_merged --p2-rg-floor-mb 2 --p2-one-file --reuse-phase1 --stop-after 2 --p2-macro \
        --store $PP/store --executors $W --cores 1000 --driver-mem 10g --json-out $O/p100m_phase2.jsonl
    for d in $(aws s3 ls $PP/store/ogbn-papers100M/ | awk '{print $2}'); do   # one tag per table under this prefix
        echo "$d $(aws s3 ls --recursive --summarize $PP/store/ogbn-papers100M/$d | tail -2 | awk '{print $3}' | paste -sd' ')"
    done | tee $O/p100m_s3_size.txt   # table, objects, bytes (incl. _delta_log)
    ;;
p100m-p3)
    S=${2:?seed}; N=${3:-4}; W=$((4 * N)); mkdir -p $O/work
    yarn node -list
    echo "== $(date -u +%FT%TZ) Stage 3b seed $S W=$W"
    $PY scripts/run_local_pipeline.py --dataset ogbn-papers100M --alg nk_leiden --unit-split leiden --tiny-comm drop \
        --c-max 10000 --p2-layout hive_merged --p2-rg-floor-mb 2 --p2-one-file --stage3-only --store $PP/store \
        --executors $W --cores 1000 --epochs ${EPOCHS:-10} --s3-emu count --seed $S --driver-mem 10g \
        --work-out $O/work/ogbn-papers100M_row5.json --json-out $O/p100m_train.jsonl
    cp data/.emr_work/gnn-bench-checkpoint/phase3b/run-all/ogbn-papers100M_nk_leiden_sage_macro.parquet \
        $O/units_seed$S.parquet   # per unit: accuracy, times, reads, the worker's peak RSS
    ;;
p100m-read)
    N=${2:?core nodes}; W=$((4 * N))
    $PY experiments/tableB/read_units.py --work $O/work/ogbn-papers100M_row5.json --row 5 --dataset ogbn-papers100M \
        --runs 3 --spark $W --emu count --out $O/p100m_read.jsonl
    ;;
save)
    ;;   # the EXIT trap syncs
*)
    sed -n 2,33p "$0"; exit 1 ;;
esac
echo "== $(date -u +%FT%TZ) $1 done"
