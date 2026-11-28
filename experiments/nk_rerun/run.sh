#!/usr/bin/env bash
# T_pi changed with ParallelLeiden (--alg nk_leiden), so every local experiment that depends on
# Phase 1 is regenerated on it before any EMR run. The earlier results stay as they are: everything here writes to
# results/nk_rerun/, the WSL store ~/lakegrl/store_nk and its own table folders.
# One T_pi per graph: ParallelLeiden is multi-threaded and not reproducible run to run, so every run reuses one Phase 1
# (--reuse-phase1): communities/nk_leiden_c10000 in store_nk is the T_pi of the 3-dataset check (experiments/nk_leiden/run.sh,
# results/nk_leiden). The link-prediction graphs (-lp, other edges) and each C_max of the sweep get their own, once.
#   prep                    Phase 0 tables of reddit-lp / ogbn-products-lp (same held-out links) from ~/lakegrl/store
#   tableB <ds>             Table 4: Table B rows 3-5 (rows 1-2 do not use Phase 1), seeds 0-2, cold reads
#   bb <ds> <model> [cores] Table 8: LakeGRL GCN / GATv2 / SAGE, Stage 3b alone on the stored view (full graph not rerun)
#   cv <ds>                 Figure 2: LakeGRL GraphSAGE at E = 1..100 epochs on the stored view (full graph reused)
#   cmax <C>                Table 9: ogbn-products row 5 at C_max C (10000: storage only; its runs are Table 4 / bb)
#   halo-inputs | halo-table | halo-auc    Table 5: -lp Phase 1-2, halo storage + read, cross AUC (3 seeds, GPU)
#   tableA <ds>             Table 3: rows 1-8b and 3b/4b/5b written 3 times, coalesced cold reads, row 8a
#   halo-m0                 Table 5 full graph (M0) rescored on the -lp units
#   rr-read | rgfloor       4.1 text: round-robin reads of rows 6-8, row-group floor sweep, ogbn-products
# The GPU steps need the GPU alone: run them one at a time.
set -eo pipefail
cd "$(dirname "$0")/../.."
step=$1; shift
export LAKEGRL_STORE=$HOME/lakegrl/store_nk TB_ALG=nk_leiden
S=$LAKEGRL_STORE; O=results/nk_rerun; PY="bash scripts/wsl_run.sh python"
TP=$HOME/lakegrl/tableA/nk_c10000 TC=$HOME/lakegrl/tableA/nk_c10000_checks A8=$HOME/lakegrl/tableA/nk_row8a
mkdir -p $O
tpi() { [ -d "$S/$1/communities/nk_leiden_c10000/_delta_log" ] || { echo "no T_pi for $1 in $S"; exit 1; }; }

case $step in
prep)
  for d in reddit-lp ogbn-products-lp; do for t in nodes edges masks link_split; do
    [ -d $S/$d/$t ] || { mkdir -p $S/$d; cp -r "$HOME/lakegrl/store/$d/$t" $S/$d/; }
  done; done; du -sh $S/*-lp ;;
tableB)
  tpi $1
  # row 5 last: rows 3 and 5 share the Phase 2 tag, and bb / cv read the stored view row 5 writes
  TB_OUT=$O/tableB TB_PIPELINE_ONLY=1 TB_REUSE_P1=1 TB_ROWS="4 3 5" bash experiments/tableB/run.sh $1 ;;
bb)
  tpi $1
  TB_OUT=$O/backbones/$2${3:+_${3}worker} TB_CORES=${3:-8} TB_ROWS=5 TB_READS=0 TB_PIPELINE_ONLY=1 \
    TB_ARGS="--model $2 --stage3-only" bash experiments/tableB/run.sh $1 ;;
cv)
  tpi $1
  mkdir -p $O/convergence
  [ -f $O/convergence/full.jsonl ] || cp results/convergence/full.jsonl $O/convergence/   # full graph: no Phase 1
  for E in 1 2 5 10 20 40 60 80 100; do
    TB_OUT=$O/convergence TB_ROWS=5 TB_READS=0 TB_PIPELINE_ONLY=1 TB_ARGS="--model sage --stage3-only --epochs $E" \
      bash experiments/tableB/run.sh $1
  done
  ;;   # plot later by hand, once both datasets are in: CV_DIR=$O/convergence $PY experiments/convergence/plot.py
cmax)
  C=$1; mkdir -p $O/cmax
  [ $C = 10000 ] || TB_OUT=$O/cmax/c$C TB_CMAX=$C TB_ROWS=5 TB_PIPELINE_ONLY=1 bash experiments/tableB/run.sh ogbn-products
  $PY experiments/tableB/store_size.py --dataset ogbn-products --tags nk_leiden_c$C --out $O/cmax/storage.jsonl ;;
halo-inputs)
  mkdir -p $O/halo
  for d in reddit ogbn-products; do
    $PY scripts/run_local_pipeline.py --dataset $d --alg nk_leiden --link-split 50000 --link-seed 0 --stop-after 2 \
      --tiny-comm misc --unit-split leiden --c-max 10000 --cores 20 --driver-mem 16g --json-out $O/halo/inputs.jsonl
    $PY experiments/trackA/export_cache.py --dataset $d-lp --alg nk_leiden_c10000
  done ;;
halo-table)
  for d in reddit-lp ogbn-products-lp; do
    $PY experiments/tableA/halo_table.py --dataset $d --alg nk_leiden_c10000 --rg-floor-mb 2 --store $S \
      --work-dir $HOME/lakegrl/tableA_halo_nk --out $O/halo/halo.jsonl
  done ;;
halo-auc)
  for d in reddit-lp ogbn-products-lp; do for b in "" "--halo-budget 1"; do
    $PY experiments/trackA/harness.py --dataset $d --alg nk_leiden_c10000 --methods M2 --seeds 0,1,2 $b --device cuda \
      --out $O/halo/halo_auc.jsonl
  done; done ;;
halo-m0)   # Table 5 full graph (M0): its cross / same-unit test links come from the units, so rescore it on these
  for d in reddit-lp ogbn-products-lp; do
    $PY experiments/trackA/harness.py --dataset $d --alg nk_leiden_c10000 --methods M0 --seeds 0,1,2 --device cuda \
      --out $O/halo/m0.jsonl
  done ;;
rr-read)   # 4.1 text: rows 6-8 of ogbn-products read with the first (round-robin) schedule, Table 3's tables
  R=$O/tableA
  $PY experiments/tableA/read_layouts.py --dataset ogbn-products --runs 3 --out-dir $TP --out $R/read_roundrobin.jsonl \
    --layouts merged merged_rg merged_blk
  $PY experiments/tableA/summary.py --datasets ogbn-products --writes $R/write.jsonl --reads $R/read_roundrobin.jsonl \
    --out-dir $TP --md $R/tableA_roundrobin_ogbn-products.md --csv $R/tableA_roundrobin_ogbn-products.csv ;;
rgfloor)   # 4.1 text: row-group floor F = 0-16 MB on rows 6-8 of ogbn-products (as experiments/tableA/rg_floor.sh, on
           # Table 3's Phase 2 rows, read with the round-robin schedule); tables kept in $HOME/lakegrl/tableA/nk_rgfloor
  ds=ogbn-products; R=$O/rgfloor; mkdir -p $R
  for f in 0 2 4 8 16; do
    tab=$HOME/lakegrl/tableA/nk_rgfloor/f$f
    $PY experiments/tableA/write_layouts.py --dataset $ds --alg nk_leiden --data-root $S --cap 10000 --unit-split leiden \
      --repeats 3 --layouts mv merged merged_rg merged_blk --rg-floor-mb $f --phase2-from $TP/$ds/phase2 --out-dir $tab \
      --out $R/write.jsonl
    $PY -c "import json,sys; a,b=(sorted(map(tuple,json.load(open(f))['items'])) for f in sys.argv[1:]); sys.exit(a!=b)" \
      $TP/$ds/manifest.json $tab/$ds/manifest.json || { echo "floor $f manifest holds other items"; exit 1; }
    cp $TP/$ds/manifest.json $tab/$ds/manifest.json
    $PY experiments/tableA/read_layouts.py --dataset $ds --runs 3 --out-dir $tab --out $R/read_f$f.jsonl \
      --layouts merged merged_rg merged_blk
  done ;;
one-worker)  # Table 4 footnote (as results/tableB/mem1): rows 3-5 seed 0 with one worker (one unit model at a time on
             # the GPU), no reads; row 5 last, so it writes the stored view as tableB does
  tpi $1
  TB_OUT=$O/one_worker TB_CORES=1 TB_SEEDS=0 TB_REUSE_P1=1 TB_READS=0 TB_PIPELINE_ONLY=1 TB_ROWS="4 3 5" \
    bash experiments/tableB/run.sh $1 ;;
commid)      # 4.2 community-ID paragraph (as results/commid): full-graph GraphSAGE + a learned 16-dim embedding of the
             # Phase 1 community, seeds 0-2; the full-graph caches (no Phase 1) are read from the original store
  mkdir -p $O/commid
  for d in ogbn-products ogbn-arxiv reddit; do
    tpi $d
    bash experiments/tableB/peak.sh $O/commid/peak.jsonl "$d commid" $PY experiments/baselines/node_baselines.py \
      --dataset $d --method full --cache $HOME/lakegrl/store/$d/tableB_full --communities $S/$d/communities/nk_leiden_c10000 \
      --device cuda --out $O/commid/baselines.jsonl
  done ;;
row8a-r3)  # Table 3 row 8a written 3 times (write mean ± std like the other rows); tableA wrote it once.
           # Own folder, so the tables row 8a's reads used stay as they are. 3 runs of --repeats 1 (as tableA's 8a, 8 GB):
           # --repeats 3 in one session ran out of heap (each repeat caches its block-ordered rows).
  ds=ogbn-products; A3=$HOME/lakegrl/tableA/nk_row8a_r3; mkdir -p $A3/$ds; ln -sfn $TP/$ds/mv $A3/$ds/mv
  for i in 1 2 3; do
    $PY experiments/tableA/write_layouts.py --dataset $ds --alg nk_leiden --data-root $S --cap 10000 --unit-split leiden \
      --rg-floor-mb 0 --repeats 1 --layouts merged_blk --mem 8g --phase2-from $TP/$ds/phase2 --out-dir $A3 \
      --out $O/tableA/write_8a_x3.jsonl
  done
  $PY -c "import json,sys; a,b=(sorted(map(tuple,json.load(open(f))['items'])) for f in sys.argv[1:]); sys.exit(a!=b)" \
    $TP/$ds/manifest.json $A3/$ds/manifest.json || { echo "8a manifest holds other items"; exit 1; } ;;
tableA)
  ds=$1; tpi $ds; R=$O/tableA; mkdir -p $R
  # 20 readers on a dense Reddit bin need ~2 GB each; stop the reads before the VM runs out. Swap
  # counts: the earlier Reddit reads ran before this guard, so a short swap is allowed; logged.
  ( u=0; while sleep 2; do read av sf su < <(awk '/MemAvailable/{a=$2} /SwapFree/{f=$2} /SwapTotal/{t=$2}
        END{print int(a/1048576), int(f/1048576), int((t-f)/1048576)}' /proc/meminfo)
      [ $su -gt $u ] && { u=$su; echo "$(date '+%T') GUARD: swap in use ${u} GB"; }
      [ $((av + sf)) -lt 2 ] && { echo "$(date '+%T') GUARD: MemAvailable + SwapFree $((av + sf)) GB, stopping"
        pkill -f experiments/tableA/; }
    done ) &
  G=$!; trap 'kill $G 2>/dev/null' EXIT
  W="$PY experiments/tableA/write_layouts.py --dataset $ds --alg nk_leiden --data-root $S --cap 10000 --unit-split leiden"
  rd() { local p=$1 dir=$2 out=$3; shift 3
    $PY experiments/tableA/read_layouts.py --dataset $ds --runs 3 --coalesce-minor --procs $p --out-dir $dir --out $R/$out "$@"; }
  same_items() {   # row 8a / 3b-5b manifests: v2's work items (Spark may order equal-row ties differently)
    $PY -c "import json,sys; a,b=(sorted(map(tuple,json.load(open(f))['items'])) for f in sys.argv[1:]); sys.exit(a!=b)" "$1" "$2"; }
  # rows 1-8b: as rleiden_c10000_v2 (2 MB floor; blk_128 is not in the paper)
  $W --rg-floor-mb 2 --repeats 3 --layouts mv join hive zorder liquid merged merged_rg merged_blk --out-dir $TP \
    --out $R/write.jsonl
  # rows 3b/4b/5b: as the layout checks, B = directories of our layout, on the same Phase 2 rows
  B=$(ls -d $TP/$ds/merged_blk/p2_nodes/storage_part=* | wc -l)
  $W --repeats 3 --layouts zorder_2mb liquid_2mb hive_coarse --coarse-buckets $B --zl-rg-mb 2 \
    --phase2-from $TP/$ds/phase2 --out-dir $TC --out $R/write_checks.jsonl
  same_items $TP/$ds/manifest.json $TC/$ds/manifest.json || { echo "3b-5b manifest holds other items"; exit 1; }
  # row 8a: row 8 with the pure sqrt rule, sized from mv
  mkdir -p $A8/$ds; ln -sfn $TP/$ds/mv $A8/$ds/mv
  $W --rg-floor-mb 0 --repeats 1 --layouts merged_blk --mem 8g --phase2-from $TP/$ds/phase2 --out-dir $A8 \
    --out $R/write_8a.jsonl
  same_items $TP/$ds/manifest.json $A8/$ds/manifest.json || { echo "8a manifest holds other items"; exit 1; }
  cp $TP/$ds/manifest.json $TC/$ds/manifest.json; cp $TP/$ds/manifest.json $A8/$ds/manifest.json
  # coalesced cold reads (Table 3's schedule): 20 readers; rows 4-5 3 readers, every 10th work item on products
  rd 20 $TP read.jsonl --layouts join mv hive merged merged_rg merged_blk
  rd 3 $TP read.jsonl --layouts zorder liquid --bin-sample $([ $ds = ogbn-products ] && echo 10 || echo 1)
  rd 20 $TC read_checks.jsonl --plan-from $TP/$ds/merged --layouts hive_coarse zorder_2mb liquid_2mb
  rd 20 $A8 read_8a.jsonl --layouts merged_blk
  for p in ":read" "_checks:read_checks" "_8a:read_8a"; do
    $PY experiments/tableA/summary.py --datasets $ds --writes $R/write${p%%:*}.jsonl --reads $R/${p#*:}.jsonl \
      --out-dir $TP --md $R/tableA${p%%:*}_$ds.md --csv $R/tableA${p%%:*}_$ds.csv
  done ;;
*) echo "unknown step $step"; exit 2 ;;
esac
