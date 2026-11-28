#!/usr/bin/env bash
# NetworKit ParallelLeiden (detection + recursive C_max split) sanity check before papers100M.
#   (a) compare.py: leidenalg vs ParallelLeiden on the same graph (1/8/20 threads, 3 seeds at 8), each with its own
#       C_max split -> compare.jsonl
#   (b) Table B row 5 (C_max 10k, SAGE 100 epochs, seeds 0-2, GPU) with --alg nk_leiden in its own store
#       (~/lakegrl/store_nk; Phase 0 tables copied from ~/lakegrl/store) -> pipeline.jsonl
#   bash experiments/nk_leiden/run.sh ogbn-arxiv reddit ogbn-products   (repo root, under scripts/wsl_run.sh)
#   v1_detect_only/: products, ParallelLeiden detection with the leidenalg split (an earlier version)
set -eo pipefail
cd "$(dirname "$0")/../.."
O=results/nk_leiden; mkdir -p $O
nk=$HOME/lakegrl/store_nk
for ds in ${@:-ogbn-arxiv reddit ogbn-products}; do
  python experiments/nk_leiden/compare.py --dataset $ds --store "$HOME/lakegrl/store" --out $O/compare.jsonl
  for t in nodes edges masks; do [ -d $nk/$ds/$t ] || { mkdir -p $nk/$ds; cp -r "$HOME/lakegrl/store/$ds/$t" $nk/$ds/; }; done
  LAKEGRL_STORE=$nk TB_OUT=$O TB_PIPELINE_ONLY=1 TB_ROWS=5 TB_READS=0 TB_ARGS="--alg nk_leiden" \
    bash experiments/tableB/run.sh $ds
done
