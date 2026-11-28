#!/usr/bin/env bash
# Wall-clock convergence (Figure 2): test accuracy against training seconds, full-graph GraphSAGE vs LakeGRL
# GraphSAGE (Stage 3b alone on the stored leiden_c10000 view, as results/backbones/sage). One point = one run of E
# epochs (full batch, Adam at a fixed lr: the trajectory of the first E epochs of a longer run, its best-validation
# checkpoint), so neither code path needs per-epoch logging. Seeds 0-2, GPU, LakeGRL with 8 workers.
#   bash experiments/convergence/run.sh <dataset>      -> results/convergence/{full.jsonl,pipeline.jsonl}
#   python experiments/convergence/plot.py             -> results/convergence/convergence.{png,pdf}, SUMMARY.md
set -eo pipefail
ds=$1
cd "$(dirname "$0")/../.."
O=results/convergence; mkdir -p $O
store=${LAKEGRL_STORE:-$HOME/lakegrl/store}
for E in ${CV_EPOCHS:-1 2 5 10 20 40 60 80 100}; do
  bash scripts/wsl_run.sh python experiments/baselines/node_baselines.py --dataset "$ds" --method full \
    --cache $store/$ds/tableB_full --device cuda --epochs $E --out $O/full.jsonl
  TB_OUT=$O TB_ROWS=5 TB_READS=0 TB_PIPELINE_ONLY=1 TB_ARGS="--model sage --stage3-only --epochs $E" \
    bash experiments/tableB/run.sh "$ds"
done
