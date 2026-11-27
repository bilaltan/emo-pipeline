# Convergence: Figure 2

Test accuracy against wall-clock seconds for full-graph GraphSAGE and LakeGRL GraphSAGE on ogbn-products and
Reddit: one run per epoch budget E = 1, 2, 5, 10, 20, 40, 60, 80, 100 and seed 0-2, settings as Table 4.
x = load + train. Load is one cost per method and graph, the mean over all its runs: full graph `load_seconds`
(the cached tensors; the one-time export from Delta is not counted), LakeGRL `stage3b_read_s` (the stored view of
Table 4 row 5, 8 workers). Train: full graph `train_seconds`; LakeGRL the Stage 3b wall (`phase_seconds` `phase3b`)
minus its read. The one-time Phases 1-2 are not on the x-axis.

| File | Contents |
|---|---|
| `full.jsonl` | Full-graph GraphSAGE runs (no Phase 1) |
| `pipeline.jsonl` | LakeGRL runs, Stage 3b alone on the stored view (`stage3_only`) |
| `peak.jsonl` | Peak GPU of the LakeGRL runs |
| `SUMMARY.md` | The curves as a table (mean ± sample std over the seeds) |
