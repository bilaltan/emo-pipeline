# Layout checks: rows 3b, 4b and 5b of Table 3

Three tuned baselines next to the storage layout ablation (`../1_tableA_storage`), on all three graphs. They are
written from the same Phase 2 rows as rows 1-8 (`write_layouts.py --phase2-from`, read only) and read with the same
work items (the merged plan, `read_layouts.py --plan-from`), so every read returns the same rows as rows 1-8.

- `zorder_2mb` (4b), `liquid_2mb` (5b): rows 4-5 (Z-order / Liquid clustering on community_id, id for vertices and
  community_id, src, dst for edges) with `parquet.block.size` = 2 MB during the write and OPTIMIZE.
- `hive_coarse` (3b): `partitionBy(storage_part)` with storage_part = community_id mod B, B = the number of
  directories of rows 6-8 (634 on ogbn-products, 61 on ogbn-arxiv, 64 on Reddit), one file per directory, rows sorted
  by community_id, Spark's default 128 MB row groups.

Setup as Table 3: S3 cost model (20 ms + 80 MB/s per GET), cold reads (page cache dropped before every run),
coalesced schedule, 3 writes and 3 reads per layout, mean ± sample std. Writes: Spark local, 1 executor x 20 cores.

| File | Contents |
|---|---|
| `write.jsonl` | Write records of the three layouts on every graph (3 timed writes each) and the ogbn-products Phase 2 record (rows read from rows 1-8's run) |
| `read_full20.jsonl` | Rows 3b-5b on all three graphs, read in full with 20 readers |
| `rg_sizes.jsonl` | Row groups of every layout's current snapshot (files, row groups, rows and compressed MB per row group), per graph: rows 4, 5, 2, 3 and 8b of Table 3 (Z-order and Liquid: 1 file, default row groups), then the three layouts above |
| `hive_coarse_dirs.jsonl` | ogbn-arxiv and Reddit: the directory of every community in `hive_coarse` (from the layout's `meta.json`) |
| `tableA_<graph>.md` | `summary.py` tables of `write.jsonl` with the reads above |

Checks: the work-item manifest is byte-identical to that of rows 1-8 on every graph; every full read returns the same
rows as every row of Table 3 (`check_md5` b881b0a9... on ogbn-products, 9ee91828... on ogbn-arxiv, cc8da45c... on
Reddit).
