import os
import sys
import time
from pipeline.utils.common import silence_all

def _dgl_metis_worker(src, dst, num_nodes, k, conn):
    try:
        import dgl
        import torch
        g_dgl = dgl.graph((torch.tensor(src), torch.tensor(dst)), num_nodes=num_nodes)
        partition_ids = dgl.metis_partition_assignment(g_dgl, k).numpy()
        conn.send(partition_ids)
    except Exception as e:
        conn.send(e)

def refine_communities(G, membership, max_members, resolution=1.0):
    """Splits every community above max_members with Louvain on its own subgraph, recursively, and packs the
    pieces first-fit-decreasing into communities of at most max_members.
    Without it Stage 3b cuts such a community by id & (n - 1), which keeps ~11% of products' intra-unit
    edges at 20,000 rows; as communities of their own, sibling pieces also reach each other as super-nodes.
    Returns the new membership (pieces keep the old id or get new ones above the old maximum)."""
    import numpy as np
    memb = np.asarray(membership, dtype=np.int64).copy()
    next_id = int(memb.max()) + 1 if len(memb) else 0
    counts = np.bincount(memb)
    for c in np.nonzero(counts > max_members)[0]:
        pieces, stack = [], [np.nonzero(memb == c)[0]]
        while stack:
            grp = stack.pop()
            if len(grp) <= max_members:
                pieces.append(grp)
                continue
            sub = np.asarray(G.induced_subgraph(grp).community_multilevel(resolution=resolution).membership)
            if sub.max() == 0:   # no structure left: plain chunks
                pieces += [grp[i:i + max_members] for i in range(0, len(grp), max_members)]
                continue
            stack += [grp[sub == k] for k in range(sub.max() + 1)]
        pieces.sort(key=len, reverse=True)
        bins, room = [], []
        for p in pieces:
            i = next((j for j, r in enumerate(room) if r >= len(p)), None)
            if i is None:
                bins.append([p])
                room.append(max_members - len(p))
            else:
                bins[i].append(p)
                room[i] -= len(p)
        for i, b in enumerate(bins[1:]):   # the largest bin keeps the community's id
            memb[np.concatenate(b)] = next_id + i
        next_id += len(bins) - 1
    return memb


def closed_nbhd(indptr, indices, vs):
    """N[vs]: vs and every 1-hop neighbour, sorted: a unit's members + its uncapped 1-hop halo."""
    import numpy as np
    vs = np.asarray(vs, dtype=np.int64)
    st, ln = indptr[vs], indptr[vs + 1] - indptr[vs]
    off = np.repeat(st - np.cumsum(ln) + ln, ln) + np.arange(int(ln.sum()), dtype=np.int64)
    return np.unique(np.concatenate([vs, indices[off]]))


_SPLIT_G = None   # the graph split_units' forked workers read (copy-on-write, never pickled)


def _split_leaves(c, p, max_core, resolution, seed):
    """One oversized community's recursive Leiden (split_units): its leaves in preorder, Leiden calls, last resolution."""
    import leidenalg
    import numpy as np
    leaves, stack, calls, r_max = [], [p], 0, float(resolution)
    while stack:   # depth-first, children in Leiden's order (largest first): leaves come out in preorder
        p = stack.pop()
        if len(p) <= max_core:
            leaves.append(p)
            continue
        sub, r = _SPLIT_G.induced_subgraph(p), float(resolution)
        for _ in range(40):
            part = np.asarray(leidenalg.find_partition(sub, leidenalg.RBConfigurationVertexPartition,
                                                       resolution_parameter=r, seed=seed).membership)
            calls += 1
            if part.max() > 0:
                break
            r *= 2
        else:
            raise RuntimeError(f"Leiden kept {len(p)} vertices of community {c} together up to resolution {r}")
        r_max = max(r_max, r)
        stack += [p[part == k] for k in range(part.max(), -1, -1)]
    return leaves, calls, r_max


def _local_groups(part, eu, ev):
    """Split a vertex set's internal edges (local ids eu, ev) by part: for each part k, its edges in part-local ids
    (vertices keep their order within a part)."""
    import numpy as np
    k = int(part.max()) + 1
    order = np.argsort(part, kind="stable")
    starts = np.r_[0, np.cumsum(np.bincount(part, minlength=k))]
    loc = np.empty(len(part), dtype=np.int64)
    loc[order] = np.arange(len(part)) - starts[part[order]]
    same = part[eu] == part[ev]
    ce, a, b = part[eu[same]], loc[eu[same]], loc[ev[same]]
    o = np.argsort(ce, kind="stable")
    cut = np.searchsorted(ce[o], np.arange(k + 1))
    return [(a[o[cut[i]:cut[i + 1]]], b[o[cut[i]:cut[i + 1]]]) for i in range(k)]


def _nk_split_leaves(c, p, eu, ev, max_core, resolution):
    """_split_leaves with NetworKit ParallelLeiden on the community's own edge list (eu, ev:
    local ids into p), so no igraph graph is needed; parts are relabelled largest first, as leidenalg orders them."""
    import networkit as nk
    import numpy as np
    leaves, stack, calls, r_max = [], [(p, eu, ev)], 0, float(resolution)
    while stack:
        p, eu, ev = stack.pop()
        if len(p) <= max_core:
            leaves.append(p)
            continue
        g = nk.Graph(len(p), weighted=False, directed=False)
        g.addEdges((eu.astype(np.uint64), ev.astype(np.uint64)))
        r = float(resolution)
        for _ in range(40):
            pl = nk.community.ParallelLeiden(g, iterations=3, randomize=True, gamma=r)
            pl.run()
            part = np.unique(np.asarray(pl.getPartition().getVector()), return_inverse=True)[1]
            calls += 1
            if part.max() > 0:
                break
            r *= 2
        else:
            raise RuntimeError(f"ParallelLeiden kept {len(p)} vertices of community {c} together up to resolution {r}")
        r_max = max(r_max, r)
        size = np.bincount(part)
        rank = np.empty(len(size), dtype=np.int64)
        rank[np.argsort(-size, kind="stable")] = np.arange(len(size))
        part = rank[part]
        groups = _local_groups(part, eu, ev)
        stack += [(p[part == k], *groups[k]) for k in range(part.max(), -1, -1)]
    return leaves, calls, r_max


def split_units(G, membership, max_core, resolution=1.0, seed=0, processes=1, edges=None):
    """Recursive Leiden, Phase 1's unit rule: no unit may hold more than max_core core members.
    Phase 1 passes max_core = C_max / 2 and Phase 2 caps each unit's halo at its core size (halo_cap), so a unit
    stores <= C_max rows. A cap on members + uncapped halo instead gave Reddit (mean degree ~490) 4,035 units of
    ~33 members and ~9,300 halo rows each.

    A community above max_core is split by Leiden on its own subgraph, and every part still above it again; when
    Leiden returns one part it is rerun at twice the resolution (a high enough resolution always splits >= 2
    vertices, so the recursion ends). The leaves, in the tree's preorder (children largest first), are packed
    next-fit up to max_core members: every unit is a contiguous run of the tree and pieces of different communities
    never share a unit. The first unit keeps the community's id, the others get new ids above the old maximum.

    The oversized communities are disjoint subgraphs, so their recursions run in `processes` forked workers;
    ids are still given in community order, so the result is the sequential one.
    Returns (membership, stats)."""
    import numpy as np
    global _SPLIT_G
    memb = np.asarray(membership, dtype=np.int64).copy()
    n_comm = int(memb.max()) + 1 if len(memb) else 0
    next_id = n_comm
    members = np.bincount(memb, minlength=n_comm)
    order = np.argsort(memb, kind="stable")
    starts = np.r_[0, np.cumsum(members)]
    st = dict(split=0, leiden_calls=0, max_resolution=float(resolution), leaves=0, units_before=n_comm,
              processes=int(processes))
    big =np.nonzero(members > max_core)[0]
    tasks = sorted(((int(c), order[starts[c]:starts[c + 1]], max_core, resolution, seed) for c in big),
                   key=lambda t: -len(t[1]))   # largest first, so the longest recursion does not start last
    _SPLIT_G = G
    try:
        if edges is not None:
            # NetworKit: one community at a time, each ParallelLeiden call on all threads (OpenMP and fork don't mix)
            groups = _local_groups(memb, *edges)   # local ids follow order[starts[c]:...], i.e. each task's p
            out = {t[0]: _nk_split_leaves(t[0], t[1], *groups[t[0]], max_core, resolution) for t in tasks}
        elif min(int(processes), len(tasks)) > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(min(int(processes), len(tasks))) as pool:
                out = dict(zip((t[0] for t in tasks), pool.starmap(_split_leaves, tasks, chunksize=1)))
        else:
            out = {t[0]: _split_leaves(*t) for t in tasks}
    finally:
        _SPLIT_G = None
    for c in big:
        leaves, calls, r = out[int(c)]
        st["split"] += 1
        st["leiden_calls"] += calls
        st["max_resolution"] = max(st["max_resolution"], r)
        st["leaves"] += len(leaves)
        units, cur = [], []
        for p in leaves:
            if cur and sum(map(len, cur)) + len(p) > max_core:
                units.append(cur)
                cur = []
            cur.append(p)
        units.append(cur)
        for ps in units[1:]:
            memb[np.concatenate(ps)] = next_id
            next_id += 1
    st["units"] = int(len(np.unique(memb)))
    st["max_core"] = int(np.bincount(memb).max()) if len(memb) else 0
    return memb, st


def run_phase1(spark, sc, datasets, algorithms, lpa_max_iter, resolution,
               random_seed, min_size, dataset_cfg, get_paths_fn, timing, results, **kwargs):
    """
    Run community detection for each (dataset, algorithm) independently.
    Each algorithm writes to its own Delta path: communities/{alg}/
    Results stored in results[(dataset, alg)] — isolated, never mixed.
    """
    from pyspark.sql import functions as F
    from sklearn.metrics import normalized_mutual_info_score

    # Stop LPA once labels settle instead of always burning the full iteration
    # budget, and fold the long tail of small labels into their best-connected
    # major community rather than handing it to Phase 2 to drop.
    lpa_tol = float(kwargs.get('lpa_tol', 0.001))
    merge_minor = bool(kwargs.get('merge_minor_communities', True))

    for dataset in datasets:
        p    = get_paths_fn(dataset)
        print(f"\n{'='*60}\n  PHASE 1 — Community Detection: {dataset}\n{'='*60}")

        t_load    = time.time()
        nodes_df  = spark.read.format('delta').load(p['nodes']).select('id', 'label').cache()
        edges_df  = spark.read.format('delta').load(p['edges']).cache()
        n_nodes   = nodes_df.count()
        n_edges   = edges_df.count()
        print(f"  Graph loaded: {n_nodes:,} nodes | {n_edges:,} edges  [{time.time()-t_load:.1f}s]")

        for alg in algorithms:
            key   = (dataset, alg)
            p_alg = get_paths_fn(dataset, alg)
            
            # Check if checkpoint exists
            force_rerun = kwargs.get('force_rerun', False)
            if not force_rerun:
                try:
                    communities_df = spark.read.format('delta').load(p_alg['communities'])
                    n_comms = communities_df.select('community_id').distinct().count()
                    print(f"\n  ── [{alg.upper()}] (Loaded from S3 Checkpoint) ──")
                    print(f"    ✓ Loaded {n_comms:,} communities, skipping detection.")
                    results[key] = {'n_comms': n_comms, 'runtime_s': 0.0, 'nmi': 0.0}
                    timing[('phase1', dataset, alg)] = 0.0
                    continue
                except Exception:
                    pass

            print(f"\n  ── [{alg.upper()}] ──────────────────────────────")
            t_alg = time.time()
            p1_times = {}   # step times: the runtime breakdown of Phase 1

            # ── LPA ─────────────────────────────────────────────────────────
            if alg == 'lpa':
                sc.setCheckpointDir(p['checkpoints'] + 'lpa/')
                num_parts = 336 if n_nodes > 10_000_000 else 112
                if n_nodes > 10_000_000:
                    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
                else:
                    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", str(256 * 1024 * 1024))
                
                curr = (nodes_df.select('id')
                        .withColumn('community_id', F.col('id'))
                        .repartition(num_parts).cache())
                curr.count()
                for i in range(lpa_max_iter):
                    t_i = time.time()
                    curr_rename = curr.withColumnRenamed('id', 'src').withColumnRenamed('community_id', 'src_comm')
                    
                    if n_nodes > 10_000_000:
                        proposed = (edges_df
                                    .join(curr_rename, on='src', how='inner')
                                    .select(F.col('dst').alias('id'),
                                            F.col('src_comm').alias('proposed_comm')))
                    else:
                        proposed = (edges_df
                                    .join(F.broadcast(curr_rename), on='src', how='inner')
                                    .select(F.col('dst').alias('id'),
                                            F.col('src_comm').alias('proposed_comm')))
                                            
                    freq = proposed.groupBy('id', 'proposed_comm').count()
                    # Tie-break pseudo-randomly, not by label value. struct('count',
                    # 'proposed_comm') breaks ties toward the largest community_id,
                    # and since labels are initialised to node ids that is a standing
                    # bias toward high-numbered nodes — LPA requires random tie-breaks
                    # to converge properly, and a deterministic one fragments.
                    best = (freq
                            .withColumn('_tie', F.xxhash64('id', 'proposed_comm',
                                                           F.lit(int(random_seed))))
                            .select('id', F.struct('count', '_tie', 'proposed_comm').alias('c_info'))
                            .groupBy('id')
                            .agg(F.max('c_info').alias('best_info'))
                            .select('id', F.col('best_info.proposed_comm').alias('new_comm')))

                    old_curr = curr
                    curr = (curr.join(best, on='id', how='left')
                                .withColumn('_prev_comm', F.col('community_id'))
                                .withColumn('community_id',
                                            F.coalesce(F.col('new_comm'),
                                                       F.col('community_id')))
                                .select('id', 'community_id', '_prev_comm')
                                .repartition(num_parts))
                    
                    if i % 2 == 1:
                        curr = curr.localCheckpoint()
                    else:
                        curr = curr.cache()

                    # Stop when labels stop moving. Running a fixed iteration budget
                    # means labels propagate at most that many hops; on a large-
                    # diameter graph six hops leaves the graph heavily fragmented,
                    # which is the main reason LPA reports so many communities here.
                    stats = curr.agg(
                        F.sum((F.col('community_id') != F.col('_prev_comm')).cast('long')).alias('changed'),
                        F.countDistinct('community_id').alias('ncomm')).collect()[0]
                    changed, nc = int(stats['changed'] or 0), int(stats['ncomm'])
                    frac = changed / max(1, n_nodes)
                    print(f"    Iter {i+1}/{lpa_max_iter}: {nc:,} comms, "
                          f"{changed:,} labels moved ({frac:.3%})  [{time.time()-t_i:.1f}s]")
                    try:
                        old_curr.unpersist()
                    except Exception:
                        pass
                    if frac <= lpa_tol:
                        print(f"    ✓ Converged after {i+1} iterations (< {lpa_tol:.2%} moved)")
                        break
                communities_df = curr.select('id', 'community_id').cache()

            # ── Louvain / Leiden / igraph_lpa ─────────────────────────────────────────────
            elif alg in ('louvain', 'leiden', 'nk_leiden', 'igraph_lpa'):
                import igraph as ig, numpy as np
                from pyspark.sql.types import StructType, StructField, LongType as _LT
                print(f"  Collecting edges to driver ...")
                t_s = time.time()
                edges_pd = (edges_df
                            .filter(F.col('src') < F.col('dst'))
                            .select(F.col('src').alias('u'), F.col('dst').alias('v'))
                            .toPandas())
                all_nids = np.union1d(edges_pd['u'].values, edges_pd['v'].values)
                print(f"  Mapping node IDs using vectorized binary search ...")
                u_mapped = np.searchsorted(all_nids, edges_pd['u'].values)
                v_mapped = np.searchsorted(all_nids, edges_pd['v'].values)
                p1_times['collect_s'] = time.time() - t_s
                G = None   # nk_leiden splits on the edge arrays; only --refine-members still needs igraph there
                if alg != 'nk_leiden' or kwargs.get('refine_members'):
                    el = zip(u_mapped, v_mapped)
                    print(f"  Building igraph ({len(all_nids):,} nodes) ...")
                    t_s = time.time()
                    G = ig.Graph(n=len(all_nids), edges=el, directed=False)
                    p1_times['igraph_s'] = time.time() - t_s
                t_s = time.time()
                print(f"  Running {alg} (resolution={resolution}) ...")
                # community_multilevel and community_label_propagation are randomized.
                # Unseeded, the same graph yields a different partition on every run,
                # so downstream accuracy moves for reasons unrelated to the change
                # being measured. Leiden already took a seed; these did not.
                import random as _random
                ig.set_random_number_generator(_random.Random(int(random_seed)))
                if alg == 'nk_leiden':
                    # NetworKit ParallelLeiden: leidenalg runs on one core (papers100M: 42.9 h).
                    # Multi-threaded, so not bit-reproducible across runs even with the seed.
                    import networkit as nk
                    nk.setNumberOfThreads(int(sc.defaultParallelism))
                    nk.engineering.setSeed(int(random_seed), True)
                    g_nk = nk.Graph(len(all_nids), weighted=False, directed=False)
                    g_nk.addEdges((u_mapped.astype(np.uint64), v_mapped.astype(np.uint64)))
                    pl = nk.community.ParallelLeiden(g_nk, iterations=3, randomize=True, gamma=resolution)
                    pl.run()
                    membership = np.unique(np.asarray(pl.getPartition().getVector()),
                                           return_inverse=True)[1].astype(np.int64)
                    del g_nk, pl
                else:
                    if alg == 'louvain':
                        partition = G.community_multilevel(resolution=resolution)
                    elif alg == 'leiden':
                        import leidenalg
                        partition = leidenalg.find_partition(
                            G, leidenalg.RBConfigurationVertexPartition,
                            resolution_parameter=resolution, seed=random_seed)
                    elif alg == 'igraph_lpa':
                        partition = G.community_label_propagation()
                    membership = np.asarray(partition.membership, dtype=np.int64)
                p1_times['leiden_s'] = time.time() - t_s
                refine = int(kwargs.get('refine_members') or 0)
                if refine:
                    t_ref, n_before = time.time(), int(membership.max()) + 1
                    membership = refine_communities(G, membership, refine, resolution)
                    print(f"  Refined communities above {refine:,} members with Louvain: "
                          f"{n_before:,} -> {int(membership.max()) + 1:,} communities  [{time.time() - t_ref:.1f}s]")
                c_max = int(kwargs.get('c_max') or 0)
                if c_max:
                    t_ref = time.time()
                    membership, split_stats = split_units(G, membership, c_max // 2, resolution, int(random_seed),
                                                         processes=sc.defaultParallelism,
                                                         edges=(u_mapped, v_mapped) if alg == 'nk_leiden' else None)
                    p1_times['split_s'] = time.time() - t_ref
                    print(f"  Recursive Leiden, <= {c_max // 2:,} core members per unit (C_max {c_max:,} rows with the "
                          f"halo capped at the core in Phase 2): {split_stats['split']:,} communities split, "
                          f"{split_stats['units_before']:,} -> {split_stats['units']:,} units  [{time.time() - t_ref:.1f}s]")
                # Vertices with no edge are not in the igraph graph; give each its own community so it
                # is still assigned (Phase 2 packs these tiny ones into shared bins) and scored.
                import pandas as _pd
                iso = np.setdiff1d(nodes_df.select('id').toPandas()['id'].values.astype(np.int64), all_nids)
                comm_pd = _pd.DataFrame({
                    'id': np.concatenate([all_nids.astype(np.int64), iso]),
                    'community_id': np.concatenate([membership,
                                                    int(membership.max()) + 1 + np.arange(len(iso), dtype=np.int64)])})
                if len(iso):
                    print(f"  {len(iso):,} isolated vertices -> singleton communities")
                communities_df = spark.createDataFrame(comm_pd).cache()

            # ── METIS Baseline ─────────────────────────────────────────────
            elif alg == 'metis':
                import numpy as np
                from pyspark.sql.types import StructType, StructField, LongType as _LT
                k = kwargs.get('metis_k', 100)
                print(f"  Partitioning with METIS (k={k}) ...")
                
                print(f"  Collecting edges to driver ...")
                edges_pd = (edges_df
                            .filter(F.col('src') < F.col('dst'))
                            .select(F.col('src').alias('u'), F.col('dst').alias('v'))
                            .toPandas())
                all_nids = np.union1d(edges_pd['u'].values, edges_pd['v'].values)
                nmap     = {int(n): i for i, n in enumerate(all_nids)}
                
                partition_ids = None
                try:
                    import subprocess
                    import tempfile
                    import torch
                    import dgl
                    
                    print(f"  Mapping node IDs using vectorized binary search ...")
                    u_mapped = np.searchsorted(all_nids, edges_pd['u'].values)
                    v_mapped = np.searchsorted(all_nids, edges_pd['v'].values)
                    src_t = torch.tensor(u_mapped, dtype=torch.int64)
                    dst_t = torch.tensor(v_mapped, dtype=torch.int64)
                    
                    cat_src = torch.cat([src_t, dst_t]).numpy()
                    cat_dst = torch.cat([dst_t, src_t]).numpy()
                    num_nodes_val = len(all_nids)
                    
                    temp_dir = tempfile.gettempdir()
                    edges_npz = os.path.join(temp_dir, f"metis_edges_{os.getpid()}.npz")
                    partition_npy = os.path.join(temp_dir, f"metis_parts_{os.getpid()}.npy")
                    
                    np.savez(edges_npz, src=cat_src, dst=cat_dst, num_nodes=num_nodes_val)
                    
                    script_dir = os.path.dirname(os.path.abspath(__file__))
                    runner_path = os.path.join(script_dir, "metis_runner.py")
                    
                    res = subprocess.run(
                        [sys.executable, runner_path, edges_npz, str(k), partition_npy],
                        capture_output=True,
                        text=True
                    )
                    
                    if os.path.exists(edges_npz):
                        os.remove(edges_npz)
                        
                    if res.returncode != 0:
                        err_msg = res.stderr or res.stdout
                        raise RuntimeError(
                            f"METIS partition subprocess exited with code {res.returncode}. Error: {err_msg}"
                        )
                        
                    partition_ids = np.load(partition_npy)
                    if os.path.exists(partition_npy):
                        os.remove(partition_npy)
                        
                    print("    Successfully partitioned using DGL METIS.")
                except Exception as e:
                    print(f"    DGL METIS failed or not available ({e}). Trying pymetis...")
                    try:
                        import pymetis
                        adjacency_list = [[] for _ in range(len(all_nids))]
                        for u, v in zip(edges_pd['u'], edges_pd['v']):
                            idx_u, idx_v = nmap[int(u)], nmap[int(v)]
                            adjacency_list[idx_u].append(idx_v)
                            adjacency_list[idx_v].append(idx_u)
                        n_cuts, membership = pymetis.partition(k, adjacency_list)
                        partition_ids = np.array(membership)
                        print("    Successfully partitioned using pymetis.")
                    except Exception as e2:
                        print(f"    pymetis failed or not available ({e2}). Falling back to igraph multilevel...")
                        import igraph as ig
                        u_mapped = np.searchsorted(all_nids, edges_pd['u'].values)
                        v_mapped = np.searchsorted(all_nids, edges_pd['v'].values)
                        el = zip(u_mapped, v_mapped)
                        G = ig.Graph(n=len(all_nids), edges=el, directed=False)
                        partition = G.community_multilevel()
                        partition_ids = np.zeros(len(all_nids), dtype=np.int32)
                        for ci, members in enumerate(partition):
                            for li in members:
                                partition_ids[li] = ci % k
                        print("    Successfully partitioned using igraph fallback.")
                
                id_to_comm = {int(all_nids[i]): int(partition_ids[i]) for i in range(len(all_nids))}
                comm_rows = list(id_to_comm.items())
                cschema   = StructType([StructField('id', _LT(), False),
                                        StructField('community_id', _LT(), False)])
                communities_df = spark.sparkContext.parallelize(comm_rows).toDF(cschema).cache()
            else:
                raise ValueError(f"Unknown algorithm '{alg}'. "
                                 "Use 'lpa', 'louvain', 'leiden', 'nk_leiden', 'igraph_lpa', or 'metis'.")

            # ── Absorb minor communities ──────────────────────────────────────
            # LPA leaves a long tail of small labels. Phase 2 then drops them or
            # buckets them into a misc partition, and Phase 3b carries every one as
            # an explicit minor node, which is what inflates the macro-graph and the
            # broadcast cost. Reassigning each minor-community vertex to whichever
            # major community it has the most edges into keeps those vertices in the
            # experiment and collapses the tail, without touching major communities.
            if merge_minor and min_size > 1:
                t_merge = time.time()
                sizes = communities_df.groupBy('community_id').count()
                major = sizes.filter(F.col('count') >= min_size).select('community_id').cache()
                n_major = major.count()
                n_before = sizes.count()

                if 0 < n_major < n_before:
                    node_comm = communities_df.select('id', 'community_id')
                    minor_ids = node_comm.join(major, on='community_id', how='left_anti').select('id')

                    dst_comm = (node_comm.withColumnRenamed('id', 'dst')
                                         .withColumnRenamed('community_id', 'dst_comm')
                                         .join(major.withColumnRenamed('community_id', 'dst_comm'),
                                               on='dst_comm', how='inner'))
                    votes = (edges_df
                             .join(minor_ids.withColumnRenamed('id', 'src'), on='src', how='inner')
                             .join(dst_comm, on='dst', how='inner')
                             .groupBy('src', 'dst_comm').count())
                    winner = (votes
                              .withColumn('_tie', F.xxhash64('src', 'dst_comm', F.lit(int(random_seed))))
                              .select('src', F.struct('count', '_tie', 'dst_comm').alias('v'))
                              .groupBy('src').agg(F.max('v').alias('bv'))
                              .select(F.col('src').alias('id'),
                                      F.col('bv.dst_comm').alias('merged_comm')))

                    communities_df = (node_comm
                                      .join(winner, on='id', how='left')
                                      .withColumn('community_id',
                                                  F.coalesce(F.col('merged_comm'),
                                                             F.col('community_id')))
                                      .select('id', 'community_id').cache())
                    n_after = communities_df.select('community_id').distinct().count()
                    print(f"    ✓ Minor-community absorption: {n_before:,} → {n_after:,} communities "
                          f"({n_major:,} major kept)  [{time.time()-t_merge:.1f}s]")
                else:
                    print(f"    ✓ No minor communities to absorb ({n_major:,} of {n_before:,} are major)")
                major.unpersist()

            t_s = time.time()
            # one file per core: createDataFrame(pandas) makes one partition per Arrow batch (500 rows), which gave
            # papers100M's T_pi 222,120 files (a cluster file system that allows 10,000 per directory); the rows are the same
            communities_df.coalesce(sc.defaultParallelism).write.format('delta').mode('overwrite')\
                          .save(p_alg['communities'])

            p1_times['write_s'] = time.time() - t_s
            runtime  = time.time() - t_alg
            n_comms  = communities_df.select('community_id').distinct().count()

            joined   = communities_df.join(nodes_df.select('id', 'label'),
                                           on='id', how='inner').toPandas()
            nmi      = normalized_mutual_info_score(
                           joined['label'].values, joined['community_id'].values)

            timing[('phase1', dataset, alg)] = runtime
            results[key] = {'n_comms': n_comms, 'runtime_s': runtime, 'nmi': nmi, 'times': p1_times}
            if alg in ('louvain', 'leiden', 'nk_leiden', 'igraph_lpa') and int(kwargs.get('c_max') or 0):
                results[key]['split_units'] = split_stats
            print(f"  ✓ [{alg}] {n_comms:,} communities | NMI={nmi:.4f} | {runtime:.1f}s")
            print("    steps: " + ", ".join(f"{k} {v:.1f}" for k, v in p1_times.items()))
            
            communities_df.unpersist()
            spark._jvm.System.gc()

        nodes_df.unpersist()
        edges_df.unpersist()
        spark._jvm.System.gc()

def print_phase1_stats(spark, datasets, algorithms, min_size, get_paths_fn, results):
    """Print per-algorithm community detection summary table with detailed vertex assignment stats."""
    from pyspark.sql import functions as F
    print("\n" + "="*70)
    print("  PHASE 1 SUMMARY")
    print("="*70)
    for dataset in datasets:
        p = get_paths_fn(dataset)
        print(f"\n  Dataset: {dataset}")
        print(f"  {'Algorithm':<12} {'#Comms':>10} {'NMI':>8} {'Runtime':>10}")
        print(f"  {'-'*12} {'-'*10} {'-'*8} {'-'*10}")
        for alg in algorithms:
            key = (dataset, alg)
            r   = results.get(key)
            if r is None:
                print(f"  {alg:<12}  (not run)")
                continue
            print(f"  {alg:<12} {r['n_comms']:>10,} {r['nmi']:>8.4f} {r['runtime_s']:>9.1f}s")

        try:
            total_graph_nodes = spark.read.format('delta').load(p['nodes']).count()
        except Exception:
            total_graph_nodes = None

        for alg in algorithms:
            p_alg = get_paths_fn(dataset, alg)
            print(f"\n  [{alg}] Community assignment details:")
            try:
                cd    = spark.read.format('delta').load(p_alg['communities'])
                sizes = cd.groupBy('community_id').count()
                st    = sizes.agg(F.min('count').alias('mn'),
                                  F.max('count').alias('mx'),
                                  F.avg('count').alias('avg'),
                                  F.percentile_approx('count', 0.5).alias('med')
                                  ).collect()[0]
                nt    = sizes.count()
                nv    = sizes.filter(F.col('count') >= min_size).count()

                total_assigned = cd.count()
                unique_assigned = cd.select('id').distinct().count()
                if total_graph_nodes:
                    unassigned = total_graph_nodes - unique_assigned
                    coverage_pct = 100.0 * unique_assigned / total_graph_nodes
                    print(f"    Vertices assigned: {unique_assigned:,} / {total_graph_nodes:,} "
                          f"({coverage_pct:.1f}% coverage)")
                    if unassigned > 0:
                        print(f"    Unassigned vertices: {unassigned:,}")
                else:
                    print(f"    Vertices assigned: {unique_assigned:,}")

                print(f"    Total communities: {nt:,} | Valid (≥{min_size}): {nv:,}")
                print(f"    Size stats: min={st['mn']:,}  max={st['mx']:,}  "
                      f"avg={st['avg']:.1f}  median={st['med']:,}")

                buckets = [
                    ('1-9',     1,     9),
                    ('10-99',   10,    99),
                    ('100-999', 100,   999),
                    ('1K-9999', 1000,  9999),
                    ('10K+',    10000, None),
                ]
                bucket_strs = []
                for label, lo, hi in buckets:
                    if hi is not None:
                        cnt = sizes.filter((F.col('count') >= lo) & (F.col('count') <= hi)).count()
                    else:
                        cnt = sizes.filter(F.col('count') >= lo).count()
                    if cnt > 0:
                        bucket_strs.append(f"{label}:{cnt:,}")
                print(f"    Size buckets: {' | '.join(bucket_strs)}")

                top10 = sizes.orderBy(F.desc('count')).limit(10).collect()
                top10_str = ', '.join([f"c{r['community_id']}={r['count']:,}" for r in top10])
                print(f"    Top-10 largest: {top10_str}")

            except Exception as e:
                print(f"    Could not load: {e}")
