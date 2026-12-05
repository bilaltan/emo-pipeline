import os
import sys
import time
import pandas as pd
import numpy as np

# Forward-compatibility shim for NumPy 1.x / 2.x cross-node pickle compatibility
try:
    import numpy.core as _np_core
    if 'numpy._core' not in sys.modules:
        sys.modules['numpy._core'] = _np_core
        sys.modules['numpy._core.numeric'] = _np_core.numeric
        sys.modules['numpy._core.multiarray'] = _np_core.multiarray
        sys.modules['numpy._core._multiarray_umath'] = getattr(_np_core, '_multiarray_umath', _np_core)
        sys.modules['numpy._core._exceptions'] = getattr(_np_core, '_exceptions', _np_core)
        sys.modules['numpy._core.umath'] = getattr(_np_core, 'umath', _np_core)
except Exception:
    pass

_DS_CACHE = {}
_LOOKUP_CACHE = {}
READ_COLS = ('read_s', 'read_gets', 'read_bytes')   # per unit, on top of Phase 3's result schema (utils.store_io)


def _encode_minor(ids, splits, correct, deg):
    """Outcomes on minor-community nodes as 'id,split,correct,deg;...' (split 1 = valid, 2 = test; deg -1 = CaaN's
    global model, else the node's edges into the scoring unit's members). Read back by _score_minor."""
    code = {'valid': 1, 'test': 2}
    return ";".join(f"{int(i)},{code[s]},{int(c)},{int(d)}"
                    for i, s, c, d in zip(ids, splits, correct, deg) if s in code)


def _score_minor(comm_pd):
    """Test and validation accuracy with minor-community nodes scored two ways: by CaaN's global model (Eq. 1),
    and by the trained unit they have the most edges into (they are its halo rows, Eq. 2), keeping the global
    model's prediction for nodes no trained unit holds. Major units count the same in both."""
    recs = [(cid, *map(int, t.split(","))) for cid, s in zip(comm_pd['community_id'], comm_pd['minor_scores'])
            if s for t in s.split(";")]
    m = pd.DataFrame(recs, columns=['community_id', 'id', 'split', 'correct', 'deg'])
    glob = m[m['deg'] < 0].set_index('id')
    unit = (m[m['deg'] >= 0].sort_values(['deg', 'community_id'], ascending=[False, True], kind='mergesort')
            .drop_duplicates('id').set_index('id'))
    reached = glob.index.isin(unit.index)
    by_unit = glob['correct'].to_numpy().copy()
    by_unit[reached] = unit.loc[glob.index[reached], 'correct'].to_numpy()
    major = comm_pd[comm_pd['community_id'] >= 0]
    out = {}
    for name, acc_col, n_col, code in (('acc', 'comm_test_acc', 'n_test', 2), ('val_acc', 'comm_val_acc', 'n_val', 1)):
        sel = (glob['split'] == code).to_numpy()
        hits, n = (major[acc_col] * major[n_col]).sum(), major[n_col].sum() + sel.sum()
        out[f'{name}_minor_global'] = float((hits + glob['correct'].to_numpy()[sel].sum()) / n) if n else 0.0
        out[f'{name}_minor_unit'] = float((hits + by_unit[sel].sum()) / n) if n else 0.0
    test = (glob['split'] == 2).to_numpy()
    out['minor_test_reached'] = float(reached[test].mean()) if test.any() else 0.0
    return out


def _comm_lookup(node_to_comm):
    """Dense id -> community array built once per worker.

    The per-edge form of this was a Python callable invoked through
    pandas .map for every edge in every unit, against a dict of every node in
    the graph (232,965 entries on Reddit). Phase 3b spent 145,947 executor
    seconds across 149 units; this is the hot path. Splitting communities into
    blocks multiplied the cost, so it is now vectorised and cached.
    """
    key = id(node_to_comm)
    hit = _LOOKUP_CACHE.get(key)
    if hit is None:
        import numpy as _np
        if node_to_comm:
            ids = _np.fromiter(node_to_comm.keys(), dtype=_np.int64, count=len(node_to_comm))
            cms = _np.fromiter(node_to_comm.values(), dtype=_np.int64, count=len(node_to_comm))
            arr = _np.full(int(ids.max()) + 1, -1, dtype=_np.int64)
            arr[ids] = cms
        else:
            arr = _np.zeros(0, dtype=_np.int64)
        _LOOKUP_CACHE.clear()
        _LOOKUP_CACHE[key] = arr
        hit = arr
    return hit


def _sorted_keys(mapping):
    """Sorted key array for vectorised membership tests, cached per worker."""
    key = ('keys', id(mapping))
    hit = _LOOKUP_CACHE.get(key)
    if hit is None:
        import numpy as _np
        hit = (_np.sort(_np.fromiter(mapping.keys(), dtype=_np.int64, count=len(mapping)))
               if mapping else _np.zeros(0, dtype=_np.int64))
        _LOOKUP_CACHE[key] = hit
    return hit

_MACRO_CACHE = {}


def _edge_arrays(edges):
    """(src, dst) int64 arrays of the macro-graph edges: an (E, 2) array (utils.macro_graph.load_macro) or a list of
    pairs (_build_macro)."""
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    return e[:, 0], e[:, 1]


def _cap_supers(sids, counts, cap):
    """The macro-graph cap: the `cap` super-node ids with the most edges (counts), ties to the
    lower community id (super id -1000 - c), as the halo cap ranks halo vertices."""
    sids, counts = np.asarray(sids, np.int64), np.asarray(counts, np.int64)
    return sids[np.lexsort((-1000 - sids, -counts))[:cap]]


def _macro_csr(url):
    """The stored macro-graph edges (p2_macro_edges: one file sorted by src, utils.macro_graph.write_macro), read once
    per worker process: super-node rows as CSR (sorted super ids, offsets, neighbour super ids as int32) and the edges
    touching minor nodes. Replaces the broadcast adjacency dict, 77M edges on papers100M (GBs of Python lists in
    every worker); the rows stream in, so the read holds one batch beyond the int32 neighbour array."""
    hit = _MACRO_CACHE.get(url)
    if hit is None:
        import pyarrow.parquet as pq
        from pipeline.utils.store_io import snapshot
        fs, files, _ = snapshot(url)
        pfs = [pq.ParquetFile(fs.open_input_file(f)) for f in files]
        nbr = np.empty(sum(p.metadata.num_rows for p in pfs), np.int32)
        k, sid, cnt, ms, md = 0, [], [], [], []
        for p in pfs:
            for b in p.iter_batches(batch_size=1 << 20, columns=['src', 'dst']):
                s, d = b.column(0).to_numpy(), b.column(1).to_numpy()
                ss = (s < 0) & (d < 0)
                ms.append(s[~ss]), md.append(d[~ss])
                s, d = s[ss], d[ss]
                if not len(s):
                    continue
                assert (np.diff(s) >= 0).all() and (not sid or s[0] >= sid[-1]), "p2_macro_edges is not sorted by src"
                u, c = np.unique(s, return_counts=True)
                if sid and u[0] == sid[-1]:
                    cnt[-1] += int(c[0])
                    u, c = u[1:], c[1:]
                sid += u.tolist()
                cnt += c.tolist()
                nbr[k:k + len(d)] = d
                k += len(d)
        hit = (np.asarray(sid, np.int64), np.concatenate([[0], np.cumsum(cnt, dtype=np.int64)]), nbr[:k],
               np.concatenate(ms).astype(np.int64) if ms else np.zeros(0, np.int64),
               np.concatenate(md).astype(np.int64) if md else np.zeros(0, np.int64))
        _MACRO_CACHE.clear()
        _MACRO_CACHE[url] = hit
    return hit


def _meta_edges(csr, supers, minors):
    """The macro-graph edges with both ends in a unit's context (its super-node ids and minor node ids), from
    _macro_csr: the edges the per-node loop over the broadcast adjacency collected, in another order."""
    sid, off, nbr, ms, md = csr
    supers, minors = np.asarray(supers, np.int64), np.asarray(minors, np.int64)
    out_s, out_d = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
    if len(sid) and len(supers):
        p = np.searchsorted(sid, supers).clip(0, len(sid) - 1)
        p = p[sid[p] == supers]
        lens = off[p + 1] - off[p]
        idx = np.repeat(off[p] - np.cumsum(lens) + lens, lens) + np.arange(int(lens.sum()))   # the rows, concatenated
        s, d = np.repeat(sid[p], lens), nbr[idx].astype(np.int64)
        keep = np.isin(d, supers)
        out_s.append(s[keep]), out_d.append(d[keep])
    ctx = np.concatenate([supers, minors])
    keep = np.isin(ms, ctx) & np.isin(md, ctx)
    out_s.append(ms[keep]), out_d.append(md[keep])
    return np.concatenate(out_s), np.concatenate(out_d)


def _get_dataset(url):
    if url not in _DS_CACHE:
        from pipeline.utils.partition_layout import open_dataset
        _DS_CACHE[url] = open_dataset({"url": url})
    return _DS_CACHE[url]

def _layout_dataset(spec):
    """pyarrow dataset for a Phase 2 table described by utils.partition_layout.table_layout()."""
    key = ("layout", spec["url"], len(spec.get("files") or ()), spec.get("part_col"), spec.get("emu"))
    if key not in _DS_CACHE:
        from pipeline.utils.partition_layout import open_dataset
        _DS_CACHE[key] = open_dataset(spec)
    return _DS_CACHE[key]


def _blk_filter(f, dataset, block, n_blocks, n_wblocks):
    """Adds the block's contiguous _blk range (utils.partition_layout.add_blk / blk_range) to a block read, so
    parquet row-group statistics skip the community's other blocks. Same rows: the id / src filter stays."""
    if not n_wblocks or block is None or "_blk" not in dataset.schema.names:
        return f
    import pyarrow.dataset as ds
    from pipeline.utils.partition_layout import blk_range
    lo, hi = blk_range(int(block), int(n_blocks or 1), int(n_wblocks))
    return f & (ds.field("_blk") >= lo) & (ds.field("_blk") <= hi)


def _load_communities_data_batch(nodes_url, edges_url, comm_ids, block=None, n_blocks=1, layout=None, n_wblocks=0):
    """Node rows and intra-unit edges of the given communities (and block).

    layout: utils.partition_layout.table_layout() of the run. With it, the scan reads
    the snapshot's files only and prunes partition directories (hive / hive_merged);
    without it, the table directory is scanned as before (range layout only).
    """
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    import pandas as pd

    # The block predicate is pushed into the Parquet scan, not applied after
    # loading. An oversized community must never be fully materialised in a
    # worker: Reddit community 7 is 175,781 rows once the 1-hop halo is counted
    # (49,094 members + 126,687 halo), and loading it whole killed the Python
    # worker. n_blocks is always a power of two, so id & (n-1) == id % n.
    _mask = int(n_blocks) - 1 if (block is not None and n_blocks and int(n_blocks) > 1) else None
    _base = ds.field("community_id").isin(comm_ids)
    from pipeline.utils.partition_layout import unit_dataset

    try:
        if layout is not None:
            from pipeline.utils.partition_layout import unit_filter
            nodes_ds = _layout_dataset(layout["nodes"])
            _base = unit_filter(layout["nodes"], comm_ids, layout.get("comm_to_part"))
        else:
            nodes_ds = _get_dataset(nodes_url)
        # range layout: only the files whose community_id stats can hold the units (13-20x on ogbn-arxiv with LPA communities)
        nodes_ds = unit_dataset(nodes_ds, comm_ids, _base)
        _f = _base if _mask is None else (
            _base & (pc.bit_wise_and(ds.field("id"), _mask) == int(block)))
        _f = _blk_filter(_f, nodes_ds, block, n_blocks, n_wblocks)
        nodes_pdf = nodes_ds.to_table(filter=_f, use_threads=True).to_pandas()
        nodes_pdf = nodes_pdf.drop(columns=[c for c in ('storage_part', '_blk') if c in nodes_pdf.columns])
        if len(nodes_pdf) > 0 and 'id' in nodes_pdf.columns:
            nodes_pdf = nodes_pdf.drop_duplicates(subset=['id', 'community_id']).reset_index(drop=True)
    except Exception as e:
        print(f"  ⚠ CAAN _load_communities_data_batch NODES ERROR: {e}")
        raise  # an empty unit would be scored as a result

    edges_pdf = _load_unit_edges(edges_url, comm_ids, block=block, n_blocks=n_blocks, layout=layout,
                                 n_wblocks=n_wblocks)
    return nodes_pdf, edges_pdf


def _load_unit_edges(edges_url, comm_ids, block=None, n_blocks=1, layout=None, n_wblocks=0):
    """Intra-unit edges for the given communities (and block), read from p2_edges."""
    import pyarrow.dataset as ds
    import pyarrow.compute as pc
    import pandas as pd

    _mask = int(n_blocks) - 1 if (block is not None and n_blocks and int(n_blocks) > 1) else None
    _base = ds.field("community_id").isin(comm_ids)
    from pipeline.utils.partition_layout import unit_dataset

    try:
        if layout is not None:
            from pipeline.utils.partition_layout import unit_filter
            edges_ds = _layout_dataset(layout["edges"])
            _base = unit_filter(layout["edges"], comm_ids, layout.get("comm_to_part"))
        else:
            edges_ds = _get_dataset(edges_url)
        edges_ds = unit_dataset(edges_ds, comm_ids, _base)
        # Filter on the source only. A cut edge's other end lives in another community and maps to its
        # super-node (or a minor node) whatever its id; requiring dst in this block kept only ~1/n of
        # them. Same-community neighbours in another block are not in this unit's node map, so the
        # worker drops them, as Phase 3 does.
        _f = _base if _mask is None else (
            _base & (pc.bit_wise_and(ds.field("src"), _mask) == int(block)))
        _f = _blk_filter(_f, edges_ds, block, n_blocks, n_wblocks)
        edges_pdf = edges_ds.to_table(filter=_f, use_threads=True).to_pandas()
        edges_pdf = edges_pdf.drop(columns=[c for c in ('storage_part', '_blk') if c in edges_pdf.columns])
        if len(edges_pdf) > 0 and 'src' in edges_pdf.columns and 'dst' in edges_pdf.columns:
            edges_pdf = (edges_pdf.drop_duplicates()
                         .sort_values(['community_id', 'src', 'dst'], kind='mergesort')
                         .reset_index(drop=True))
    except Exception as e:
        print(f"  ⚠ CAAN _load_communities_data_batch EDGES ERROR: {e}")
        raise

    return edges_pdf


def _train_minor_global_caan(dataset, gcn_cfg, dataset_cfg, caan_components, model_type, task_type='node_classification',
                              macro_cap=0,
                              device='cpu'):
    import os, time
    import numpy as np
    import pandas as pd
    import torch
    torch.set_flush_denormal(True)   # as every CPU trainer (make_caan_udf)
    import torch.nn as nn
    import torch.nn.functional as F
    
    super_nodes_dict = caan_components['super_nodes_dict']
    minor_nodes_dict = caan_components['minor_nodes_dict']
    caan_edges = caan_components['caan_edges']
    
    super_keys = list(super_nodes_dict.keys())
    minor_ids = list(minor_nodes_dict.keys())

    if len(minor_ids) == 0:
        return None
    e_src, e_dst = _edge_arrays(caan_edges)
    if macro_cap and len(super_keys) > macro_cap:
        # macro-graph cap: the macro_cap super-nodes with the most edges to minor nodes
        sup_end = np.where(e_src < 0, e_src, e_dst)[(e_src < 0) != (e_dst < 0)]
        keep = set((-1000 - _cap_supers(*np.unique(sup_end, return_counts=True), macro_cap)).tolist())
        super_keys = [c for c in super_keys if c in keep]
    super_ids = [-1000 - cid for cid in super_keys]
        
    cfg = dataset_cfg.get(dataset)
    if cfg is None:
        for k, v in dataset_cfg.items():
            if str(k).lower() == str(dataset).lower() or str(k).lower().replace('_', '-') == str(dataset).lower().replace('_', '-'):
                cfg = v
                break
    if cfg is None:
        cfg = {'in_feats': 128, 'num_classes': 10}

    feat_dim = int(cfg['in_feats'])
    num_classes = int(cfg['num_classes'])
    hidden_dim = gcn_cfg['hidden_dim']
    num_epochs = gcn_cfg['num_epochs']
    lr = gcn_cfg['lr']
    dropout = gcn_cfg['dropout']
    torch.manual_seed(int(gcn_cfg.get('seed', 42)))
    weight_decay = float(gcn_cfg.get('weight_decay', 5e-4))

    super_feats = [super_nodes_dict[cid] for cid in super_keys]
    minor_feats = [minor_nodes_dict[nid]['features'] for nid in minor_ids]
    
    if len(super_feats) > 0:
        super_feats = np.stack(super_feats).astype(np.float32)
    else:
        super_feats = np.empty((0, feat_dim), dtype=np.float32)
        
    if len(minor_feats) > 0:
        minor_feats = np.stack(minor_feats).astype(np.float32)
    else:
        minor_feats = np.empty((0, feat_dim), dtype=np.float32)
        
    feat_arr = np.concatenate([super_feats, minor_feats], axis=0)
    
    # L2 normalize
    feats_norms = np.linalg.norm(feat_arr, axis=1, keepdims=True)
    feat_arr = feat_arr / np.where(feats_norms > 0, feats_norms, 1.0)
    
    # Labels
    super_labels = np.full(len(super_ids), -1, dtype=np.int64)
    minor_labels = np.array([minor_nodes_dict[nid]['label'] for nid in minor_ids], dtype=np.int64)
    label_arr = np.concatenate([super_labels, minor_labels], axis=0)
    
    # Splits
    super_splits = ['none'] * len(super_ids)
    minor_splits = [minor_nodes_dict[nid]['split'] for nid in minor_ids]
    split_arr = super_splits + minor_splits
    
    # Mapping to indices
    node_map = {}
    idx = 0
    for nid in super_ids:
        node_map[nid] = idx
        idx += 1
    for nid in minor_ids:
        node_map[nid] = idx
        idx += 1
        
    # caan_edges to node_map's indices, vectorised (the per-edge loop over Python tuples: GBs and minutes on
    # papers100M's 77M edges); the edges in their order, both ends in node_map
    all_ids = np.asarray(super_ids + minor_ids, dtype=np.int64)
    order = np.argsort(all_ids, kind='stable')
    sorted_ids = all_ids[order]

    def _to_idx(x):
        p = np.searchsorted(sorted_ids, x).clip(0, len(sorted_ids) - 1)
        return np.where(sorted_ids[p] == x, order[p], -1)
    src_l, dst_l = _to_idx(e_src), _to_idx(e_dst)
    ok = (src_l >= 0) & (dst_l >= 0)
    src_l, dst_l = src_l[ok], dst_l[ok]
    
    if len(src_l) > 0:
        edges_stacked = np.stack([src_l, dst_l], axis=1)
        unique_edges = np.unique(edges_stacked, axis=0)
        src_l_g = unique_edges[:, 0]
        dst_l_g = unique_edges[:, 1]
    else:
        src_l_g = src_l
        dst_l_g = dst_l
        
    n_nodes = len(node_map)
    if len(src_l_g) > 0:
        mask = (src_l_g >= 0) & (src_l_g < n_nodes) & (dst_l_g >= 0) & (dst_l_g < n_nodes)
        src_l_g = src_l_g[mask]
        dst_l_g = dst_l_g[mask]
    n_edges = len(src_l_g)
    
    has_lbl = torch.tensor(label_arr >= 0, dtype=torch.bool)
    train_m = torch.tensor([s == 'train' and i >= len(super_ids) for i, s in enumerate(split_arr)], dtype=torch.bool) & has_lbl
    val_m   = torch.tensor([s == 'valid' and i >= len(super_ids) for i, s in enumerate(split_arr)], dtype=torch.bool) & has_lbl
    test_m  = torch.tensor([s == 'test'  and i >= len(super_ids) for i, s in enumerate(split_arr)], dtype=torch.bool) & has_lbl
    
    try:
        import dgl  # noqa: F401
    except ImportError:
        dgl = None  # no DGL wheel here: SAGE runs on PyG, as in the units
    is_pyg = (model_type in ('gat', 'gatv2', 'gcn', 'transformer', 'clusterscl', 'arma', 'asap')) or dgl is None
    if is_pyg:
        import torch_geometric
        pyg_edge_index = torch.stack([
            torch.tensor(src_l_g, dtype=torch.long),
            torch.tensor(dst_l_g, dtype=torch.long)
        ], dim=0)
        if model_type == 'gcn':   # GCN's normalized matrix, as the units and the full-graph baseline
            from pipeline.utils.backbones import backbone_adj
            pyg_edge_index = backbone_adj('gcn', src_l_g, dst_l_g, n_nodes)
        feat_t = torch.tensor(feat_arr, dtype=torch.float32)
        lbl_t = torch.tensor(label_arr, dtype=torch.long)
    else:
        import dgl
        import dgl.nn as dglnn
        g = dgl.graph((src_l_g, dst_l_g), num_nodes=n_nodes)
        g = dgl.to_simple(g)
        g = dgl.add_self_loop(g)
        g.ndata['feat'] = torch.tensor(feat_arr, dtype=torch.float32)
        g.ndata['label'] = torch.tensor(label_arr, dtype=torch.int64)
        feat_t, lbl_t = g.ndata['feat'], g.ndata['label']
        
    t_train_start = time.time()
    if model_type == 'gat':
        from torch_geometric.nn import GATConv
        class GATNet(nn.Module):
            def __init__(self, in_f, h, nc, num_heads=8):
                super().__init__()
                self.c1 = GATConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                self.c2 = GATConv(h, nc, heads=1, concat=False, dropout=dropout)
                self.dr = nn.Dropout(dropout)
            def forward(self, x, edge_index):
                x = F.elu(self.c1(x, edge_index))
                x = self.dr(x)
                x = self.c2(x, edge_index)
                return x
        model = GATNet(feat_arr.shape[1], hidden_dim, num_classes)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit = nn.CrossEntropyLoss()

    elif model_type in ('gcn', 'gatv2'):   # the units' and the full-graph baseline's layers (graph as SAGE's here)
        from pipeline.utils.backbones import Backbone
        model = Backbone(model_type, feat_arr.shape[1], hidden_dim, num_classes, dropout)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit = nn.CrossEntropyLoss()

    elif model_type == 'arma':
        from torch_geometric.nn import ARMAConv
        class ARMANet(nn.Module):
            def __init__(self, in_f, h, nc):
                super().__init__()
                self.c1 = ARMAConv(in_f, h, dropout=dropout)
                self.c2 = ARMAConv(h, nc, dropout=dropout)
                self.dr = nn.Dropout(dropout)
            def forward(self, x, edge_index):
                x = F.relu(self.c1(x, edge_index))
                x = self.dr(x)
                x = self.c2(x, edge_index)
                return x
        model = ARMANet(feat_arr.shape[1], hidden_dim, num_classes)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit = nn.CrossEntropyLoss()

    elif model_type == 'asap':
        from torch_geometric.nn import LEConv
        class ASAPNet(nn.Module):
            def __init__(self, in_f, h, nc):
                super().__init__()
                self.c1 = LEConv(in_f, h)
                self.c2 = LEConv(h, nc)
                self.dr = nn.Dropout(dropout)
            def forward(self, x, edge_index):
                x = F.relu(self.c1(x, edge_index))
                x = self.dr(x)
                x = self.c2(x, edge_index)
                return x
        model = ASAPNet(feat_arr.shape[1], hidden_dim, num_classes)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit = nn.CrossEntropyLoss()
        
    elif model_type == 'transformer':
        from torch_geometric.nn import TransformerConv
        class GraphTransformerNet(nn.Module):
            def __init__(self, in_f, h, nc, num_heads=8):
                super().__init__()
                self.c1 = TransformerConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                self.c2 = TransformerConv(h, nc, heads=1, concat=False, dropout=dropout)
                self.dr = nn.Dropout(dropout)
            def forward(self, x, edge_index):
                x = F.relu(self.c1(x, edge_index))
                x = self.dr(x)
                x = self.c2(x, edge_index)
                return x
        model = GraphTransformerNet(feat_arr.shape[1], hidden_dim, num_classes)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit = nn.CrossEntropyLoss()
        
    elif model_type == 'clusterscl':
        from torch_geometric.nn import GATConv
        class ELBO(nn.Module):
            def __init__(self, num_class, num_cluster, feat_dim, tau, kappa, eta, device):
                super().__init__()
                self.num_class = num_class
                self.num_cluster = num_cluster
                self.feat_dim = feat_dim
                self.tau = tau
                self.kappa = kappa
                self.eta = eta
                self.device = device
                self.prototype = nn.Parameter(torch.nn.init.uniform_(torch.Tensor(self.feat_dim, self.num_cluster), a=0, b=1))
                self.logSoftmax = torch.nn.LogSoftmax(dim=1)
            def forward(self, emb, emb2, y):
                features = torch.cat((emb, emb2), dim=0)
                batchSize = features.shape[0]
                y = y.contiguous().view(-1, 1)
                mask = torch.eq(y, y.T).float().to(self.device)
                mask = mask.repeat(2, 2)
                anchor_dot_cluster = torch.matmul(features, self.prototype)
                anchor_dot_contrast = torch.matmul(features, features.T)
                pi_logit = torch.div(anchor_dot_cluster, self.kappa)
                log_pi = self.logSoftmax(pi_logit + 1e-18)
                pi = torch.exp(log_pi)
                loss_0 = torch.mean(torch.sum(pi * log_pi, dim=1))
                align_cluster = anchor_dot_cluster.T.view(self.num_cluster, batchSize, 1).repeat(1, 1, batchSize)
                align_contrast = anchor_dot_contrast.repeat(self.num_cluster, 1).view(self.num_cluster, batchSize, batchSize)
                denom = torch.exp(align_cluster) + torch.exp(align_contrast) + 1e-18
                weight1 = torch.div(torch.exp(align_cluster), denom)
                weight2 = torch.div(torch.exp(align_contrast), denom)
                anchor_dot_augmentation = (weight1 * align_cluster + weight2 * align_contrast) / self.tau + 1e-18
                logits_max, _ = torch.max(anchor_dot_augmentation, dim=2, keepdim=True)
                logits = anchor_dot_augmentation - logits_max.detach()
                logits_mask = torch.scatter(
                    torch.ones_like(mask),
                    1,
                    torch.arange(batchSize).view(-1, 1).to(self.device),
                    0
                )
                mask = mask * logits_mask
                exp_logits = torch.exp(logits) * logits_mask
                log_logits = logits - torch.log(exp_logits.sum(2, keepdim=True) + 1e-18)
                normalized_logits = torch.exp(log_logits)
                log_logits_pos = torch.mul(log_logits, mask)
                normalized_logits_pos = torch.mul(normalized_logits, mask)
                pi_normalized_logits_pos = pi.T.view(self.num_cluster, batchSize, 1) * normalized_logits_pos
                posterior = torch.div(pi_normalized_logits_pos, torch.add(torch.sum(pi_normalized_logits_pos, 0), 1 - mask) + 1e-18)
                posterior = torch.mul(posterior, mask)
                pos_sum = torch.clamp(torch.sum(mask, 1), min=1.0)
                loss = -torch.mean(torch.div(torch.sum(torch.sum(posterior * (log_pi.T.view(self.num_cluster, batchSize, 1) + log_logits_pos - torch.log(posterior + 1e-18)), 0), 1), pos_sum))
                return loss + self.eta * loss_0

        class ClusterSCLModel(nn.Module):
            def __init__(self, in_f, h, nc, num_heads=8):
                super().__init__()
                self.encoder = GATNet(in_f, h, h, num_heads)
                self.proj_head = nn.Sequential(
                    nn.Linear(h, h),
                    nn.ReLU(),
                    nn.Linear(h, 128)
                )
                self.fc = nn.Linear(h, nc)
                self.dropout_layer = nn.Dropout(dropout)
            def forward(self, x, edge_index):
                z = self.encoder(x, edge_index)
                return self.fc(z)
            def get_embeddings_and_logits(self, x, edge_index):
                z = self.encoder(x, edge_index)
                proj = F.normalize(self.proj_head(z), p=2, dim=1)
                logits = self.fc(z)
                return z, proj, logits

        class GATNet(nn.Module):
            def __init__(self, in_f, h, nc, num_heads=8):
                super().__init__()
                self.c1 = GATConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                self.c2 = GATConv(h, nc, heads=1, concat=False, dropout=dropout)
                self.dr = nn.Dropout(dropout)
            def forward(self, x, edge_index):
                x = F.elu(self.c1(x, edge_index))
                x = self.dr(x)
                x = self.c2(x, edge_index)
                return x

        model = ClusterSCLModel(feat_arr.shape[1], hidden_dim, num_classes)
        elbo_loss_fn = ELBO(
            num_class=num_classes,
            num_cluster=max(2, num_classes),
            feat_dim=128,
            tau=0.07,
            kappa=0.1,
            eta=0.1,
            device=torch.device('cpu')
        )
        opt = torch.optim.Adam(list(model.parameters()) + list(elbo_loss_fn.parameters()), lr=lr, weight_decay=weight_decay)
        crit = nn.CrossEntropyLoss()
        
    elif dgl is None:
        # the units' PyG GraphSAGE (2 mean-SAGE layers + linear head)
        from torch_geometric.nn import SAGEConv
        class PyGSAGECommunity(nn.Module):
            def __init__(self, in_f, h, nc):
                super().__init__()
                self.c1, self.c2, self.fc = SAGEConv(in_f, h), SAGEConv(h, h), nn.Linear(h, nc)
                self.dr = nn.Dropout(dropout)
            def forward(self, x, edge_index):
                x = self.dr(torch.relu(self.c1(x, edge_index)))
                return self.fc(self.c2(x, edge_index))
        model = PyGSAGECommunity(feat_arr.shape[1], hidden_dim, num_classes)
        opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit  = nn.CrossEntropyLoss()

    else:
        import dgl.nn as dglnn
        class GraphSAGECommunity(nn.Module):
            def __init__(self, in_f, h, nc):
                super().__init__()
                self.c1 = dglnn.SAGEConv(in_f, h, 'mean')
                self.c2 = dglnn.SAGEConv(h,    h, 'mean')
                self.fc = nn.Linear(h, nc)
                self.dr = nn.Dropout(dropout)
            def forward(self, g, x):
                x = torch.relu(self.c1(g, x)); x = self.dr(x)
                x = self.c2(g, x)
                return self.fc(x)
            def encode(self, g, x):
                x = torch.relu(self.c1(g, x)); x = self.dr(x)
                return self.c2(g, x)
        model = GraphSAGECommunity(feat_arr.shape[1], hidden_dim, num_classes)
        opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        crit  = nn.CrossEntropyLoss()

    dev = torch.device(device)
    if dev.type != 'cpu':   # train on the GPU (Table B), score on the CPU as before
        if not is_pyg or model_type == 'clusterscl':
            raise ValueError(f"GPU training is wired for the PyG models (not clusterscl), got {model_type}")
        model.to(dev)
        feat_t, lbl_t, pyg_edge_index, train_m, val_m = (t.to(dev) for t in (feat_t, lbl_t, pyg_edge_index, train_m, val_m))

    import copy
    def _val_acc():
        model.eval()
        with torch.no_grad():
            pred = (model(feat_t, pyg_edge_index) if is_pyg else model(g, feat_t)).argmax(dim=1)
        model.train()
        return float((pred[val_m] == lbl_t[val_m]).float().mean())

    # Same selection as the units: best validation accuracy, checked every max(1, epochs // 40) epochs
    val_every = max(1, num_epochs // 40) if bool(val_m.any()) else 0
    best_val, best_state = -1.0, None
    model.train()
    for _ep in range(num_epochs):
        if val_every and _ep > 0 and _ep % val_every == 0:
            v = _val_acc()
            if v > best_val:
                best_val, best_state = v, copy.deepcopy(model.state_dict())
        if model_type == 'clusterscl':
            opt.zero_grad()
            z1, proj1, logits1 = model.get_embeddings_and_logits(feat_t, pyg_edge_index)
            z2, proj2, logits2 = model.get_embeddings_and_logits(feat_t, pyg_edge_index)
            loss_ce = crit(logits1[train_m], lbl_t[train_m])
            if train_m.sum() >= 2:
                loss_ce.backward(retain_graph=True)
                n_tr = train_m.sum().item()
                tr_indices = torch.where(train_m)[0]
                shuf_indices = tr_indices[torch.randperm(n_tr)]
                batch_size = 512
                for i in range(0, n_tr, batch_size):
                    b_idx = shuf_indices[i : i + batch_size]
                    p1_b = proj1[b_idx]
                    p2_b = proj2[b_idx]
                    y_b = lbl_t[b_idx]
                    loss_elbo_b = elbo_loss_fn(p1_b, p2_b, y_b)
                    scaled_elbo = loss_elbo_b * (len(b_idx) / n_tr)
                    is_last = (i + batch_size >= n_tr)
                    scaled_elbo.backward(retain_graph=not is_last)
            else:
                loss_ce.backward()
            opt.step()
        elif is_pyg:
            opt.zero_grad()
            logits = model(feat_t, pyg_edge_index)
            loss   = crit(logits[train_m], lbl_t[train_m])
            loss.backward()
            opt.step()
        else:
            logits = model(g, feat_t)
            loss   = crit(logits[train_m], lbl_t[train_m])
            opt.zero_grad(); loss.backward(); opt.step()
    if val_every:
        v = _val_acc()
        if v > best_val:
            best_val, best_state = v, copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    if dev.type != 'cpu':
        model.cpu()
        feat_t, lbl_t, pyg_edge_index, train_m, val_m = (t.cpu() for t in (feat_t, lbl_t, pyg_edge_index, train_m, val_m))

    train_time = time.time() - t_train_start

    model.eval()
    with torch.no_grad():
        if is_pyg:
            logits = model(feat_t, pyg_edge_index)
        else:
            logits = model(g, feat_t)
        preds = logits.argmax(dim=1)
        
    def safe_acc(mask):
        n = int(mask.sum())
        if n == 0:
            return 0.0, 0
        return float((preds[mask] == lbl_t[mask]).float().mean()), n
        
    comm_acc, n_test_node = safe_acc(test_m)
    bnd_acc, _ = safe_acc(test_m)
    int_acc, _ = safe_acc(test_m)
    val_acc, _ = safe_acc(val_m)
    _r = np.where((val_m | test_m).numpy())[0]
    _ok = (preds == lbl_t).numpy()
    minor_scores = _encode_minor([minor_ids[i - len(super_ids)] for i in _r], [split_arr[i] for i in _r],
                                 _ok[_r], [-1] * len(_r))

    return pd.DataFrame([{
        'community_id': -1,
        'n_nodes': len(minor_ids),
        'n_edges': n_edges,
        'n_train': int(train_m.sum()),
        'n_val': int(val_m.sum()),
        'n_test': n_test_node,
        'n_boundary': 0,
        'n_internal': len(minor_ids),
        'comm_test_acc': comm_acc,
        'comm_val_acc': val_acc,
        'minor_scores': minor_scores,
        'acc_gnn_head':  float(locals().get('acc_gnn_head', comm_acc)),
        'acc_mlp_head':  float(locals().get('acc_mlp_head', comm_acc)),
        'head_used':     str(locals().get('head_used', 'mlp')),
        'boundary_acc': bnd_acc,
        'internal_acc': int_acc,
        'comm_link_auc': 0.5,
        'size_bucket': 'small',
        'load_time_s': 0.0,
        'node_train_time_s': train_time,
        'link_train_time_s': 0.0,
        'peak_mem_mb': 0.0,
    }])

def make_caan_udf(super_nodes_dict_bc, minor_node_to_idx_bc, minor_feats_arr_bc,
                  minor_labels_arr_bc, minor_splits_arr_bc, minor_ids_arr_bc,
                  caan_adj_bc, node_to_comm_bc, major_comms_bc,
                  base_weights_bc=None, base_embeddings_bc=None, base_node_map_bc=None,
                  p2_nodes_url=None, p2_edges_url=None, p2_layout=None, device='cpu',
                  macro_edges_url=None, macro_cap=0):
    # macro_edges_url: each worker reads the stored macro-graph edges itself (_macro_csr) instead of caan_adj_bc;
    # halo_home: the unit's halo rows' home communities (ids sorted, homes), instead of node_to_comm_bc
    def _train_gnn_community_caan_single(pdf, comm_edges_pdf, halo_home=None):
        import os, time, subprocess, sys, resource
        import numpy as np
        import pandas as pd
        import inspect

        # 1. Dynamically resolve node site-packages to sys.path
        candidates = ["/mnt/tmp", "/mnt1/tmp", "/mnt2/tmp", "/mnt/spark", "/mnt1/spark", "/mnt2/spark", "/tmp"]
        worker_tmp = "/tmp"
        for c in candidates:
            if os.path.exists(c) and os.access(c, os.W_OK):
                worker_tmp = c
                break
        site_packages = f"{worker_tmp}/.local/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        if site_packages not in sys.path:
            sys.path.insert(0, site_packages)
        os.environ["PYTHONUSERBASE"] = f"{worker_tmp}/.local"

        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
        except Exception:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--user', '--quiet', '--no-cache-dir', 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            import torch
            import torch.nn as nn
            import torch.nn.functional as F

        try:
            if not hasattr(torch, '_orig_load_patched'):
                _orig = torch.load
                torch._orig_load_patched = _orig
                def _patched(*args, **kwargs):
                    sig = inspect.signature(_orig)
                    if 'weights_only' in sig.parameters:
                        kwargs['weights_only'] = False
                    return _orig(*args, **kwargs)
                torch.load = _patched
        except Exception:
            pass

        os.environ.setdefault('HOME', '/tmp')
        os.environ.setdefault('DGLBACKEND', 'pytorch')
        os.makedirs('/tmp/.dgl', exist_ok=True)

        try:
            import dgl
            import dgl.nn as dglnn
        except Exception:
            # No DGL here (EMR bootstrap installs it, local envs do not): SAGE runs on PyG. No pip install at run
            # time: it cost ~2.5 s per unit and let units in later worker processes switch to DGL mid-run.
            dgl = None
            dglnn = None

        try:
            omp_threads = int(os.environ.get('OMP_NUM_THREADS', '1'))
            torch.set_num_threads(omp_threads)
        except Exception:
            pass
        torch.set_flush_denormal(True)   # every CPU trainer does (also Cluster-GCN): denormals cost ~10x
        
        t_start = time.time()
        comm_id = int(pdf['community_id'].iloc[0])
        num_classes = int(pdf['_num_classes'].iloc[0])
        hidden_dim = int(pdf['_hidden'].iloc[0])
        num_epochs = int(pdf['_epochs'].iloc[0])
        lr = float(pdf['_lr'].iloc[0])
        dropout = float(pdf['_dropout'].iloc[0])
        task_type = str(pdf['_task_type'].iloc[0]) if '_task_type' in pdf.columns else 'node_classification'
        model_type = str(pdf['_model_type'].iloc[0]) if '_model_type' in pdf.columns else 'sage'
        
        import sys
        try:
            import numpy.core as _np_core
            if 'numpy._core' not in sys.modules:
                sys.modules['numpy._core'] = _np_core
                sys.modules['numpy._core.numeric'] = _np_core.numeric
                sys.modules['numpy._core.multiarray'] = _np_core.multiarray
                sys.modules['numpy._core._multiarray_umath'] = getattr(_np_core, '_multiarray_umath', _np_core)
                sys.modules['numpy._core._exceptions'] = getattr(_np_core, '_exceptions', _np_core)
                sys.modules['numpy._core.umath'] = getattr(_np_core, 'umath', _np_core)
        except Exception:
            pass

        super_nodes_dict = super_nodes_dict_bc.value
        minor_node_to_idx = minor_node_to_idx_bc.value
        raw_minor_feats = minor_feats_arr_bc.value
        raw_minor_labels = minor_labels_arr_bc.value
        raw_minor_splits = minor_splits_arr_bc.value
        raw_minor_ids = minor_ids_arr_bc.value
        caan_adj = caan_adj_bc.value
        node_to_comm = node_to_comm_bc.value
        major_comms = major_comms_bc.value
        
        if len(pdf) > 0 and 'id' in pdf.columns:
            # Sort by id before anything derives from row position. Everything
            # downstream — node_map, the local/super/minor index blocks, the member
            # mask, the link split permutation — is positional, and Spark does not
            # guarantee row order within a group. Without this the same input yields
            # different metrics between runs.
            pdf = (pdf.drop_duplicates(subset=['id'])
                      .sort_values('id', kind='mergesort')
                      .reset_index(drop=True))

        # Deterministic weight init per unit, matching Phase 3.
        seed = int(pdf['_seed'].iloc[0]) if '_seed' in pdf.columns else 42
        weight_decay = float(pdf['_wd'].iloc[0]) if '_wd' in pdf.columns else 5e-4
        probe_head = bool(pdf['_probe'].iloc[0]) if '_probe' in pdf.columns else True
        torch.manual_seed(seed + int(comm_id))
        np.random.seed((seed + int(comm_id)) % (2**32))

        local_feats = np.stack(pdf['features'].values).astype(np.float32)
        feat_dim = local_feats.shape[1]

        minor_feats_arr = np.array(raw_minor_feats, dtype=np.float32) if len(raw_minor_feats) > 0 else np.empty((0, feat_dim), dtype=np.float32)
        minor_labels_arr = np.array(raw_minor_labels, dtype=np.int64) if len(raw_minor_labels) > 0 else np.empty((0,), dtype=np.int64)
        minor_splits_arr = np.array(raw_minor_splits, dtype=object) if len(raw_minor_splits) > 0 else np.empty((0,), dtype=object)
        minor_ids_arr = np.array(raw_minor_ids, dtype=np.int64) if len(raw_minor_ids) > 0 else np.empty((0,), dtype=np.int64)
        
        local_ids = pdf['id'].values
        n_local = len(local_ids)

        # Use full configured num_epochs (e.g. 30 epochs)
        num_epochs = num_epochs
            
        # Warm-start logic safety floor
        if base_weights_bc is not None and model_type == 'sage':
            num_epochs = max(2, num_epochs)
        local_labels = np.array([int(v) if not pd.isna(v) else -1 for v in pdf['label'].values], dtype=np.int64)
        local_splits = list(pdf['split'].values)
        local_bnd = np.array([bool(v) if not (pd.isna(v) or v is None) else False for v in pdf['is_boundary'].values], dtype=bool)

        # Context the unit's model sees: 'macro' = super-nodes and minor nodes (Stage 3b), 'halo' = the 1-hop
        # halo only, 'none' = member-member edges only (Stage 3a). One code path, so stages differ in context only.
        context = str(pdf['_context'].iloc[0]) if '_context' in pdf.columns else 'macro'
        if context != 'macro':
            super_nodes_dict, minor_node_to_idx, caan_adj, major_comms = {}, {}, {}, set()
        if context == 'none' and comm_edges_pdf is not None and len(comm_edges_pdf) > 0 and 'is_member' in pdf.columns:
            _members = pdf.loc[pdf['is_member'].astype(bool), 'id'].values.astype(np.int64)
            comm_edges_pdf = comm_edges_pdf[np.isin(comm_edges_pdf['dst'].values.astype(np.int64), _members)]

        super_feats = []
        super_ids = []
        for cid, feat in super_nodes_dict.items():
            if cid != comm_id:
                super_feats.append(np.array(feat, dtype=np.float32) if not isinstance(feat, np.ndarray) else feat)
                super_ids.append(-1000 - cid)
                
        if len(super_feats) > 0:
            super_feats = np.stack(super_feats).astype(np.float32)
        else:
            super_feats = np.empty((0, feat_dim), dtype=np.float32)
            
        # 1. Map neighbors first to identify connected minor nodes
        if comm_edges_pdf is not None and len(comm_edges_pdf) > 0:
            exploded = pd.DataFrame({
                'id': comm_edges_pdf['src'].values,
                'neighbors': comm_edges_pdf['dst'].values
            })
        else:
            exploded = pd.DataFrame(columns=['id', 'neighbors'])
        connected_minor_ids = set()
        
        if len(exploded) > 0:
            exploded['neighbors'] = exploded['neighbors'].astype(np.int64)
            
            # Vectorised equivalent of the former per-edge map_dst callable:
            # a neighbour in another MAJOR community collapses to that
            # community's super-node id, everything else keeps its own id.
            _nbr = exploded['neighbors'].values.astype(np.int64)
            _wc = np.full(len(_nbr), -1, dtype=np.int64)
            if halo_home is not None:
                # a far end is one of the unit's halo rows (Phase 2); members stay -1 here, as their own
                # community below: neither collapses
                _hid, _hc = halo_home
                if len(_hid) > 0:
                    _p = np.searchsorted(_hid, _nbr).clip(0, len(_hid) - 1)
                    _f = _hid[_p] == _nbr
                    _wc[_f] = _hc[_p[_f]]
            else:
                _lut = _comm_lookup(node_to_comm)
                _in_range = (_nbr >= 0) & (_nbr < len(_lut))
                if len(_lut) > 0:
                    _wc[_in_range] = _lut[_nbr[_in_range]]
            _major_arr = _sorted_keys({c: 1 for c in major_comms}) if major_comms \
                else np.zeros(0, dtype=np.int64)
            _collapse = (_wc != comm_id) & (_wc >= 0) & np.isin(_wc, _major_arr)
            _mapped = np.where(_collapse, -1000 - _wc, _nbr)
            exploded['dst_mapped'] = _mapped

            # Minor nodes reachable from this unit, found by set arithmetic
            # rather than a Python loop over every distinct neighbour.
            _u = np.unique(_mapped)
            _u = _u[_u >= 0]
            if len(_u) > 0 and minor_node_to_idx:
                _minor_keys = _sorted_keys(minor_node_to_idx)
                _u = _u[np.isin(_u, _minor_keys)]
                if len(_u) > 0 and len(local_ids) > 0:
                    _u = _u[~np.isin(_u, np.asarray(local_ids, dtype=np.int64))]
                connected_minor_ids.update(int(x) for x in _u)

        if macro_cap and len(super_ids) > macro_cap:
            # macro-graph cap: above macro_cap other super-nodes, the unit keeps the macro_cap its
            # cut edges reach most and the meta-edges among them; its edges to the others drop out with them
            _hit = exploded['dst_mapped'].values if len(exploded) > 0 else np.zeros(0, np.int64)
            _keep = np.isin(np.asarray(super_ids, np.int64),
                            _cap_supers(*np.unique(_hit[_hit < 0], return_counts=True), macro_cap))
            super_ids = [s for s, k in zip(super_ids, _keep) if k]
            super_feats = super_feats[_keep]

        # 2. Slice minor node arrays using indexed positions (O(1) vector slice)
        minor_ids = list(connected_minor_ids)
        minor_indices = [minor_node_to_idx[nid] for nid in minor_ids]
        
        if len(minor_indices) > 0:
            minor_feats = minor_feats_arr[minor_indices]
            minor_labels_arr_sliced = minor_labels_arr[minor_indices]
            minor_splits = [minor_splits_arr[i] for i in minor_indices]
        else:
            minor_feats = np.empty((0, feat_dim), dtype=np.float32)
            minor_labels_arr_sliced = np.empty((0,), dtype=np.int64)
            minor_splits = []
            
        feat_arr = np.concatenate([local_feats, super_feats, minor_feats], axis=0)
        
        feat_norms = np.linalg.norm(feat_arr, axis=1, keepdims=True)
        feat_arr = feat_arr / np.where(feat_norms > 0, feat_norms, 1.0)
        
        super_labels = np.full(len(super_ids), -1, dtype=np.int64)
        label_arr = np.concatenate([local_labels, super_labels, minor_labels_arr_sliced], axis=0)
        
        super_splits = ['none'] * len(super_ids)
        split_arr = local_splits + super_splits + minor_splits
        
        super_bnd = np.full(len(super_ids), False, dtype=bool)
        minor_bnd = np.full(len(minor_ids), False, dtype=bool)
        bnd_arr = np.concatenate([local_bnd, super_bnd, minor_bnd], axis=0)
        
        node_map = {}
        idx = 0
        for nid in local_ids:
            node_map[int(nid)] = idx
            idx += 1
        for nid in super_ids:
            node_map[nid] = idx
            idx += 1
        for nid in minor_ids:
            node_map[int(nid)] = idx
            idx += 1
            
        src_l = []
        dst_l = []
        
        if len(exploded) > 0:
            exploded['src_idx'] = exploded['id'].map(node_map)
            exploded['dst_idx'] = exploded['dst_mapped'].map(node_map)
            
            valid = exploded.dropna(subset=['src_idx', 'dst_idx'])
            if len(valid) > 0:
                src_l.extend(valid['src_idx'].values.astype(np.int64))
                dst_l.extend(valid['dst_idx'].values.astype(np.int64))
                
        exclude_id = -1000 - comm_id
        valid_nodes_set = set(super_ids).union(set(minor_ids))

        if macro_edges_url and context == 'macro':
            # the same meta-edges from the worker's copy of the stored macro-graph (np.unique below fixes the order)
            _ms, _md = _meta_edges(_macro_csr(macro_edges_url), super_ids, minor_ids)
            if len(_ms):
                _nm = pd.Series(node_map)
                src_l = np.concatenate([np.asarray(src_l, np.int64), _nm.loc[_ms].to_numpy(np.int64)])
                dst_l = np.concatenate([np.asarray(dst_l, np.int64), _nm.loc[_md].to_numpy(np.int64)])
        else:
            # Meta-edges among super-nodes and minor nodes. Collected into lists and
            # converted once, rather than appending per edge, so the cost is a single
            # array build instead of two Python appends per meta-edge.
            _meta_s, _meta_d = [], []
            for u in valid_nodes_set:
                u_idx = node_map.get(u)
                if u_idx is None:
                    continue
                for v in caan_adj.get(u, []):
                    if v != exclude_id and v in valid_nodes_set:
                        v_idx = node_map.get(v)
                        if v_idx is not None:
                            _meta_s.append(u_idx)
                            _meta_d.append(v_idx)
            if _meta_s:
                src_l.extend(_meta_s)
                dst_l.extend(_meta_d)
                    
        src_l = np.array(src_l, dtype=np.int64)
        dst_l = np.array(dst_l, dtype=np.int64)
        
        if len(src_l) > 0:
            edges_stacked = np.stack([src_l, dst_l], axis=1)
            unique_edges = np.unique(edges_stacked, axis=0)
            src_l_g = unique_edges[:, 0]
            dst_l_g = unique_edges[:, 1]
        else:
            src_l_g = src_l
            dst_l_g = dst_l
            
        n_nodes = len(node_map)
        if len(src_l_g) > 0:
            mask = (src_l_g >= 0) & (src_l_g < n_nodes) & (dst_l_g >= 0) & (dst_l_g < n_nodes)
            src_l_g = src_l_g[mask]
            dst_l_g = dst_l_g[mask]
        n_edges = len(src_l_g)
        
        t_load = time.time() - t_start
        t_dgl_conv_start = time.time()
        
        # Only this community's own vertices count. `i < n_local` excludes super-
        # nodes and minor nodes, but the local block also holds the 1-hop halo Phase 2
        # borrows from neighbours, and those carry real labels and splits. Scoring
        # them here counts the same vertex once per community that borrows it, and
        # counts it in communities whose model never trained on its neighbourhood —
        # which is why halo-heavy datasets collapsed at this stage.
        from pipeline.utils.common import resolve_member_mask
        member_arr = resolve_member_mask(pdf, len(split_arr), n_local=n_local)

        train_m = torch.tensor([s == 'train' and member_arr[i] for i, s in enumerate(split_arr)], dtype=torch.bool)
        val_m   = torch.tensor([s == 'valid' and member_arr[i] for i, s in enumerate(split_arr)], dtype=torch.bool)
        test_m  = torch.tensor([s == 'test'  and member_arr[i] for i, s in enumerate(split_arr)], dtype=torch.bool)
        bnd_t   = torch.tensor(bnd_arr, dtype=torch.bool)

        # Undirected for message passing: the cut edges arrive as member -> super-node / minor node,
        # and members must receive that context.
        from pipeline.utils.common import undirected
        mp_src, mp_dst = undirected(src_l_g, dst_l_g, n_nodes)

        # GPU units run PyG, the baselines' SAGE: the worker shim above puts /tmp/.local first on sys.path, where
        # Phase 3's runtime pip install leaves DGL 1.1.3
        is_pyg = (model_type in ('gat', 'gatv2', 'gcn', 'transformer', 'clusterscl', 'arma', 'asap') or dgl is None
                  or device != 'cpu')
        if is_pyg:
            import torch_geometric
            pyg_edge_index = torch.stack([
                torch.tensor(mp_src, dtype=torch.long),
                torch.tensor(mp_dst, dtype=torch.long)
            ], dim=0)
            if model_type == 'sage':
                # the same mean SAGE by sparse matmul, as the baselines: the edge list makes PyG build an
                # edges x features message tensor, ~20 GB on Reddit's densest units. mp is symmetric, deduplicated.
                # CPU units too (AWS validation): 5.9x faster on one thread, same loss to 4 decimals
                pyg_edge_index = torch_geometric.utils.to_torch_csr_tensor(pyg_edge_index, size=(n_nodes, n_nodes))
            elif model_type in ('gcn', 'gatv2'):   # the full-graph baseline's graph input
                from pipeline.utils.backbones import backbone_adj
                pyg_edge_index = backbone_adj(model_type, mp_src, mp_dst, n_nodes)
            feat_t = torch.tensor(feat_arr, dtype=torch.float32)
            lbl_t = torch.tensor(label_arr, dtype=torch.long)
        else:
            g = dgl.graph((mp_src, mp_dst), num_nodes=n_nodes)
            g = dgl.to_simple(g)
            g = dgl.add_self_loop(g)
            g.ndata['feat']  = torch.tensor(feat_arr,  dtype=torch.float32)
            g.ndata['label'] = torch.tensor(label_arr, dtype=torch.int64)
            feat_t, lbl_t = g.ndata['feat'], g.ndata['label']

        t_dgl_conv = time.time() - t_dgl_conv_start
        node_train_time = 0.0
        comm_acc = 0.0
        bnd_acc = 0.0
        int_acc = 0.0
        val_acc = 0.0
        minor_scores = ''
        n_test_node = int(test_m.sum())
        
        run_node = (task_type in ('node_classification', 'both'))
        run_link = (task_type in ('link_prediction', 'both'))
        
        if run_node and train_m.sum() > 0:
            t_node_start = time.time()
            if model_type == 'gat':
                from torch_geometric.nn import GATConv
                class GATEncoder(nn.Module):
                    def __init__(self, in_f, h, num_heads=8):
                        super().__init__()
                        self.c1 = GATConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                        self.c2 = GATConv(h, h, heads=1, concat=False, dropout=dropout)
                        self.dr = nn.Dropout(dropout)
                    def forward(self, x, edge_index):
                        x = F.elu(self.c1(x, edge_index))
                        x = self.dr(x)
                        return self.c2(x, edge_index)
                class GATNet(nn.Module):
                    def __init__(self, in_f, h, nc):
                        super().__init__()
                        self.enc = GATEncoder(in_f, h)
                        self.fc = nn.Linear(h, nc)
                    def forward(self, x, edge_index):
                        z = self.enc(x, edge_index)
                        return self.fc(z)
                model = GATNet(feat_arr.shape[1], hidden_dim, num_classes)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                crit = nn.CrossEntropyLoss()
                
            elif model_type in ('gcn', 'gatv2'):   # the global model's and the full-graph baseline's layers
                from pipeline.utils.backbones import Backbone
                model = Backbone(model_type, feat_arr.shape[1], hidden_dim, num_classes, dropout)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                crit = nn.CrossEntropyLoss()

            elif model_type == 'arma':
                from torch_geometric.nn import ARMAConv
                class ARMAEncoder(nn.Module):
                    def __init__(self, in_f, h):
                        super().__init__()
                        self.c1 = ARMAConv(in_f, h, dropout=dropout)
                        self.c2 = ARMAConv(h, h, dropout=dropout)
                        self.dr = nn.Dropout(dropout)
                    def forward(self, x, edge_index):
                        x = F.relu(self.c1(x, edge_index))
                        x = self.dr(x)
                        return self.c2(x, edge_index)
                class ARMANet(nn.Module):
                    def __init__(self, in_f, h, nc):
                        super().__init__()
                        self.enc = ARMAEncoder(in_f, h)
                        self.fc = nn.Linear(h, nc)
                    def forward(self, x, edge_index):
                        z = self.enc(x, edge_index)
                        return self.fc(z)
                model = ARMANet(feat_arr.shape[1], hidden_dim, num_classes)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                crit = nn.CrossEntropyLoss()

            elif model_type == 'asap':
                from torch_geometric.nn import LEConv
                class ASAPEncoder(nn.Module):
                    def __init__(self, in_f, h):
                        super().__init__()
                        self.c1 = LEConv(in_f, h)
                        self.c2 = LEConv(h, h)
                        self.dr = nn.Dropout(dropout)
                    def forward(self, x, edge_index):
                        x = F.relu(self.c1(x, edge_index))
                        x = self.dr(x)
                        return self.c2(x, edge_index)
                class ASAPNet(nn.Module):
                    def __init__(self, in_f, h, nc):
                        super().__init__()
                        self.enc = ASAPEncoder(in_f, h)
                        self.fc = nn.Linear(h, nc)
                    def forward(self, x, edge_index):
                        z = self.enc(x, edge_index)
                        return self.fc(z)
                model = ASAPNet(feat_arr.shape[1], hidden_dim, num_classes)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                crit = nn.CrossEntropyLoss()
                
            elif model_type == 'transformer':
                from torch_geometric.nn import TransformerConv
                class GraphTransformerEncoder(nn.Module):
                    def __init__(self, in_f, h, num_heads=8):
                        super().__init__()
                        self.c1 = TransformerConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                        self.c2 = TransformerConv(h, h, heads=1, concat=False, dropout=dropout)
                        self.dr = nn.Dropout(dropout)
                    def forward(self, x, edge_index):
                        x = F.relu(self.c1(x, edge_index))
                        x = self.dr(x)
                        return self.c2(x, edge_index)
                class GraphTransformerNet(nn.Module):
                    def __init__(self, in_f, h, nc):
                        super().__init__()
                        self.enc = GraphTransformerEncoder(in_f, h)
                        self.fc = nn.Linear(h, nc)
                    def forward(self, x, edge_index):
                        z = self.enc(x, edge_index)
                        return self.fc(z)
                model = GraphTransformerNet(feat_arr.shape[1], hidden_dim, num_classes)
                opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                crit = nn.CrossEntropyLoss()
                
            elif model_type == 'clusterscl':
                from torch_geometric.nn import GATConv
                class ELBO(nn.Module):
                    def __init__(self, num_class, num_cluster, feat_dim, tau, kappa, eta, device):
                        super().__init__()
                        self.num_class = num_class
                        self.num_cluster = num_cluster
                        self.feat_dim = feat_dim
                        self.tau = tau
                        self.kappa = kappa
                        self.eta = eta
                        self.device = device
                        self.prototype = nn.Parameter(torch.nn.init.uniform_(torch.Tensor(self.feat_dim, self.num_cluster), a=0, b=1))
                        self.logSoftmax = torch.nn.LogSoftmax(dim=1)
                    def forward(self, emb, emb2, y):
                        features = torch.cat((emb, emb2), dim=0)
                        batchSize = features.shape[0]
                        y = y.contiguous().view(-1, 1)
                        mask = torch.eq(y, y.T).float().to(self.device)
                        mask = mask.repeat(2, 2)
                        anchor_dot_cluster = torch.matmul(features, self.prototype)
                        anchor_dot_contrast = torch.matmul(features, features.T)
                        pi_logit = torch.div(anchor_dot_cluster, self.kappa)
                        log_pi = self.logSoftmax(pi_logit + 1e-18)
                        pi = torch.exp(log_pi)
                        loss_0 = torch.mean(torch.sum(pi * log_pi, dim=1))
                        align_cluster = anchor_dot_cluster.T.view(self.num_cluster, batchSize, 1).repeat(1, 1, batchSize)
                        align_contrast = anchor_dot_contrast.repeat(self.num_cluster, 1).view(self.num_cluster, batchSize, batchSize)
                        denom = torch.exp(align_cluster) + torch.exp(align_contrast) + 1e-18
                        weight1 = torch.div(torch.exp(align_cluster), denom)
                        weight2 = torch.div(torch.exp(align_contrast), denom)
                        anchor_dot_augmentation = (weight1 * align_cluster + weight2 * align_contrast) / self.tau + 1e-18
                        logits_max, _ = torch.max(anchor_dot_augmentation, dim=2, keepdim=True)
                        logits = anchor_dot_augmentation - logits_max.detach()
                        logits_mask = torch.scatter(
                            torch.ones_like(mask),
                            1,
                            torch.arange(batchSize).view(-1, 1).to(self.device),
                            0
                        )
                        mask = mask * logits_mask
                        exp_logits = torch.exp(logits) * logits_mask
                        log_logits = logits - torch.log(exp_logits.sum(2, keepdim=True) + 1e-18)
                        normalized_logits = torch.exp(log_logits)
                        log_logits_pos = torch.mul(log_logits, mask)
                        normalized_logits_pos = torch.mul(normalized_logits, mask)
                        pi_normalized_logits_pos = pi.T.view(self.num_cluster, batchSize, 1) * normalized_logits_pos
                        posterior = torch.div(pi_normalized_logits_pos, torch.add(torch.sum(pi_normalized_logits_pos, 0), 1 - mask) + 1e-18)
                        posterior = torch.mul(posterior, mask)
                        pos_sum = torch.clamp(torch.sum(mask, 1), min=1.0)
                        loss = -torch.mean(torch.div(torch.sum(torch.sum(posterior * (log_pi.T.view(self.num_cluster, batchSize, 1) + log_logits_pos - torch.log(posterior + 1e-18)), 0), 1), pos_sum))
                        return loss + self.eta * loss_0

                class ClusterSCLModel(nn.Module):
                    def __init__(self, in_f, h, nc, num_heads=8):
                        super().__init__()
                        self.encoder = GATNet(in_f, h, h, num_heads)
                        self.proj_head = nn.Sequential(
                            nn.Linear(h, h),
                            nn.ReLU(),
                            nn.Linear(h, 128)
                        )
                        self.fc = nn.Linear(h, nc)
                        self.dropout_layer = nn.Dropout(dropout)
                    def forward(self, x, edge_index):
                        z = self.encoder(x, edge_index)
                        return self.fc(z)
                    def get_embeddings_and_logits(self, x, edge_index):
                        z = self.encoder(x, edge_index)
                        proj = F.normalize(self.proj_head(z), p=2, dim=1)
                        logits = self.fc(z)
                        return z, proj, logits

                class GATNet(nn.Module):
                    def __init__(self, in_f, h, nc, num_heads=8):
                        super().__init__()
                        self.c1 = GATConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                        self.c2 = GATConv(h, nc, heads=1, concat=False, dropout=dropout)
                        self.dr = nn.Dropout(dropout)
                    def forward(self, x, edge_index):
                        x = F.elu(self.c1(x, edge_index))
                        x = self.dr(x)
                        x = self.c2(x, edge_index)
                        return x

                model = ClusterSCLModel(feat_arr.shape[1], hidden_dim, num_classes)
                elbo_loss_fn = ELBO(
                    num_class=num_classes,
                    num_cluster=max(2, num_classes),
                    feat_dim=128,
                    tau=0.07,
                    kappa=0.1,
                    eta=0.1,
                    device=torch.device('cpu')
                )
                opt = torch.optim.Adam(list(model.parameters()) + list(elbo_loss_fn.parameters()), lr=lr, weight_decay=weight_decay)
                crit = nn.CrossEntropyLoss()
                
            elif is_pyg:
                # PyG realization of the default GraphSAGE backbone, used wherever
                # DGL has no wheel for the platform.
                from torch_geometric.nn import SAGEConv
                class PyGSAGEEncoder(nn.Module):
                    def __init__(self, in_f, h):
                        super().__init__()
                        self.c1 = SAGEConv(in_f, h)
                        self.c2 = SAGEConv(h, h)
                        self.dr = nn.Dropout(dropout)
                    def forward(self, x, edge_index):
                        x = torch.relu(self.c1(x, edge_index))
                        x = self.dr(x)
                        return self.c2(x, edge_index)
                class PyGSAGECommunity(nn.Module):
                    def __init__(self, in_f, h, nc):
                        super().__init__()
                        self.enc = PyGSAGEEncoder(in_f, h)
                        self.fc = nn.Linear(h, nc)
                    def forward(self, x, edge_index):
                        return self.fc(self.enc(x, edge_index))
                model = PyGSAGECommunity(feat_arr.shape[1], hidden_dim, num_classes)
                opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                crit  = nn.CrossEntropyLoss()

            else:
                class GraphSAGECommunity(nn.Module):
                    def __init__(self, in_f, h, nc):
                        super().__init__()
                        self.c1 = dglnn.SAGEConv(in_f, h, 'mean')
                        self.c2 = dglnn.SAGEConv(h,    h, 'mean')
                        self.fc = nn.Linear(h, nc)
                        self.dr = nn.Dropout(dropout)
                    def forward(self, g, x):
                        x = torch.relu(self.c1(g, x)); x = self.dr(x)
                        x = self.c2(g, x)
                        return self.fc(x)
                    def encode(self, g, x):
                        x = torch.relu(self.c1(g, x)); x = self.dr(x)
                        return self.c2(g, x)
                model = GraphSAGECommunity(feat_arr.shape[1], hidden_dim, num_classes)
                opt   = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
                crit  = nn.CrossEntropyLoss()

            # Warm-start weights load
            if base_weights_bc is not None and model_type == 'sage':
                try:
                    model.load_state_dict(base_weights_bc.value)
                except Exception:
                    pass

            dev = torch.device(device)
            if dev.type != 'cpu':   # train on the GPU (Table B), score on the CPU as before
                if model_type == 'clusterscl' or base_embeddings_bc is not None:
                    raise ValueError(f"GPU training is wired for the PyG models (not clusterscl, no warm-start "
                                     f"embeddings), got {model_type}")
                model.to(dev)
                feat_t, lbl_t, pyg_edge_index, train_m, val_m = (t.to(dev) for t in (feat_t, lbl_t, pyg_edge_index, train_m, val_m))

            # Embedding Regularization setup
            valid_emb_mask = None
            if base_embeddings_bc is not None and base_node_map_bc is not None:
                try:
                    global_node_map = base_node_map_bc.value
                    raw_emb = base_embeddings_bc.value
                    emb_arr = np.array(raw_emb, dtype=np.float32) if not isinstance(raw_emb, np.ndarray) else raw_emb
                    emb_idx = [global_node_map.get(int(nid), -1) for nid in local_ids]
                    emb_idx_clean = [idx if idx != -1 else 0 for idx in emb_idx]
                    global_emb_t = torch.tensor(emb_arr[emb_idx_clean], dtype=torch.float32)
                    valid_emb_mask = torch.tensor([idx != -1 for idx in emb_idx], dtype=torch.bool)
                except Exception:
                    pass

            # Train to the best validation accuracy with patience, as Phase 3 and the baselines do; a fixed
            # epoch budget made the two stages differ in training procedure, not only in context.
            import copy as _copy
            node_patience = int(pdf['_node_patience'].iloc[0]) if '_node_patience' in pdf.columns else 20
            val_every = max(1, num_epochs // 40)
            best_val_acc, best_state, waited = -1.0, None, 0

            def _val_acc():
                model.eval()
                with torch.no_grad():
                    if model_type == 'clusterscl':
                        lg = model.get_embeddings_and_logits(feat_t, pyg_edge_index)[2]
                    elif is_pyg:
                        lg = model(feat_t, pyg_edge_index)
                    else:
                        lg = model(g, feat_t)
                model.train()
                return float((lg[val_m].argmax(dim=1) == lbl_t[val_m]).float().mean())

            model.train()
            for _ep in range(num_epochs):
                if int(val_m.sum()) > 0 and _ep > 0 and _ep % val_every == 0:
                    v = _val_acc()
                    if v > best_val_acc:
                        best_val_acc, best_state, waited = v, _copy.deepcopy(model.state_dict()), 0
                    else:
                        waited += val_every
                        if waited >= node_patience:
                            break
                if model_type == 'clusterscl':
                    opt.zero_grad()
                    z1, proj1, logits1 = model.get_embeddings_and_logits(feat_t, pyg_edge_index)
                    z2, proj2, logits2 = model.get_embeddings_and_logits(feat_t, pyg_edge_index)
                    loss_ce = crit(logits1[train_m], lbl_t[train_m])
                    
                    # Apply regularization if applicable
                    if valid_emb_mask is not None and valid_emb_mask.sum() > 0:
                        try:
                            local_emb, _, _ = model.get_embeddings_and_logits(feat_t, pyg_edge_index)
                            local_emb_slice = local_emb[:n_local]
                            loss_reg = F.mse_loss(local_emb_slice[valid_emb_mask], global_emb_t[valid_emb_mask])
                            loss_ce = loss_ce + 0.01 * loss_reg
                        except Exception:
                            pass

                    if train_m.sum() >= 2:
                        loss_ce.backward(retain_graph=True)
                        n_tr = train_m.sum().item()
                        tr_indices = torch.where(train_m)[0]
                        shuf_indices = tr_indices[torch.randperm(n_tr)]
                        batch_size = 128
                        for i in range(0, n_tr, batch_size):
                            b_idx = shuf_indices[i : i + batch_size]
                            p1_b = proj1[b_idx]
                            p2_b = proj2[b_idx]
                            y_b = lbl_t[b_idx]
                            loss_elbo_b = elbo_loss_fn(p1_b, p2_b, y_b)
                            scaled_elbo = loss_elbo_b * (len(b_idx) / n_tr)
                            is_last = (i + batch_size >= n_tr)
                            scaled_elbo.backward(retain_graph=not is_last)
                    else:
                        loss_ce.backward()
                    opt.step()
                elif is_pyg:
                    opt.zero_grad()
                    logits = model(feat_t, pyg_edge_index)
                    loss   = crit(logits[train_m], lbl_t[train_m])
                    
                    # Apply regularization if applicable
                    if valid_emb_mask is not None and valid_emb_mask.sum() > 0:
                        try:
                            local_emb = model.enc(feat_t, pyg_edge_index)
                            local_emb_slice = local_emb[:n_local]
                            loss_reg = F.mse_loss(local_emb_slice[valid_emb_mask], global_emb_t[valid_emb_mask])
                            loss = loss + 0.01 * loss_reg
                        except Exception:
                            pass

                    loss.backward()
                    opt.step()
                else:
                    logits = model(g, feat_t)
                    loss   = crit(logits[train_m], lbl_t[train_m])
                    
                    # Apply regularization if applicable
                    if valid_emb_mask is not None and valid_emb_mask.sum() > 0:
                        try:
                            local_emb = model.encode(g, feat_t)
                            local_emb_slice = local_emb[:n_local]
                            loss_reg = F.mse_loss(local_emb_slice[valid_emb_mask], global_emb_t[valid_emb_mask])
                            loss = loss + 0.01 * loss_reg
                        except Exception:
                            pass

                    opt.zero_grad(); loss.backward(); opt.step()
            if int(val_m.sum()) > 0:
                v = _val_acc()
                if v > best_val_acc:
                    best_val_acc, best_state = v, _copy.deepcopy(model.state_dict())
            if best_state is not None:
                model.load_state_dict(best_state)
            if dev.type != 'cpu':
                model.cpu()
                feat_t, lbl_t, pyg_edge_index, train_m, val_m = (t.cpu() for t in (feat_t, lbl_t, pyg_edge_index, train_m, val_m))
            node_train_time = time.time() - t_node_start
            
            model.eval()
            with torch.no_grad():
                if is_pyg:
                    if model_type == 'clusterscl':
                        embed = model.encoder(feat_t, pyg_edge_index)
                    else:
                        embed = model.enc(feat_t, pyg_edge_index)
                else:
                    embed = model.encode(g, feat_t)
                embed_np = embed.cpu().numpy()

            import copy
            from torch.utils.data import TensorDataset, DataLoader

            class DownstreamNodeClassifierUDF(nn.Module):
                """Probe head sized from the data, matching Phase 3."""
                def __init__(self, input_dim, classes):
                    super().__init__()
                    h1 = max(64, min(input_dim, 4 * classes))
                    h2 = max(32, min(h1, 2 * classes))
                    self.layers = nn.Sequential(
                        nn.Linear(input_dim, h1),
                        nn.ReLU(),
                        nn.Linear(h1, h2),
                        nn.ReLU(),
                        nn.Linear(h2, classes)
                    )
                def forward(self, x):
                    return self.layers(x)

            input_dim = embed_np.shape[1]
            mlp_model = DownstreamNodeClassifierUDF(input_dim, num_classes)

            train_idx = np.where(train_m.numpy())[0]
            val_idx = np.where(val_m.numpy())[0]
            test_idx = np.where(test_m.numpy())[0]

            if probe_head and len(train_idx) > 0:
                train_embed = embed[train_idx]
                train_labels = lbl_t[train_idx]
                mlp_dataset = TensorDataset(train_embed, train_labels)
                mlp_loader = DataLoader(mlp_dataset, batch_size=128, shuffle=True)
                mlp_loss_fn = nn.CrossEntropyLoss()
                mlp_opt = torch.optim.Adam(mlp_model.parameters(), lr=0.001, weight_decay=weight_decay)

                best_acc = -1.0
                best_weights = copy.deepcopy(mlp_model.state_dict())

                for mlp_epoch in range(num_epochs):
                    mlp_model.train()
                    for x_b, y_b in mlp_loader:
                        mlp_opt.zero_grad()
                        y_pred = mlp_model(x_b)
                        loss_mlp = mlp_loss_fn(y_pred, y_b)
                        loss_mlp.backward()
                        mlp_opt.step()

                    if len(val_idx) > 0:
                        mlp_model.eval()
                        with torch.no_grad():
                            val_embed = embed[val_idx]
                            val_labels = lbl_t[val_idx]
                            y_pred_val = mlp_model(val_embed)
                            acc = (y_pred_val.argmax(dim=1) == val_labels).float().mean().item()
                            if acc > best_acc:
                                best_acc = acc
                                best_weights = copy.deepcopy(mlp_model.state_dict())
                    else:
                        best_weights = copy.deepcopy(mlp_model.state_dict())

                mlp_model.load_state_dict(best_weights)

            mlp_model.eval()
            with torch.no_grad():
                def _acc_of(pred_vec, mask):
                    n = int(mask.sum())
                    return float((pred_vec[mask] == lbl_t[mask]).float().mean()) if n else 0.0

                preds_mlp = mlp_model(embed).argmax(dim=1)
                gnn_logits = model(feat_t, pyg_edge_index) if is_pyg else model(g, feat_t)
                preds_gnn = gnn_logits.argmax(dim=1)
                # Without the probe head the GNN's own classifier predicts, as in every baseline.
                use_gnn = (not probe_head) or (_acc_of(preds_gnn, val_m) > _acc_of(preds_mlp, val_m)
                                               if int(val_m.sum()) > 0 else False)
                preds = preds_gnn if use_gnn else preds_mlp
                head_used = 'gnn' if use_gnn else 'mlp'
                acc_gnn_head = _acc_of(preds_gnn, test_m)
                acc_mlp_head = _acc_of(preds_mlp, test_m)

            def safe_acc(mask):
                n = int(mask.sum())
                if n == 0:
                    return 0.0, 0
                return float((preds[mask] == lbl_t[mask]).float().mean()), n

            comm_acc, n_test_node = safe_acc(test_m)
            bnd_acc,  _     = safe_acc(test_m & bnd_t)
            int_acc,  _     = safe_acc(test_m & ~bnd_t)
            val_acc,  _     = safe_acc(val_m)

            # This unit's predictions for the labelled minor-community nodes it holds (halo or context rows) and
            # their edges into its members, so the driver can score minor nodes by unit as well (_score_minor)
            _all = np.concatenate([np.asarray(local_ids, np.int64), np.asarray(super_ids, np.int64),
                                   np.asarray(minor_ids, np.int64)])
            _r = (np.where(np.isin(_all, _sorted_keys(minor_node_to_idx)) & ~member_arr & (label_arr >= 0))[0]
                  if minor_node_to_idx else [])   # Stage 3a context: no minor nodes (and no stale key cache)
            if len(_r):
                _deg = (np.bincount(dst_l_g[member_arr[src_l_g]], minlength=n_nodes)
                        + np.bincount(src_l_g[member_arr[dst_l_g]], minlength=n_nodes))
                minor_scores = _encode_minor(_all[_r], [split_arr[i] for i in _r],
                                             (preds == lbl_t).numpy()[_r], _deg[_r])

        link_train_time = 0.0
        comm_link_auc = 0.5
        test_edges_idx = []
        
        # Link prediction scores real vertex pairs only. The augmented graph also
        # carries meta-edges into super-nodes and minor nodes; those are context
        # for message passing, not prediction targets, and scoring them would
        # measure a different task from Stage 3a and make the two incomparable.
        # Local vertices occupy the first n_local positions of node_map.
        # Members only, matching Phase 3. `< n_local` excludes super-nodes and minor
        # nodes but still admits the 1-hop halo, so scoring against it makes Stage 3b
        # solve an easier problem than Stage 3a and inflates its AUC.
        _caan_member_idx = np.where(member_arr)[0].astype(np.int64)
        if n_edges > 0:
            _real_edge_pos = np.where(member_arr[src_l_g] & member_arr[dst_l_g])[0]
        else:
            _real_edge_pos = np.empty(0, dtype=np.int64)
        n_real_edges = len(_real_edge_pos)

        if run_link and n_real_edges >= 5:
            t_link_start = time.time()
            torch.manual_seed(seed)
            _real_pos_t = torch.tensor(_real_edge_pos, dtype=torch.int64)
            shuffled_edge_ids = _real_pos_t[torch.randperm(n_real_edges)]
            n_tr_edges = int(0.8 * n_real_edges)
            n_val_edges = int(0.1 * n_real_edges)

            max_local_train = min(10000, n_tr_edges)
            max_local_test = min(2000, n_real_edges - n_tr_edges - n_val_edges)

            train_edges_idx = shuffled_edge_ids[:max_local_train]
            test_edges_idx = shuffled_edge_ids[n_tr_edges + n_val_edges : n_tr_edges + n_val_edges + max_local_test]

            src_l_t = torch.tensor(src_l_g, dtype=torch.int64)
            dst_l_t = torch.tensor(dst_l_g, dtype=torch.int64)
            # Sorted int64 edge keys for vectorized rejection sampling. A Python set of
            # edge tuples costs several GB on a multi-million-edge macro-graph.
            _caan_edge_keys = np.unique(
                (np.asarray(src_l_g, dtype=np.int64) * np.int64(n_nodes)
                 + np.asarray(dst_l_g, dtype=np.int64))
            ) if len(src_l_g) > 0 else np.empty(0, dtype=np.int64)

            def sample_negative_edges_caan(pool, n_samples):
                """Uniform negatives over `pool`, with true edges rejected both ways."""
                if n_samples <= 0 or len(pool) < 2:
                    return (torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))
                n_pool = len(pool)
                kept_s, kept_d, collected = [], [], 0
                for _ in range(8):
                    need = n_samples - collected
                    c_s = torch.from_numpy(pool[torch.randint(0, n_pool, (max(need * 2, 1024),)).numpy()])
                    c_d = torch.from_numpy(pool[torch.randint(0, n_pool, (max(need * 2, 1024),)).numpy()])
                    keep = (c_s != c_d)
                    c_s, c_d = c_s[keep], c_d[keep]
                    if len(c_s) == 0:
                        continue
                    s_np = c_s.numpy().astype(np.int64)
                    d_np = c_d.numpy().astype(np.int64)
                    fwd = s_np * np.int64(n_nodes) + d_np
                    rev = d_np * np.int64(n_nodes) + s_np
                    ok = ~(np.isin(fwd, _caan_edge_keys) | np.isin(rev, _caan_edge_keys))
                    if ok.any():
                        kept_s.append(s_np[ok][:need])
                        kept_d.append(d_np[ok][:need])
                        collected += len(kept_s[-1])
                    if collected >= n_samples:
                        break
                if collected < n_samples:
                    # Corner case: a near-complete subgraph leaves too few true non-edges.
                    rem = n_samples - collected
                    kept_s.append(pool[torch.randint(0, n_pool, (rem,)).numpy()].astype(np.int64))
                    kept_d.append(pool[torch.randint(0, n_pool, (rem,)).numpy()].astype(np.int64))
                neg_s = np.concatenate(kept_s)[:n_samples]
                neg_d = np.concatenate(kept_d)[:n_samples]
                return (torch.from_numpy(neg_s.copy()), torch.from_numpy(neg_d.copy()))

            class CaaNLinkPredictor(nn.Module):
                def __init__(self, h, dropout=0.1):
                    super().__init__()
                    self.fc1 = nn.Linear(4 * h, h)
                    self.fc2 = nn.Linear(h, 1)
                    self.dr = nn.Dropout(dropout)
                def forward(self, h_src, h_dst):
                    diff = torch.abs(h_src - h_dst)
                    prod = h_src * h_dst
                    cat_feat = torch.cat([h_src, h_dst, diff, prod], dim=-1)
                    x = torch.relu(self.fc1(cat_feat))
                    x = self.dr(x)
                    return self.fc2(x).squeeze(-1)

            if is_pyg:
                if model_type == 'gat' or model_type == 'clusterscl':
                    from torch_geometric.nn import GATConv
                    class CaaNPyGEncoder(nn.Module):
                        def __init__(self, in_f, h, num_heads=8):
                            super().__init__()
                            self.c1 = GATConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                            self.c2 = GATConv(h, h, heads=1, concat=False, dropout=dropout)
                            self.dr = nn.Dropout(dropout)
                        def forward(self, x, edge_index):
                            x = F.elu(self.c1(x, edge_index))
                            x = self.dr(x)
                            return self.c2(x, edge_index)
                elif model_type == 'gatv2':
                    from torch_geometric.nn import GATv2Conv
                    class CaaNPyGEncoder(nn.Module):
                        def __init__(self, in_f, h, num_heads=8):
                            super().__init__()
                            self.c1 = GATv2Conv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                            self.c2 = GATv2Conv(h, h, heads=1, concat=False, dropout=dropout)
                            self.dr = nn.Dropout(dropout)
                        def forward(self, x, edge_index):
                            x = F.elu(self.c1(x, edge_index))
                            x = self.dr(x)
                            return self.c2(x, edge_index)
                elif model_type == 'arma':
                    from torch_geometric.nn import ARMAConv
                    class CaaNPyGEncoder(nn.Module):
                        def __init__(self, in_f, h):
                            super().__init__()
                            self.c1 = ARMAConv(in_f, h, dropout=dropout)
                            self.c2 = ARMAConv(h, h, dropout=dropout)
                            self.dr = nn.Dropout(dropout)
                        def forward(self, x, edge_index):
                            x = F.relu(self.c1(x, edge_index))
                            x = self.dr(x)
                            return self.c2(x, edge_index)
                elif model_type == 'asap':
                    from torch_geometric.nn import LEConv
                    class CaaNPyGEncoder(nn.Module):
                        def __init__(self, in_f, h):
                            super().__init__()
                            self.c1 = LEConv(in_f, h)
                            self.c2 = LEConv(h, h)
                            self.dr = nn.Dropout(dropout)
                        def forward(self, x, edge_index):
                            x = F.relu(self.c1(x, edge_index))
                            x = self.dr(x)
                            return self.c2(x, edge_index)
                elif model_type == 'transformer':
                    from torch_geometric.nn import TransformerConv
                    class CaaNPyGEncoder(nn.Module):
                        def __init__(self, in_f, h, num_heads=8):
                            super().__init__()
                            self.c1 = TransformerConv(in_f, h // num_heads, heads=num_heads, dropout=dropout)
                            self.c2 = TransformerConv(h, h, heads=1, concat=False, dropout=dropout)
                            self.dr = nn.Dropout(dropout)
                        def forward(self, x, edge_index):
                            x = F.relu(self.c1(x, edge_index))
                            x = self.dr(x)
                            return self.c2(x, edge_index)
                else:
                    from torch_geometric.nn import SAGEConv
                    class CaaNPyGEncoder(nn.Module):
                        def __init__(self, in_f, h):
                            super().__init__()
                            self.c1 = SAGEConv(in_f, h)
                            self.c2 = SAGEConv(h, h)
                            self.dr = nn.Dropout(dropout)
                        def forward(self, x, edge_index):
                            x = F.relu(self.c1(x, edge_index))
                            x = self.dr(x)
                            return self.c2(x, edge_index)

                encoder = CaaNPyGEncoder(feat_arr.shape[1], hidden_dim)
                predictor = CaaNLinkPredictor(hidden_dim, dropout=dropout)
                optimizer = torch.optim.Adam(
                    list(encoder.parameters()) + list(predictor.parameters()),
                    lr=lr, weight_decay=weight_decay
                )
                pyg_train_edge_index = torch.stack([src_l_t[train_edges_idx], dst_l_t[train_edges_idx]], dim=0)

                encoder.train()
                predictor.train()
                for _ in range(num_epochs):
                    h = encoder(feat_t, pyg_train_edge_index)
                    pos_src = src_l_t[train_edges_idx]
                    pos_dst = dst_l_t[train_edges_idx]
                    neg_src, neg_dst = sample_negative_edges_caan(_caan_member_idx, len(train_edges_idx))

                    pos_scores = predictor(h[pos_src], h[pos_dst])
                    neg_scores = predictor(h[neg_src], h[neg_dst])

                    scores = torch.cat([pos_scores, neg_scores])
                    labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
                    loss = nn.functional.binary_cross_entropy_with_logits(scores, labels)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                encoder.eval()
                predictor.eval()
                with torch.no_grad():
                    h = encoder(feat_t, pyg_train_edge_index)
                    test_src = src_l_t[test_edges_idx]
                    test_dst = dst_l_t[test_edges_idx]
                    if len(test_src) > 0:
                        pos_scores = predictor(h[test_src], h[test_dst])
                        neg_src, neg_dst = sample_negative_edges_caan(_caan_member_idx, len(test_src))
                        neg_scores = predictor(h[neg_src], h[neg_dst])
                        y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
                        y_scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
                        from sklearn.metrics import roc_auc_score
                        comm_link_auc = float(roc_auc_score(y_true, y_scores))
                    else:
                        comm_link_auc = 0.5
            else:
                train_g = dgl.graph((src_l_t[train_edges_idx], dst_l_t[train_edges_idx]), num_nodes=n_nodes)
                train_g = dgl.to_simple(train_g)
                train_g = dgl.add_self_loop(train_g)

                class CaaNDGLEncoder(nn.Module):
                    def __init__(self, in_f, h):
                        super().__init__()
                        self.c1 = dglnn.SAGEConv(in_f, h, 'mean')
                        self.c2 = dglnn.SAGEConv(h,    h, 'mean')
                        self.dr = nn.Dropout(dropout)
                    def forward(self, g, x):
                        x = torch.relu(self.c1(g, x)); x = self.dr(x)
                        x = self.c2(g, x)
                        return x

                encoder = CaaNDGLEncoder(feat_arr.shape[1], hidden_dim)
                predictor = CaaNLinkPredictor(hidden_dim, dropout=dropout)
                optimizer = torch.optim.Adam(
                    list(encoder.parameters()) + list(predictor.parameters()),
                    lr=lr, weight_decay=weight_decay
                )

                encoder.train()
                predictor.train()
                for _ in range(num_epochs):
                    pos_src = src_l_t[train_edges_idx]
                    pos_dst = dst_l_t[train_edges_idx]
                    neg_src, neg_dst = sample_negative_edges_caan(_caan_member_idx, len(train_edges_idx))

                    h = encoder(train_g, feat_t)
                    pos_scores = predictor(h[pos_src], h[pos_dst])
                    neg_scores = predictor(h[neg_src], h[neg_dst])

                    scores = torch.cat([pos_scores, neg_scores])
                    labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])
                    loss = nn.functional.binary_cross_entropy_with_logits(scores, labels)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                encoder.eval()
                predictor.eval()
                with torch.no_grad():
                    h = encoder(train_g, feat_t)
                    test_src = src_l_t[test_edges_idx]
                    test_dst = dst_l_t[test_edges_idx]
                    if len(test_src) > 0:
                        pos_scores = predictor(h[test_src], h[test_dst])
                        neg_src, neg_dst = sample_negative_edges_caan(_caan_member_idx, len(test_src))
                        neg_scores = predictor(h[neg_src], h[neg_dst])
                        y_true = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
                        y_scores = torch.cat([pos_scores, neg_scores]).cpu().numpy()
                        from sklearn.metrics import roc_auc_score
                        comm_link_auc = float(roc_auc_score(y_true, y_scores))
                    else:
                        comm_link_auc = 0.5
            link_train_time = time.time() - t_link_start

        peak_mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024.0
        bucket = 'large' if n_local > 200 else ('medium' if n_local >= 50 else 'small')

        return pd.DataFrame([{
            'community_id':  comm_id,
            'n_nodes':       n_local,
            'n_edges':       n_edges,
            'n_train':       int(train_m.sum()) if run_node else 0,
            'n_val':         int(val_m.sum()) if run_node else 0,
            'n_test':        n_test_node if run_node else len(test_edges_idx) if run_link else 0,
            'n_boundary':    int(bnd_t[:n_local].sum()),
            'n_internal':    n_local - int(bnd_t[:n_local].sum()),
            'comm_test_acc': comm_acc,
            'comm_val_acc':  val_acc,
            'minor_scores':  minor_scores,
        'acc_gnn_head':  float(locals().get('acc_gnn_head', comm_acc)),
        'acc_mlp_head':  float(locals().get('acc_mlp_head', comm_acc)),
        'head_used':     str(locals().get('head_used', 'mlp')),
            'acc_gnn_head':  float(locals().get('acc_gnn_head', comm_acc)),
            'acc_mlp_head':  float(locals().get('acc_mlp_head', comm_acc)),
            'head_used':     str(locals().get('head_used', 'mlp')),
            'boundary_acc':  bnd_acc,
            'internal_acc':  int_acc,
            'comm_link_auc': comm_link_auc,
            'size_bucket':   bucket,
            'load_time_s':   t_load,
            'node_train_time_s': node_train_time,
            'link_train_time_s': link_train_time,
            'peak_mem_mb':   peak_mem / 1e6,
        }])
        
    def _train_bin(manifest_pdf, load_batch, load_item, halo_home=None):
        # load_batch(comm_ids) -> (nodes_pdf, edges_pdf) for a whole bin;
        # load_item(comm_id, block, n_blocks, n_wblocks) -> the same for one bounded block.
        # Set inter-op and intra-op thread counts strictly on the worker
        try:
            import torch
            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)
        except Exception:
            pass

        import pandas as pd
        from pipeline.utils.store_io import STATS

        def _read(load, *a):
            # wall time of a unit's read, and its GETs / bytes when the store is metered (0 otherwise)
            g0, b0, t0 = STATS['gets'], STATS['bytes'], time.time()
            out = load(*a)
            return out, {'read_s': time.time() - t0, 'read_gets': float(STATS['gets'] - g0),
                         'read_bytes': float(STATS['bytes'] - b0)}

        # With blocking active each work item is one (community, block), so the
        # batch preload would defeat the bound; load per item instead.
        _has_blocks = ('_n_blocks' in manifest_pdf.columns
                       and int(manifest_pdf['_n_blocks'].max()) > 1)
        if _has_blocks:
            nodes_pdf_all = edges_pdf_all = pd.DataFrame()
        else:
            comm_ids = manifest_pdf['community_id'].unique().tolist()
            (nodes_pdf_all, edges_pdf_all), io = _read(load_batch, comm_ids)   # the bin's read, on its first row

        # pack_train (Table B row 3): the bin's coalesced work item of shared-directory units
        # trains one model on their union, on the row of its first unit
        _pk = set()
        if '_pack' in manifest_pdf.columns and not _has_blocks and manifest_pdf['_pack'].astype(bool).any():
            _packed = manifest_pdf['_pack'].astype(bool)
            _pk = set(manifest_pdf.loc[_packed, 'community_id'].astype(int))
            manifest_pdf = pd.concat([manifest_pdf[~_packed], manifest_pdf[_packed].iloc[:1]], ignore_index=True)

        results = []
        for _, row in manifest_pdf.iterrows():
            comm_id = int(row['community_id'])
            _sel = sorted(_pk) if comm_id in _pk else [comm_id]

            if _has_blocks:
                _nb = int(row['_n_blocks']) if '_n_blocks' in row else 1
                _bk = int(row['_block']) if '_block' in row else 0
                _nw = int(row['_n_wblocks']) if '_n_wblocks' in row else 0
                (pdf, comm_edges_pdf), io = _read(load_item, comm_id, _bk, _nb, _nw)
                # A block holding only halo rows has nothing to train on; fall
                # through to the empty-result path rather than train on no members.
                if len(pdf) > 0 and 'is_member' in pdf.columns:
                    try:
                        if int(pdf['is_member'].astype(bool).sum()) == 0:
                            pdf = pdf.iloc[0:0]
                    except Exception:
                        pass
            elif len(nodes_pdf_all) > 0:
                pdf = nodes_pdf_all[nodes_pdf_all['community_id'].isin(_sel)].copy()
            else:
                pdf = pd.DataFrame()

            if not _has_blocks:
                if len(edges_pdf_all) > 0:
                    comm_edges_pdf = edges_pdf_all[edges_pdf_all['community_id'].isin(_sel)].copy()
                else:
                    comm_edges_pdf = pd.DataFrame()
            if len(_sel) > 1 and len(pdf) > 0:
                # members first: the unit's dedup by id keeps a vertex that is one unit's member and another's halo
                pdf = pdf.sort_values('is_member', ascending=False, kind='mergesort').assign(community_id=comm_id)
                if len(comm_edges_pdf) > 0:
                    comm_edges_pdf = comm_edges_pdf.drop_duplicates(subset=['src', 'dst'])

            if pdf is None or len(pdf) == 0:
                results.append(pd.DataFrame([{
                    'community_id':   comm_id,
                    'n_nodes':        0, 'n_edges': 0, 'n_train': 0, 'n_val': 0, 'n_test': 0,
                    'n_boundary':     0, 'n_internal': 0, 'comm_test_acc': 0.0,
                    'comm_val_acc': 0.0, 'minor_scores': '',
                    'acc_gnn_head': 0.0, 'acc_mlp_head': 0.0, 'head_used': 'none',
                    'boundary_acc': 0.0,
                    'internal_acc':   0.0, 'comm_link_auc': 0.5, 'size_bucket': 'empty',
                    'load_time_s':    0.0, 'node_train_time_s': 0.0, 'link_train_time_s': 0.0, 'peak_mem_mb': 0.0,
                    **io}]))
                io = dict.fromkeys(io, 0.0)
                continue

            pdf['_num_classes'] = int(row['_num_classes'])
            pdf['_hidden']      = int(row['_hidden'])
            pdf['_epochs']      = int(row['_epochs'])
            pdf['_lr']          = float(row['_lr'])
            pdf['_dropout']     = float(row['_dropout'])
            pdf['_task_type']   = str(row['_task_type'])
            pdf['_model_type']  = str(row['_model_type'])
            for _c in ('_seed', '_node_patience'):
                if _c in row:
                    pdf[_c] = int(row[_c])
            if '_wd' in row:
                pdf['_wd'] = float(row['_wd'])
            if '_probe' in row:
                pdf['_probe'] = bool(row['_probe'])
            if '_context' in row:
                pdf['_context'] = str(row['_context'])

            _none = (np.zeros(0, np.int64), np.zeros(0, np.int64))
            res_row = _train_gnn_community_caan_single(
                pdf, comm_edges_pdf, None if halo_home is None else halo_home.get(comm_id, _none))
            results.append(res_row.assign(**io))
            io = dict.fromkeys(io, 0.0)

        if len(results) == 0:
            return pd.DataFrame(columns=[
                'community_id', 'n_nodes', 'n_edges', 'n_train', 'n_val', 'n_test',
                'n_boundary', 'n_internal', 'comm_test_acc', 'boundary_acc',
                'internal_acc', 'comm_link_auc', 'size_bucket', 'load_time_s',
                'node_train_time_s', 'link_train_time_s', 'peak_mem_mb', *READ_COLS, 'comm_val_acc', 'minor_scores'
            ])
        return pd.concat(results, ignore_index=True)

    def _train_gnn_bin_caan(key, manifest_pdf):
        return _train_direct(manifest_pdf)

    def _train_direct(manifest_pdf, halo_home=None):
        # Default (materialized partition table): every bin reads its own units
        # straight from p2_nodes/p2_edges with a community_id predicate. No data
        # moves between workers.
        return _train_bin(
            manifest_pdf,
            lambda ids: _load_communities_data_batch(p2_nodes_url, p2_edges_url, ids,
                                                     layout=p2_layout),
            lambda c, b, n, w: _load_communities_data_batch(
                p2_nodes_url, p2_edges_url, [c], block=b, n_blocks=n, layout=p2_layout, n_wblocks=w),
            halo_home)

    def _train_gnn_bin_caan_ctx(key, ctx_pdf, manifest_pdf):
        # Direct path with a stored macro-graph: the bin's units' halo rows with their home
        # communities arrive by cogroup, instead of a broadcast map of every node (111M on papers100M)
        import numpy as np
        ctx_pdf = ctx_pdf.sort_values('id', kind='mergesort')
        homes = {int(c): (g['id'].to_numpy(np.int64), g['home'].to_numpy(np.int64))
                 for c, g in ctx_pdf.groupby('community_id', sort=False)}
        return _train_direct(manifest_pdf, homes)

    def _train_gnn_bin_caan_joined(key, nodes_pdf, manifest_pdf):
        # Global-join path (normalized partition table): the bin's node rows,
        # already joined with their features, arrive through Spark's shuffle
        # (cogroup with the manifest). Edges are read from p2_edges as above.
        import pandas as pd
        if len(nodes_pdf) > 0:
            nodes_pdf = (nodes_pdf.drop_duplicates(subset=['id', 'community_id'])
                                  .reset_index(drop=True))
        unit_cols = [c for c in nodes_pdf.columns if c not in ('_block', 'bin_id')]

        def _batch(ids):
            nodes = nodes_pdf[unit_cols] if len(nodes_pdf) > 0 else pd.DataFrame()
            return nodes, _load_unit_edges(p2_edges_url, ids, layout=p2_layout)

        def _item(c, b, n, w=0):
            if len(nodes_pdf) == 0:
                return pd.DataFrame(), _load_unit_edges(p2_edges_url, [c], block=b, n_blocks=n,
                                                        layout=p2_layout, n_wblocks=w)
            sel = nodes_pdf[(nodes_pdf['community_id'] == c) & (nodes_pdf['_block'] == b)]
            nodes = sel[unit_cols].reset_index(drop=True) if len(sel) > 0 else pd.DataFrame()
            return nodes, _load_unit_edges(p2_edges_url, [c], block=b, n_blocks=n, layout=p2_layout,
                                           n_wblocks=w)

        return _train_bin(manifest_pdf, _batch, _item)

    # Exposed so the per-community path can be driven directly (local validation,
    # unit tests) without going through the Delta-backed batch loader.
    _train_gnn_bin_caan.community_fn = _train_gnn_community_caan_single
    # cogroup UDF for node_loading='global_join'
    _train_gnn_bin_caan.joined_fn = _train_gnn_bin_caan_joined
    # cogroup UDF for the direct path with halo homes (run_phase3b's lean path)
    _train_gnn_bin_caan.ctx_fn = _train_gnn_bin_caan_ctx
    return _train_gnn_bin_caan


def _build_macro(spark, nodes_w_comm, comms_df, raw_edges_df, p_alg, major_comms, node_to_comm_bc, major_comms_bc,
                 tiny_comm_handling):
    """CaaN's macro-graph built from p2_nodes and the raw tables, as every run did before Phase 2 stored it
    (utils.macro_graph). Kept for stores without it."""
    from pyspark.sql import functions as F
    from pipeline.utils.partition_join import join_features
    from pipeline.utils.macro_graph import mean_features
    # Compute super-node features for major communities
    major_nodes_df = nodes_w_comm.filter(F.col('community_id').isin(list(major_comms)))
    if 'is_member' in major_nodes_df.columns:
        # the centroid is the community's own vertices, not the halo it borrows
        major_nodes_df = major_nodes_df.filter(F.col('is_member'))
    mean_df = major_nodes_df.groupBy('community_id').applyInPandas(
        mean_features,
        schema='community_id long, mean_features array<float>'
    )
    super_nodes_dict = {
        int(row['community_id']): [float(x) for x in row['mean_features']]
        for row in mean_df.collect()
    }

    # CaaN Eq. 1: nodes of minor communities (Phase 1 ids, < min_size) are learned by the global model on
    # the CaaN graph and are its only output. Only when Phase 2 dropped them from the units (tiny 'drop');
    # 'misc'/'keep' already score them in units. Phase 2 does not carry them, so read the raw tables.
    if tiny_comm_handling == 'drop':
        minor_part = (comms_df.filter(~F.col('community_id').isin(list(major_comms)))
                      .withColumn('is_boundary', F.lit(False)).withColumn('is_member', F.lit(True)))
        minor_nodes_pd = join_features(spark, p_alg, partition_df=minor_part).toPandas()
    else:
        minor_nodes_pd = pd.DataFrame()
    minor_nodes_dict = {}
    for _, row in minor_nodes_pd.iterrows():
        minor_nodes_dict[int(row['id'])] = {
            'features': [float(x) for x in row['features']],
            'label': int(row['label']) if not pd.isna(row['label']) else -1,
            'split': str(row['split'])
        }

    def map_edges(iterator):
        import sys
        try:
            import numpy.core as _np_core
            if 'numpy._core' not in sys.modules:
                sys.modules['numpy._core'] = _np_core
                sys.modules['numpy._core.numeric'] = _np_core.numeric
                sys.modules['numpy._core.multiarray'] = _np_core.multiarray
                sys.modules['numpy._core._multiarray_umath'] = getattr(_np_core, '_multiarray_umath', _np_core)
                sys.modules['numpy._core._exceptions'] = getattr(_np_core, '_exceptions', _np_core)
        except Exception:
            pass
        n2c = node_to_comm_bc.value
        maj = major_comms_bc.value
        for row in iterator:
            u, v = int(row.src), int(row.dst)
            u_comm = n2c.get(u, -1)
            v_comm = n2c.get(v, -1)
            u_mapped = -1000 - u_comm if u_comm in maj else u
            v_mapped = -1000 - v_comm if v_comm in maj else v
            if u_mapped != v_mapped:
                yield (u_mapped, v_mapped)

    print("    - Computing global CAAN edges map-side (shuffless RDD partitioning)...")
    caan_edges = (raw_edges_df.rdd
                  .mapPartitions(map_edges)
                  .distinct()
                  .collect())
    return super_nodes_dict, minor_nodes_dict, caan_edges

def run_phase3b(spark, sc, datasets, algorithms, use_global_mapping,
                dataset_cfg, gcn_cfg, get_paths_fn, timing, results, **kwargs):
    """
    Train GNN models per community using Spark groupBy().applyInPandas() with CaaN Global Graph.
    Optimized for massive EMR clusters and shuffless execution.

    node_loading (kwarg) chooses how a bin gets its units' node rows:
      'direct'      -- read from the materialized partition table (p2_nodes with
                       features) inside the worker, one community_id-filtered
                       scan per bin; no exchange between workers. LakeGRL default.
      'global_join' -- one Spark join of the whole partition table with the whole
                       raw nodes/masks tables, then a shuffle of the joined rows
                       to their bins (cogroup with the manifest). Needed when
                       p2_nodes is normalized (no features).
      'auto'        -- 'direct' for a materialized p2_nodes, else 'global_join'.
    """
    task_type = kwargs.get('task_type', 'node_classification')
    gnn_models = kwargs.get('models', ['sage'])
    min_size = kwargs.get('min_size', 100)
    # Phase 3 bounds every training unit; Phase 3b did not, and trained whole
    # communities in a single worker. Same caps, read from the same config keys.
    max_nodes_per_community = int(kwargs.get('max_nodes_per_community', 20000) or 0)
    block_oversized = bool(kwargs.get('block_oversized', True))
    node_loading = kwargs.get('node_loading', 'auto')
    if node_loading not in ('auto', 'direct', 'global_join'):
        raise ValueError(f"node_loading must be 'auto', 'direct' or 'global_join', got {node_loading!r}")

    from pyspark.sql import functions as F
    from pipeline.phases.phase3_training import _make_result_schema
    from pipeline.utils.partition_join import is_materialized, load_unit_nodes, attach_units, join_features
    from pipeline.utils.partition_layout import table_layout as _p2_table_layout
    from pyspark.sql.types import DoubleType, StringType
    result_schema = _make_result_schema()
    for _c in READ_COLS:
        result_schema = result_schema.add(_c, DoubleType())
    result_schema = result_schema.add('comm_val_acc', DoubleType()).add('minor_scores', StringType())
    # who scores minor-community nodes in the reported accuracy: CaaN's global model (Eq. 1) or the unit they have
    # most edges into; both are computed and recorded either way (_score_minor)
    minor_score = kwargs.get('minor_score', 'global')
    if minor_score not in ('global', 'unit'):
        raise ValueError(f"minor_score must be 'global' or 'unit', got {minor_score!r}")
    # utils.store_io.parse_emu(): None reads the store as it is (local disk or S3, by URL); (0, 0) counts GETs and
    # bytes; (latency_ms, MB/s) emulates S3 on a local store
    s3_emu = kwargs.get('s3_emu')
    # macro-graph cap: above this many super-nodes a unit keeps the ones its cut edges reach most,
    # the global model the ones with the most edges to minor nodes (0: every super-node, as before)
    macro_cap = int(kwargs.get('macro_cap') or 0)

    for dataset in datasets:
        cfg = dataset_cfg.get(dataset)
        if cfg is None:
            for k, v in dataset_cfg.items():
                if str(k).lower() == str(dataset).lower() or str(k).lower().replace('_', '-') == str(dataset).lower().replace('_', '-'):
                    cfg = v
                    break
        if cfg is None:
            cfg = {'in_feats': 128, 'num_classes': 10}
        p = get_paths_fn(dataset)
        
        # Load raw nodes and edges
        raw_nodes_df = spark.read.format('delta').load(p['nodes'])
        raw_edges_df = spark.read.format('delta').load(p['edges'])
        
        for alg in algorithms:
            p_alg = get_paths_fn(dataset, alg)
            
            # Load community assignments and p2_nodes. A materialized p2_nodes
            # already contains split, features, community_id and is_boundary; a
            # normalized one is joined with the raw nodes/masks tables.
            comms_df = spark.read.format('delta').load(p_alg['communities'])
            p2_table = spark.read.format('delta').load(p_alg['p2_nodes']).drop('storage_part')
            materialized = is_materialized(p2_table)
            loading = node_loading if node_loading != 'auto' else (
                'direct' if materialized else 'global_join')
            if loading == 'direct' and not materialized:
                raise ValueError("node_loading='direct' needs a materialized p2_nodes "
                                 "(run Phase 2 with partition_table_mode='materialized')")
            nodes_w_comm = p2_table if materialized else load_unit_nodes(spark, p_alg, p2_table)
            print(f"  [Phase 3b] p2_nodes is {'materialized' if materialized else 'normalized'}; "
                  f"node loading: {loading}")
            
            # Compute community sizes
            comm_sizes = comms_df.groupBy('community_id').count().collect()
            
            major_comms = set()
            minor_comms = set()
            for row in comm_sizes:
                cid = row['community_id']
                cnt = row['count']
                if cnt >= min_size:
                    major_comms.add(cid)
                else:
                    minor_comms.add(cid)
            
            print(f"  Dataset: {dataset} | Algorithm: {alg}")
            print(f"    - Major communities (>= {min_size}): {len(major_comms)}")
            print(f"    - Minor communities (< {min_size}): {len(minor_comms)}")
            
            if len(major_comms) == 0:
                print("    - No major communities found, skipping Phase 3b.")
                continue
                
            # Stage 3a (context none) and the halo ablation build no macro-graph: skip its Spark jobs.
            context = kwargs.get("context", "macro")
            t_macro = time.time()
            # The units map a cut edge's far end to its super-node by its community (and the old build maps the raw
            # edges with it): Phase 1's node -> community map, broadcast.
            from pipeline.utils import macro_graph as _macro
            macro_stored = context == "macro" and _macro.stored(spark, p_alg)
            # lean: with a stored macro-graph and direct loading, each bin gets its units' halo
            # homes by cogroup and each worker reads the macro edges itself: no map of every node and no adjacency
            # broadcast to the workers (111M nodes / 77M macro edges on papers100M)
            lean = macro_stored and loading == 'direct' and 'is_member' in p2_table.columns
            node_to_comm_pd = (_macro.read_small(p_alg['communities'])[['id', 'community_id']]
                               if context == "macro" and not lean else pd.DataFrame({'id': [], 'community_id': []}))
            node_to_comm = {int(k): int(v) for k, v in zip(node_to_comm_pd['id'], node_to_comm_pd['community_id'])}

            node_to_comm_bc = sc.broadcast(node_to_comm)
            major_comms_bc = sc.broadcast(set(int(x) for x in major_comms))
            if context == "macro":   # part of caan_macro_load: the units' map, needed with a stored macro-graph too
                timing[('caan_comm_map', dataset, alg)] = time.time() - t_macro

            # the macro-graph is part of Phase 2's materialized view (utils.macro_graph); read it
            # when Phase 2 stored it with this p2_nodes, instead of rebuilding it from the raw edge table every run
            if macro_stored:
                super_nodes_dict, minor_nodes_dict, caan_edges = _macro.load_macro(spark, p_alg)
            elif context == "macro":
                super_nodes_dict, minor_nodes_dict, caan_edges = _build_macro(
                    spark, nodes_w_comm, comms_df, raw_edges_df, p_alg, major_comms, node_to_comm_bc, major_comms_bc,
                    kwargs.get('tiny_comm_handling', 'misc'))
            else:
                super_nodes_dict, minor_nodes_dict, caan_edges = {}, {}, []

            # Broadcast caan components - Driver-side pre-stacking for optimization
            minor_ids = list(minor_nodes_dict.keys())
            minor_node_to_idx = {int(nid): idx for idx, nid in enumerate(minor_ids)}
            
            feat_dim = cfg['in_feats']
            if len(minor_ids) > 0:
                # one float32 array: each unit's np.array() of it is a copy, not a parse of nested lists
                minor_feats_list = np.asarray([minor_nodes_dict[nid]['features'] for nid in minor_ids], dtype=np.float32)
                minor_labels_list = [int(minor_nodes_dict[nid]['label']) for nid in minor_ids]
                minor_splits_list = [str(minor_nodes_dict[nid]['split']) for nid in minor_ids]
                minor_ids_list = [int(nid) for nid in minor_ids]
            else:
                minor_feats_list = []
                minor_labels_list = []
                minor_splits_list = []
                minor_ids_list = []
                
            from collections import defaultdict
            caan_adj = defaultdict(list)
            for u, v in ([] if lean else caan_edges):
                caan_adj[int(u)].append(int(v))
                
            super_nodes_dict_bc = sc.broadcast(super_nodes_dict)
            minor_node_to_idx_bc = sc.broadcast(minor_node_to_idx)
            minor_feats_arr_bc = sc.broadcast(minor_feats_list)
            minor_labels_arr_bc = sc.broadcast(minor_labels_list)
            minor_splits_arr_bc = sc.broadcast(minor_splits_list)
            minor_ids_arr_bc = sc.broadcast(minor_ids_list)
            caan_adj_bc = sc.broadcast(dict(caan_adj))
            
            if context == "macro":
                timing[('caan_macro_load' if macro_stored else 'caan_macro', dataset, alg)] = time.time() - t_macro
                print(f"    - CaaN macro-graph {'read from Phase 2' if macro_stored else 'built'} in "
                      f"{time.time() - t_macro:.1f}s "
                      f"({len(super_nodes_dict):,} super-nodes, {len(minor_ids):,} minor nodes, {len(caan_edges):,} edges)")
            caan_components = {
                'super_nodes_dict': super_nodes_dict,
                'minor_nodes_dict': minor_nodes_dict,
                'caan_edges': caan_edges
            }
            
            for model_type in gnn_models:
                key = (dataset, alg, model_type)
                
                # Checkpoint Path on S3 or local depending on local_data_dir
                s3_bucket = kwargs.get('s3_bucket', 'us-east-1-s3-gnn')
                experiment_name = kwargs.get('experiment_name', 'run-all')
                local_data_dir = kwargs.get('local_data_dir', None)
                
                if local_data_dir:
                    ckpt_dir = os.path.join(local_data_dir, "gnn-bench-checkpoint", "phase3b", experiment_name)
                    os.makedirs(ckpt_dir, exist_ok=True)
                    ckpt_path = os.path.join(ckpt_dir, f"{dataset}_{alg}_{model_type}_{context}.parquet")
                else:
                    ckpt_path = f"s3://{s3_bucket}/gnn-bench-checkpoint/phase3b/{experiment_name}/{dataset}_{alg}_{model_type}_{context}.parquet"

                # Checkpoint loading
                force_rerun = kwargs.get('force_rerun', False)
                loaded_from_ckpt = False
                
                if not force_rerun:
                    try:
                        if local_data_dir:
                            if os.path.exists(ckpt_path):
                                comm_pd = pd.read_parquet(ckpt_path)
                                loaded_from_ckpt = True
                        else:
                            # S3 check and download using boto3
                            import boto3
                            from botocore.exceptions import ClientError
                            import tempfile
                            s3_client = boto3.client('s3')
                            tmp_file = tempfile.mktemp(suffix=".parquet")
                            s3_key = f"gnn-bench-checkpoint/phase3b/{experiment_name}/{dataset}_{alg}_{model_type}_{context}.parquet"
                            try:
                                s3_client.download_file(s3_bucket, s3_key, tmp_file)
                                comm_pd = pd.read_parquet(tmp_file)
                                if os.path.exists(tmp_file):
                                    os.remove(tmp_file)
                                loaded_from_ckpt = True
                            except ClientError as e:
                                if e.response['Error']['Code'] == "404":
                                    pass
                                else:
                                    raise e
                    except Exception as ex:
                        print(f"    - Failed to load checkpoint: {ex}")
                
                if loaded_from_ckpt:
                    print(f"\n{'='*60}")
                    print(f"  PHASE 3b — GNN Training (CaaN): {dataset} / {alg} / {model_type} (Loaded from Checkpoint)")
                    print(f"{'='*60}")
                    total_test_nodes = comm_pd['n_test'].sum()
                    weighted_comm_acc = (comm_pd['comm_test_acc'] * comm_pd['n_test']).sum() / total_test_nodes if total_test_nodes > 0 else 0.0
                    total_edges = comm_pd['n_edges'].sum()
                    weighted_comm_link_auc = (comm_pd['comm_link_auc'] * comm_pd['n_edges']).sum() / total_edges if total_edges > 0 else 0.5
                    
                    # Store with attrs attached
                    results[key] = comm_pd.copy()
                    results[key].attrs['weighted_comm_acc']  = weighted_comm_acc
                    results[key].attrs['weighted_comm_link_auc'] = weighted_comm_link_auc
                    results[key].attrs['wall_time_s'] = 0.0
                    # Blocking makes Phase 3b emit one row per (community, block),
                    # so len(df) is a unit count now, not a community count.
                    # Reporting reads attrs first; without this Reddit would be
                    # reported as 151 communities instead of 22.
                    results[key].attrs['n_communities'] = int(comm_pd['community_id'].nunique())
                    results[key].attrs['dataset']     = dataset
                    results[key].attrs['alg']         = alg
                    results[key].attrs['model_type']  = model_type
                    
                    timing[('phase3b', dataset, alg, model_type)] = 0.0
                    print(f"  ✓ Loaded model accuracy: {weighted_comm_acc:.4f}, skipping training.")
                    continue

                t0 = time.time()
                print(f"\n{'='*60}")
                print(f"  PHASE 3b — GNN Training (CaaN): {dataset} / {alg} / {model_type}")
                print(f"  tag={p_alg['tag']}")
                print(f"{'='*60}")
                
                # 1. Driver-side warmup training (GraphSAGE base weights and embeddings)
                base_weights_bc = None
                base_embeddings_bc = None
                base_node_map_bc = None
                
                try:
                    # Off by default: it needs DGL, so it ran on EMR and not locally, and it is not part
                    # of the method we describe.
                    if not kwargs.get('warm_start', False):
                        raise RuntimeError("warm start disabled")
                    import torch
                    import torch.nn as nn
                    import dgl

                    print("  [Driver Warmstart] Extracting representative community for driver-side pre-training...")
                    comms_node_counts_df = p2_table.select('community_id').groupBy('community_id').count().toPandas()
                    comms_sorted = comms_node_counts_df.sort_values(by='count', ascending=False)
                    
                    valid_comms = comms_sorted[comms_sorted['count'] <= 100_000]
                    if len(valid_comms) == 0:
                        target_comm_row = comms_sorted.iloc[-1]
                    else:
                        target_comm_row = valid_comms.iloc[0]
                        
                    largest_comm_id = int(target_comm_row['community_id'])
                    comm_count = int(target_comm_row['count'])
                    
                    if comm_count > 100_000:
                        print(f"  [Driver Warmstart] Community size ({comm_count:,} nodes) exceeds driver RAM safety limit — sub-sampling 50,000 nodes...")
                        large_comm_pdf = nodes_w_comm.filter(F.col('community_id') == largest_comm_id).limit(50000).toPandas()
                    else:
                        large_comm_pdf = nodes_w_comm.filter(F.col('community_id') == largest_comm_id).toPandas()
                    
                    in_feats = len(large_comm_pdf['features'].iloc[0]) if len(large_comm_pdf) > 0 else int(cfg.get('in_feats', 128))
                    num_classes = int(cfg.get('num_classes', 10))
                    hidden_dim = int(gcn_cfg['hidden_dim'])
                    
                    # Map nodes
                    all_nodes = large_comm_pdf['id'].values
                    n_nodes = len(all_nodes)
                    node_map = {int(n): i for i, n in enumerate(all_nodes)}
                    
                    large_edges_pdf = spark.read.format('delta').load(p_alg['p2_edges']).filter(F.col('community_id') == largest_comm_id).toPandas()
                    if len(large_edges_pdf) > 0:
                        src_arr = large_edges_pdf['src'].values.astype(np.int64)
                        dst_arr = large_edges_pdf['dst'].values.astype(np.int64)
                        valid = np.isin(src_arr, all_nodes) & np.isin(dst_arr, all_nodes)
                        src_l = np.array([node_map[s] for s in src_arr[valid]], dtype=np.int64)
                        dst_l = np.array([node_map[d] for d in dst_arr[valid]], dtype=np.int64)
                    else:
                        src_l = np.array([], dtype=np.int64)
                        dst_l = np.array([], dtype=np.int64)
                        
                    g_large = dgl.graph((src_l, dst_l), num_nodes=n_nodes)
                    g_large = dgl.add_self_loop(g_large)
                    
                    feat_arr = np.stack(large_comm_pdf['features'].values).astype(np.float32)
                    feat_norms = np.linalg.norm(feat_arr, axis=1, keepdims=True)
                    feat_arr = feat_arr / np.where(feat_norms > 0, feat_norms, 1.0)
                    feat_t = torch.tensor(feat_arr, dtype=torch.float32)
                    
                    lbl_arr = np.array([int(v) if not pd.isna(v) else -1 for v in large_comm_pdf['label'].values], dtype=np.int64)
                    lbl_t = torch.tensor(lbl_arr, dtype=torch.long)
                    has_lbl = torch.tensor(lbl_arr >= 0, dtype=torch.bool)
                    
                    splits = list(large_comm_pdf['split'].values)
                    train_m = torch.tensor([s == 'train' for s in splits], dtype=torch.bool) & has_lbl
                    
                    class DriverGraphSAGE(nn.Module):
                        def __init__(self, in_f, h, nc):
                            super().__init__()
                            import dgl.nn as dglnn
                            self.c1 = dglnn.SAGEConv(in_f, h, 'mean')
                            self.c2 = dglnn.SAGEConv(h,    h, 'mean')
                            self.fc = nn.Linear(h, nc)
                            self.dr = nn.Dropout(float(gcn_cfg['dropout']))
                        def forward(self, g, x):
                            x = torch.relu(self.c1(g, x)); x = self.dr(x)
                            x = self.c2(g, x)
                            return self.fc(x)
                        def encode(self, g, x):
                            x = torch.relu(self.c1(g, x)); x = self.dr(x)
                            return self.c2(g, x)
                            
                    base_model = DriverGraphSAGE(in_feats, hidden_dim, num_classes)
                    opt = torch.optim.Adam(base_model.parameters(), lr=float(gcn_cfg['lr']))
                    crit = nn.CrossEntropyLoss()
                    
                    base_model.train()
                    for _ in range(5):
                        opt.zero_grad()
                        logits = base_model(g_large, feat_t)
                        if train_m.sum() > 0:
                            loss = crit(logits[train_m], lbl_t[train_m])
                            loss.backward()
                            opt.step()
                            
                    base_model.eval()
                    with torch.no_grad():
                        global_embeddings = base_model.encode(g_large, feat_t).numpy()
                        
                    # Broadcast state dict and embeddings safely
                    base_weights_bc = sc.broadcast(base_model.state_dict())
                    if len(node_map) <= 5_000_000:
                        base_embeddings_bc = sc.broadcast(global_embeddings.tolist() if isinstance(global_embeddings, np.ndarray) else global_embeddings)
                        base_node_map_bc = sc.broadcast(node_map)
                    else:
                        base_embeddings_bc = None
                        base_node_map_bc = None
                    print(f"  ✓ Driver-side base model trained successfully on Comm {largest_comm_id} ({n_nodes:,} nodes).")
                except Exception as base_err:
                    print(f"  Warning: Skipped warm-start driver pre-training: {base_err}")

                minor_df = _train_minor_global_caan(
                    dataset=dataset,
                    gcn_cfg=gcn_cfg,
                    dataset_cfg=dataset_cfg,
                    caan_components=caan_components,
                    model_type=model_type,
                    task_type=task_type,
                    macro_cap=macro_cap,
                    device=kwargs.get('device', 'cpu')
                )
                
                # 2. Driver-side Community Binning
                comms_node_counts_df = (_macro.load_plan(spark, p_alg) if macro_stored else
                                        p2_table.select('community_id').groupBy('community_id').count().toPandas())
                # ties in community order: the stored plan and the groupBy come in different row orders
                comms_node_counts_df = comms_node_counts_df.sort_values(
                    ['count', 'community_id'], ascending=[False, True], kind='mergesort').reset_index(drop=True)

                import numpy as _np
                _n_comms_raw = len(comms_node_counts_df)
                if block_oversized and max_nodes_per_community > 0:
                    from pipeline.utils.common import unit_blocks
                    comms_node_counts_df['_n_blocks'] = comms_node_counts_df['count'].map(
                        lambda c: unit_blocks(c, max_nodes_per_community))
                    # A block without training labels trains nothing and scores its test nodes 0. Halve such a
                    # community's block count until every block has one: blocks are id & (n - 1), so halving
                    # merges sibling pairs (and the _blk layout reads coarser blocks as a contiguous range).
                    _split = comms_node_counts_df['_n_blocks'] > 1
                    if _split.any() and {'split', 'is_member'} <= set(nodes_w_comm.columns):
                        _tr = (nodes_w_comm.filter(F.col('is_member') & (F.col('split') == 'train'))
                               .filter(F.col('community_id').isin(
                                   [int(c) for c in comms_node_counts_df.loc[_split, 'community_id']]))
                               .select('community_id', 'id').toPandas())
                        _tr_ids = {c: g.to_numpy(np.int64) for c, g in _tr.groupby('community_id')['id']}

                        def _labelled_blocks(c, n):
                            ids = _tr_ids.get(c)
                            while ids is not None and n > 1 and len(np.unique(ids & (n - 1))) < n:
                                n //= 2
                            return n
                        _before = comms_node_counts_df['_n_blocks'].copy()
                        comms_node_counts_df['_n_blocks'] = [
                            _labelled_blocks(int(c), int(n)) for c, n in
                            zip(comms_node_counts_df['community_id'], comms_node_counts_df['_n_blocks'])]
                        _merged = int((comms_node_counts_df['_n_blocks'] < _before).sum())
                        if _merged:
                            print(f"    - Blocks without training labels: {_merged} communities coarsened "
                                  f"({int(_before.sum() - comms_node_counts_df['_n_blocks'].sum())} fewer units)")
                else:
                    comms_node_counts_df['_n_blocks'] = 1

                work = comms_node_counts_df.loc[
                    comms_node_counts_df.index.repeat(comms_node_counts_df['_n_blocks'])].copy()
                work['_block'] = work.groupby('community_id').cumcount()
                work = work.reset_index(drop=True)

                _n_split = int((comms_node_counts_df['_n_blocks'] > 1).sum())
                if _n_split:
                    _big = int(comms_node_counts_df['count'].max())
                    print(f"    - Bounded blocks: {_n_comms_raw} communities -> {len(work)} training units "
                          f"(cap {max_nodes_per_community:,} rows/unit); {_n_split} oversized split "
                          f"(largest community {_big:,} rows incl. halo).")

                # snapshot file lists + partitioning of the Phase 2 tables, so the workers read the current snapshot
                # only, in any p2_layout; on hive_merged the bins read each shared directory's minor units in packs
                # of up to the cap's rows (stage3b_bins) instead of every bin re-reading the shared file
                p2_layout = _p2_table_layout(spark, p_alg, emu=s3_emu)
                from pipeline.utils.partition_layout import stage3b_bins
                _bins = stage3b_bins(
                    [(int(c), int(n), 0) for c, n in zip(comms_node_counts_df['community_id'],
                                                          comms_node_counts_df['_n_blocks'])],
                    p2_layout['comm_to_part'],
                    {int(c): int(n) for c, n in zip(comms_node_counts_df['community_id'], comms_node_counts_df['count'])},
                    cap=max_nodes_per_community, slots=sc.defaultParallelism)
                num_bins = len(_bins)
                _bin_of = {(c, b): i for i, rows in enumerate(_bins) for c, b, _, _ in rows}
                work['bin_id'] = [_bin_of[(int(c), int(b))] for c, b in zip(work['community_id'], work['_block'])]
                # pack_train (Table B row 3): one model per coalesced work item; rows 4-5 score minor units with
                # CaaN's global model instead (tiny 'drop')
                _c2p = p2_layout['comm_to_part'] or {}
                work['_pack'] = [bool(kwargs.get('pack_train')) and str(_c2p.get(int(c), '')).startswith('m')
                                 for c in work['community_id']]
                if work['_pack'].any():
                    if context != 'none' or (work['_n_blocks'] > 1).any():
                        raise ValueError("pack_train is for Stage 3a (context none) on unsplit units")
                    _rows = dict(zip(work['community_id'].astype(int), work['count'].astype(int)))
                    _packed = set(work.loc[work['_pack'], 'community_id'].astype(int))
                    _over = max(sum(_rows[c] for c, _, _, _ in rows if c in _packed) for rows in _bins)
                    # stage3b_bins deals > 2,000 groups several to a bin; then one bin would hold more than one pack
                    if _over > max(max_nodes_per_community, max(_rows[c] for c in _packed)):
                        raise ValueError(f"pack_train: a bin holds {_over:,} packed rows, above the cap: several packs")

                # blocks each community's _blk was written with (Phase 2 block_cap), for the loaders' range
                from pipeline.utils.partition_layout import block_cap as _p2_block_cap
                from pipeline.utils.common import unit_blocks as _unit_blocks
                _wcap = _p2_block_cap(spark, p_alg['p2_nodes'])
                work['_n_wblocks'] = work['count'].map(lambda c: _unit_blocks(c, _wcap)) if _wcap else 0
                if kwargs.get('work_out'):   # Table B: these bins, read cold later by experiments/tableB/read_units.py
                    import json as _json
                    with open(kwargs['work_out'], 'w') as _fh:
                        _json.dump({'p2_nodes': p_alg['p2_nodes'], 'p2_edges': p_alg['p2_edges'], 'context': context,
                                   'comm_to_part': {str(k): v for k, v in (p2_layout['comm_to_part'] or {}).items()},
                                   'bins': [g[['community_id', '_block', '_n_blocks', '_n_wblocks']].astype(int)
                                            .values.tolist() for _, g in work.groupby('bin_id')]}, _fh)
                bin_mapping_df = spark.createDataFrame(
                    work[['community_id', 'bin_id', '_block', '_n_blocks', '_n_wblocks', '_pack']])
                
                manifest_df = (bin_mapping_df
                    .withColumn('_num_classes', F.lit(int(cfg['num_classes'])))
                    .withColumn('_hidden',      F.lit(int(gcn_cfg['hidden_dim'])))
                    .withColumn('_epochs',      F.lit(int(gcn_cfg['num_epochs'])))
                    .withColumn('_lr',          F.lit(float(gcn_cfg['lr'])))
                    .withColumn('_dropout',     F.lit(float(gcn_cfg['dropout'])))
                    .withColumn('_task_type',   F.lit(str(task_type)))
                    .withColumn('_model_type',  F.lit(str(model_type)))
                    .withColumn('_seed',        F.lit(int(gcn_cfg.get('seed', 42))))
                    .withColumn('_context',     F.lit(str(context)))
                    .withColumn('_node_patience', F.lit(int(kwargs.get('node_patience') or gcn_cfg['num_epochs'])))
                    .withColumn('_wd',          F.lit(float(gcn_cfg.get('weight_decay', 5e-4))))
                    .withColumn('_probe',       F.lit(bool(gcn_cfg.get('probe_head', True)))))

                caan_udf = make_caan_udf(
                    super_nodes_dict_bc=super_nodes_dict_bc,
                    minor_node_to_idx_bc=minor_node_to_idx_bc,
                    minor_feats_arr_bc=minor_feats_arr_bc,
                    minor_labels_arr_bc=minor_labels_arr_bc,
                    minor_splits_arr_bc=minor_splits_arr_bc,
                    minor_ids_arr_bc=minor_ids_arr_bc,
                    caan_adj_bc=caan_adj_bc,
                    node_to_comm_bc=node_to_comm_bc,
                    major_comms_bc=major_comms_bc,
                    base_weights_bc=base_weights_bc,
                    base_embeddings_bc=base_embeddings_bc,
                    base_node_map_bc=base_node_map_bc,
                    p2_nodes_url=p_alg['p2_nodes'],
                    p2_edges_url=p_alg['p2_edges'],
                    p2_layout=p2_layout,
                    device=kwargs.get('device', 'cpu'),
                    macro_edges_url=p_alg['p2_macro_edges'] if lean else None,
                    macro_cap=macro_cap
                )

                sc.setJobDescription(f'phase3b_{dataset}_{alg}_{model_type}')
                if loading == 'global_join':
                    # Global join, then shuffle each joined row to its bin. Unlike
                    # the direct path, this moves every unit row (features
                    # included) between executors.
                    unit_rows = attach_units(spark, nodes_w_comm, work)
                    major_results = (unit_rows
                                     .repartition(num_bins, 'bin_id')
                                     .groupBy('bin_id')
                                     .cogroup(manifest_df.repartition(num_bins, 'bin_id')
                                                         .groupBy('bin_id'))
                                     .applyInPandas(caan_udf.joined_fn, schema=result_schema))
                elif lean:
                    # each unit's halo rows with their home community (the far ends of its cut edges), to its bin
                    _bin_of_comm = F.broadcast(spark.createDataFrame(   # one row per community
                        work[['community_id', 'bin_id']].drop_duplicates().astype('int64')))
                    ctx_df = (p2_table.filter(~F.col('is_member')).select('community_id', 'id')
                              .join(comms_df.select('id', F.col('community_id').alias('home')), 'id')
                              .join(_bin_of_comm, 'community_id'))
                    major_results = (ctx_df.repartition(num_bins, 'bin_id').groupBy('bin_id')
                                     .cogroup(manifest_df.repartition(num_bins, 'bin_id').groupBy('bin_id'))
                                     .applyInPandas(caan_udf.ctx_fn, schema=result_schema))
                else:
                    major_results = (manifest_df
                                     .repartition(num_bins, 'bin_id')
                                     .groupBy('bin_id')
                                     .applyInPandas(caan_udf, schema=result_schema))
                major_pd = major_results.toPandas()
                sc.setJobDescription('')
                
                if minor_df is not None:
                    comm_pd = pd.concat([minor_df, major_pd], ignore_index=True)
                else:
                    comm_pd = major_pd
                    
                total_test_nodes = comm_pd['n_test'].sum()
                weighted_comm_acc = (comm_pd['comm_test_acc'] * comm_pd['n_test']).sum() / total_test_nodes if total_test_nodes > 0 else 0.0
                total_edges = comm_pd['n_edges'].sum()
                weighted_comm_link_auc = (comm_pd['comm_link_auc'] * comm_pd['n_edges']).sum() / total_edges if total_edges > 0 else 0.5
                minor_acc = _score_minor(comm_pd)
                assert abs(minor_acc['acc_minor_global'] - weighted_comm_acc) < 1e-6, (minor_acc, weighted_comm_acc)
                weighted_comm_acc = minor_acc[f'acc_minor_{minor_score}']
                print(f"  ✓ Minor-community nodes scored by the global model / by units: test "
                      f"{minor_acc['acc_minor_global']:.4f} / {minor_acc['acc_minor_unit']:.4f}, val "
                      f"{minor_acc['val_acc_minor_global']:.4f} / {minor_acc['val_acc_minor_unit']:.4f} "
                      f"({minor_acc['minor_test_reached']:.1%} of minor test nodes held by a trained unit; "
                      f"reported: {minor_score})")

                elapsed = time.time() - t0
                timing[('phase3b', dataset, alg, model_type)] = elapsed
                
                results[key] = comm_pd.copy()
                results[key].attrs['weighted_comm_acc']  = weighted_comm_acc
                results[key].attrs['weighted_comm_link_auc'] = weighted_comm_link_auc
                results[key].attrs['wall_time_s'] = elapsed
                results[key].attrs['s3_emu'] = s3_emu
                results[key].attrs['n_bins'] = num_bins
                results[key].attrs.update(macro_cap=macro_cap, macro_lean=lean)
                results[key].attrs.update(minor_acc, minor_score=minor_score,
                                          weighted_comm_val_acc=minor_acc[f'val_acc_minor_{minor_score}'])
                for _c in READ_COLS:
                    results[key].attrs[_c] = float(comm_pd[_c].sum())
                print(f"  ✓ Unit reads: {comm_pd['read_s'].sum():.1f} s over all tasks"
                      + (f", {comm_pd['read_gets'].sum():,.0f} GETs, {comm_pd['read_bytes'].sum() / 2**30:.2f} GiB"
                         f" (s3_emu={s3_emu})" if s3_emu else ""))
                # Blocking makes Phase 3b emit one row per (community, block),
                # so len(df) is a unit count now, not a community count.
                # Reporting reads attrs first; without this Reddit would be
                # reported as 151 communities instead of 22.
                results[key].attrs['n_communities'] = int(comm_pd['community_id'].nunique())
                results[key].attrs['dataset']     = dataset
                results[key].attrs['alg']         = alg
                results[key].attrs['model_type']  = model_type
                
                print(f"  ✓ Mean CaaN comm acc = {comm_pd['comm_test_acc'].mean():.4f}")
                print(f"  ✓ Weighted CaaN comm acc = {weighted_comm_acc:.4f}")
                if task_type in ('link_prediction', 'both'):
                    print(f"  ✓ Mean CaaN comm link AUC = {comm_pd['comm_link_auc'].mean():.4f}")
                    print(f"  ✓ Weighted CaaN comm link AUC = {weighted_comm_link_auc:.4f}")
                print(f"  ✓ Wall time: {elapsed:.1f}s")

                # Save checkpoint
                try:
                    if local_data_dir:
                        comm_pd.to_parquet(ckpt_path, index=False)
                        print(f"    ✓ Saved checkpoint locally: {ckpt_path}")
                    else:
                        import tempfile
                        import boto3
                        tmp_file = tempfile.mktemp(suffix=".parquet")
                        comm_pd.to_parquet(tmp_file, index=False)
                        s3_client = boto3.client('s3')
                        s3_key = f"gnn-bench-checkpoint/phase3b/{experiment_name}/{dataset}_{alg}_{model_type}_{context}.parquet"
                        s3_client.upload_file(tmp_file, s3_bucket, s3_key)
                        if os.path.exists(tmp_file):
                            os.remove(tmp_file)
                        print(f"    ✓ Saved S3 checkpoint: s3://{s3_bucket}/{s3_key}")
                except Exception as ex:
                    print(f"    ⚠️ Failed to save checkpoint: {ex}")
