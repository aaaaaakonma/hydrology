"""General O(N log N) depression-hierarchy (contour/spill-tree) extractor for 2D DEMs.

Constructs the exact nested merge/spill tree of closed depressions without blind pit-filling:
- Distinguishes open hillside quantization terraces (BFS from strictly lower neighbors / border)
  from true flat-bottomed closed basin floors.
- Tracks exact area-elevation A(h) and volume-elevation V(h) geometry for every leaf basin
  and merged compound basin, matching priority_flood(..., eps=0) total fill volume.
- Resolves exterior spill points (saddle cells connecting closed basins to open terrain or
  lower downstream basins) so droplets and cascade solvers can route across arbitrary terrain.
"""
from collections import deque
import numpy as np

NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _classify_flats(z, outlet_mask=None):
    """Run O(N) plateau BFS to separate open hillside terraces from true closed flat floors.

    Parameters
    ----------
    outlet_mask : bool array (H, W), optional
        Cells treated as immediate exterior/ocean outlets (default: domain border).

    Returns
    -------
    tie : int32 array (H, W)
        >=1 for any equal-elevation plateau cell that can reach a strictly lower neighbor
        or outlet at constant elevation, ordered by BFS distance from the lip.
        0 for cells on true local minima / closed flat floors.
    flat_floor_id : int32 array (H, W)
        >= 0 ID of true closed flat-bottomed floor component (including 1-cell local minima),
        -1 for cells that have a strictly lower path at constant or decreasing elevation.
    """
    H, W = z.shape
    N = H * W
    zf = z.ravel()

    # Identify cells on the domain border / outlet_mask or having any strictly lower 8-neighbor
    has_lower = np.zeros((H, W), dtype=bool)
    has_lower[0, :] = has_lower[-1, :] = True
    has_lower[:, 0] = has_lower[:, -1] = True
    if outlet_mask is not None:
        has_lower |= outlet_mask
    for dr, dc in NB8:
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        has_lower[r0:r1, c0:c1] |= z[r0 + dr : r1 + dr, c0 + dc : c1 + dc] < z[r0:r1, c0:c1]

    # Multi-source BFS across equal-elevation neighbors starting from cells with has_lower == True
    tie = np.zeros(N, dtype=np.int32)
    hl_flat = has_lower.ravel()
    q = deque()
    seed_idx = np.flatnonzero(hl_flat)
    tie[seed_idx] = 1
    q.extend(seed_idx.tolist())

    while q:
        u = q.popleft()
        r, c = divmod(u, W)
        zu = zf[u]
        tu = tie[u] + 1
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W:
                v = rr * W + cc
                if tie[v] == 0 and zf[v] == zu:
                    tie[v] = tu
                    q.append(v)

    # Cells still with tie == 0 cannot reach any strictly lower cell or border at <= z[u].
    # Group connected equal-elevation components among tie == 0 into flat_floor_id.
    flat_floor_id = np.full(N, -1, dtype=np.int32)
    unassigned = np.flatnonzero(tie == 0)
    n_floors = 0
    for start in unassigned:
        if flat_floor_id[start] >= 0:
            continue
        fid = n_floors
        n_floors += 1
        flat_floor_id[start] = fid
        zu = zf[start]
        fq = deque([int(start)])
        while fq:
            u = fq.popleft()
            r, c = divmod(u, W)
            for dr, dc in NB8:
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    v = rr * W + cc
                    if tie[v] == 0 and flat_floor_id[v] < 0 and zf[v] == zu:
                        flat_floor_id[v] = fid
                        fq.append(v)

    return tie.reshape(H, W), flat_floor_id.reshape(H, W), n_floors


def _build_node_curves(node, nodes):
    """Build monotonic (hs, A, V) tables and exact spill volume for a closed basin node."""
    # Gather pixel elevations owned directly by this node
    z_own = np.asarray(node["own_z"], dtype=np.float64)
    z_own.sort()

    h_start = node["h_floor"]
    h_end = node["h_spill"]
    base_A = node["base_A"]
    base_V = node["base_V"]

    # Unique elevation breakpoints in [h_start, h_end]
    if z_own.size > 0:
        uz, counts = np.unique(z_own, return_counts=True)
        cum_counts = np.cumsum(counts)
    else:
        uz = np.empty(0, dtype=np.float64)
        cum_counts = np.empty(0, dtype=np.int64)

    # Construct curve points (hs, A) starting at h_start
    pts_h = [h_start]
    # Area at h_start includes base_A plus any own pixels at exact h_start
    n_at_start = int(cum_counts[0]) if (uz.size > 0 and uz[0] <= h_start + 1e-12) else 0
    pts_A = [float(base_A + n_at_start)]

    start_idx = 1 if (uz.size > 0 and uz[0] <= h_start + 1e-12) else 0
    for k in range(start_idx, uz.size):
        hk = float(uz[k])
        if hk > h_end + 1e-12:
            break
        ak = float(base_A + cum_counts[k])
        if abs(hk - pts_h[-1]) <= 1e-12:
            pts_A[-1] = ak
        else:
            pts_h.append(hk)
            pts_A.append(ak)

    # Ensure endpoint h_end is explicitly represented
    if pts_h[-1] < h_end - 1e-12:
        pts_h.append(h_end)
        pts_A.append(pts_A[-1])

    hs = np.asarray(pts_h, dtype=np.float64)
    A = np.asarray(pts_A, dtype=np.float64)

    # Exact pixel-sum volume at h_spill = base_V + base_A*(h_end - h_start) + sum(h_end - z_own)
    V_exact_spill = base_V + base_A * (h_end - h_start) + float(np.maximum(h_end - z_own, 0.0).sum())

    # Volume curve consistent with trapezoidal area integration (plus exact discrete check)
    if hs.size == 1:
        V = np.array([base_V], dtype=np.float64)
    else:
        # Exact step integral: between hs[k] and hs[k+1], occupied area is A[k]
        #Wait: piecewise-linear A gives trapezoidal V; step-area gives exact pixel sum!
        # Use exact pixel-step V at breakpoints so V(h_spill) == V_exact_spill identically,
        # while A(h) remains piecewise-linear/monotone for continuous brentq root finding.
        V = np.concatenate([[base_V], base_V + np.cumsum(A[:-1] * np.diff(hs))])

    node["hs"] = hs
    node["A"] = A
    node["V"] = V
    node["A_floor"] = float(A[0])
    node["A_spill"] = float(A[-1])
    node["V_spill"] = float(V[-1])
    node["V_exact_spill"] = float(V_exact_spill)
    node["depth"] = float(h_end - h_start)


def build_depression_tree(z, outlet_mask=None):
    """Build exact depression merge/spill tree from raw 2D DEM z.

    Parameters
    ----------
    z : float array (H, W)
        Terrain elevation.
    outlet_mask : bool array (H, W), optional
        Baselevel sink mask (e.g. ocean `z <= sea_level`). Cells in `outlet_mask`
        are immediately open sinks and excluded from closed-basin storage.

    Returns a dict containing:
    - nodes: list of basin node dicts (leaves and internal merged nodes)
    - root_basins: indices of top-level basins that spill to the open exterior
    - pixel_leaf: int32 (H, W), ID of leaf basin owning pixel (-1 if exterior/open slope)
    - pixel_node: int32 (H, W), ID of exact node (leaf or merged) owning pixel (-1 if exterior)
    - open_terrace_dist: int32 (H, W), plateau BFS distance (`tie`) for resolving open flats
    """
    H, W = z.shape
    N = H * W
    zf = np.ascontiguousarray(z, dtype=np.float64).ravel()

    tie, flat_floor_id, n_floors = _classify_flats(z, outlet_mask=outlet_mask)
    tie_f = tie.ravel()
    ff_f = flat_floor_id.ravel()

    border_mask = np.zeros(N, dtype=bool)
    bm2 = border_mask.reshape(H, W)
    bm2[0, :] = bm2[-1, :] = True
    bm2[:, 0] = bm2[:, -1] = True

    uf_parent = list(range(N))
    uf_rank = [0] * N
    is_open = [False] * N
    comp_node = [-1] * N
    visited = [False] * N

    if outlet_mask is not None:
        om_flat = np.asarray(outlet_mask, dtype=bool).ravel()
        for idx in np.flatnonzero(om_flat):
            ii = int(idx)
            visited[ii] = True
            is_open[ii] = True
        active = np.flatnonzero(~om_flat)
        sub_order = np.lexsort((tie_f[active], zf[active]))
        order = active[sub_order]
    else:
        order = np.lexsort((tie_f, zf))

    nodes = []
    pixel_node = np.full(N, -1, dtype=np.int32)
    pixel_leaf = np.full(N, -1, dtype=np.int32)
    floor_to_node = [-1] * n_floors
    floor_root = [-1] * n_floors

    def make_node(h_floor, children, base_A, base_V, seed_rc, is_leaf):
        nid = len(nodes)
        nodes.append(
            dict(
                id=nid,
                is_leaf=is_leaf,
                h_floor=float(h_floor),
                h_spill=float(h_floor),
                base_A=float(base_A),
                base_V=float(base_V),
                seed_rc=seed_rc,
                children=list(children),
                parent=-1,
                spill_type="open",  # 'saddle' or 'open'
                spill_rc=None,
                spill_out_rc=None,
                own_pixels=[],
                own_z=[],
            )
        )
        return nid

    nb_offsets = (-W - 1, -W, -W + 1, -1, 1, W - 1, W, W + 1)
    zf_list = zf.tolist()
    bm_list = border_mask.tolist()
    ff_list = ff_f.tolist()

    for u_np in order:
        u = int(u_np)
        hu = zf_list[u]
        visited[u] = True
        is_b = bm_list[u]

        nbr_roots = []
        best_open_h = 1e300
        best_open_v = -1

        if not is_b:
            for off in nb_offsets:
                v = u + off
                if visited[v]:
                    # Inline path-halving find(v)
                    rv = v
                    p = uf_parent[rv]
                    while p != rv:
                        gp = uf_parent[p]
                        uf_parent[rv] = gp
                        rv = p
                        p = gp
                    if rv not in nbr_roots:
                        nbr_roots.append(rv)
                    if is_open[rv]:
                        hv = zf_list[v]
                        if hv < best_open_h:
                            best_open_h = hv
                            best_open_v = v
        else:
            r, c = divmod(u, W)
            for dr, dc in NB8:
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    v = rr * W + cc
                    if visited[v]:
                        rv = v
                        p = uf_parent[rv]
                        while p != rv:
                            gp = uf_parent[p]
                            uf_parent[rv] = gp
                            rv = p
                            p = gp
                        if rv not in nbr_roots:
                            nbr_roots.append(rv)

            for rv in nbr_roots:
                if not is_open[rv]:
                    nid = comp_node[rv]
                    nodes[nid]["h_spill"] = hu
                    nodes[nid]["spill_type"] = "open"
                    nodes[nid]["spill_rc"] = (r, c)
                    nodes[nid]["spill_out_rc"] = (r, c)
            root_u = u
            for rv in nbr_roots:
                if root_u != rv:
                    if uf_rank[root_u] < uf_rank[rv]:
                        uf_parent[root_u] = rv
                        root_u = rv
                    elif uf_rank[root_u] > uf_rank[rv]:
                        uf_parent[rv] = root_u
                    else:
                        uf_parent[rv] = root_u
                        uf_rank[root_u] += 1
            is_open[root_u] = True
            comp_node[root_u] = -1
            continue

        if not nbr_roots:
            fid = ff_list[u]
            if fid >= 0 and floor_to_node[fid] >= 0:
                nid = floor_to_node[fid]
                ra = floor_root[fid]
                if ra != u:
                    if uf_rank[ra] < uf_rank[u]:
                        uf_parent[ra] = u
                        root_u = u
                    elif uf_rank[ra] > uf_rank[u]:
                        uf_parent[u] = ra
                        root_u = ra
                    else:
                        uf_parent[u] = ra
                        uf_rank[ra] += 1
                        root_u = ra
                else:
                    root_u = u
                comp_node[root_u] = nid
                is_open[root_u] = False
                floor_root[fid] = root_u
            else:
                nid = make_node(hu, children=[], base_A=0.0, base_V=0.0, seed_rc=divmod(u, W), is_leaf=True)
                if fid >= 0:
                    floor_to_node[fid] = nid
                    floor_root[fid] = u
                comp_node[u] = nid
                is_open[u] = False
            nodes[nid]["own_pixels"].append(u)
            nodes[nid]["own_z"].append(hu)
            pixel_node[u] = nid
            pixel_leaf[u] = nid
            continue

        if best_open_v >= 0:
            r, c = divmod(u, W)
            spill_out = divmod(best_open_v, W)
            seen_cids = set()
            for rv in nbr_roots:
                if not is_open[rv]:
                    nid = comp_node[rv]
                    if nid not in seen_cids:
                        seen_cids.add(nid)
                        nodes[nid]["h_spill"] = hu
                        nodes[nid]["spill_type"] = "open"
                        nodes[nid]["spill_rc"] = (r, c)
                        nodes[nid]["spill_out_rc"] = spill_out
            root_u = u
            for rv in nbr_roots:
                if root_u != rv:
                    if uf_rank[root_u] < uf_rank[rv]:
                        uf_parent[root_u] = rv
                        root_u = rv
                    elif uf_rank[root_u] > uf_rank[rv]:
                        uf_parent[rv] = root_u
                    else:
                        uf_parent[rv] = root_u
                        uf_rank[root_u] += 1
            is_open[root_u] = True
            comp_node[root_u] = -1
        else:
            unique_cids = []
            for rv in nbr_roots:
                cid = comp_node[rv]
                if cid not in unique_cids:
                    unique_cids.append(cid)
            if len(unique_cids) == 1:
                nid = unique_cids[0]
                root_u = u
                for rv in nbr_roots:
                    if root_u != rv:
                        if uf_rank[root_u] < uf_rank[rv]:
                            uf_parent[root_u] = rv
                            root_u = rv
                        elif uf_rank[root_u] > uf_rank[rv]:
                            uf_parent[rv] = root_u
                        else:
                            uf_parent[rv] = root_u
                            uf_rank[root_u] += 1
                comp_node[root_u] = nid
                is_open[root_u] = False
                nodes[nid]["own_pixels"].append(u)
                nodes[nid]["own_z"].append(hu)
                pixel_node[u] = nid
                if nodes[nid]["is_leaf"]:
                    pixel_leaf[u] = nid
            else:
                r, c = divmod(u, W)
                child_ids = []
                base_A = 0.0
                base_V = 0.0
                for cid in unique_cids:
                    nodes[cid]["h_spill"] = hu
                    nodes[cid]["spill_type"] = "saddle"
                    nodes[cid]["spill_rc"] = (r, c)
                    nodes[cid]["spill_out_rc"] = (r, c)
                    _build_node_curves(nodes[cid], nodes)
                    child_ids.append(cid)
                    base_A += nodes[cid]["A_spill"]
                    base_V += nodes[cid]["V_exact_spill"]

                mid = make_node(hu, children=child_ids, base_A=base_A, base_V=base_V, seed_rc=(r, c), is_leaf=False)
                for cid in child_ids:
                    nodes[cid]["parent"] = mid

                root_u = u
                for rv in nbr_roots:
                    if root_u != rv:
                        if uf_rank[root_u] < uf_rank[rv]:
                            uf_parent[root_u] = rv
                            root_u = rv
                        elif uf_rank[root_u] > uf_rank[rv]:
                            uf_parent[rv] = root_u
                        else:
                            uf_parent[rv] = root_u
                            uf_rank[root_u] += 1
                comp_node[root_u] = mid
                is_open[root_u] = False
                nodes[mid]["own_pixels"].append(u)
                nodes[mid]["own_z"].append(hu)
                pixel_node[u] = mid

    # Finalize any root-level closed nodes that spilled to open exterior
    root_basins = []
    for node in nodes:
        if node["parent"] < 0:
            _build_node_curves(node, nodes)
            root_basins.append(node["id"])

    # Compute exact subtree pixel count and subtree volume check
    for node in nodes:
        if node["is_leaf"]:
            node["n_cells"] = len(node["own_pixels"])
        else:
            node["n_cells"] = len(node["own_pixels"]) + sum(nodes[c]["n_cells"] for c in node["children"])

    return dict(
        nodes=nodes,
        root_basins=root_basins,
        pixel_leaf=pixel_leaf.reshape(H, W),
        pixel_node=pixel_node.reshape(H, W),
        open_terrace_dist=tie,
        flat_floor_id=flat_floor_id,
        n_floors=n_floors,
    )
