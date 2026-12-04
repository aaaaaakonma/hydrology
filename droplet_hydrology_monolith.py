"""Monolithic standalone Droplet Hydrology module (DAG extractor + hybrid eroder).

Self-contained single-file implementation requiring only the Python standard
library, ``numpy``, and ``scipy``. Combines:
1. Core grid helpers (``bilin``, ``priority_flood_eps``).
2. O(N log N) nested depression merge/spill tree, hydro-flattened surface-lake
   detection, and conservative thin-saddle breaching (``build_depression_tree``,
   ``breach_thin_saddles``).
3. Aridity-coupled equilibrium solver (k = E/P), death-informed partial infill,
   and isotropic S=4 vector streamline DAG extraction (``compute_hillslope_and_spill_links``,
   ``solve_aridity_equilibrium``, ``build_death_attenuated_dag``, ``extract_dag``,
   ``build_hydrology_snapshot``).
4. Hybrid McDonald-grafted momentum- & lake-coupled particle eroder
   (``solve_quasi_static_transport``, ``update_hydrodynamics_step``,
   ``run_hybrid_eroder`` / ``run_eroder``).
"""

from collections import deque
import heapq
import time

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import brentq

NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

# Causal death fate codes
FATE_OUTLET = 0
FATE_PLAYA_DRY = 1
FATE_LAKE_EQ = 2
FATE_EVAP_SPILL = 3
FATE_STALL = 4


# ---------------------------------------------------------------------------
# 1. Core Grid Helpers
# ---------------------------------------------------------------------------


def priority_flood_eps(z, eps=1e-3):
    """Fill pits so every cell drains to the border; eps ramp on flats. 8-connected."""
    H, W = z.shape
    out = np.array(z, dtype=np.float64, copy=True)
    closed = np.zeros((H, W), dtype=bool)
    pq = []
    for r in range(H):
        for c in range(W):
            if r in (0, H - 1) or c in (0, W - 1):
                heapq.heappush(pq, (float(out[r, c]), r, c))
                closed[r, c] = True
    while pq:
        h, r, c = heapq.heappop(pq)
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and not closed[rr, cc]:
                closed[rr, cc] = True
                if out[rr, cc] <= h:
                    out[rr, cc] = np.nextafter(h, np.inf) if eps == 0 else h + eps
                heapq.heappush(pq, (float(out[rr, cc]), rr, cc))
    return out


def bilin(F, x, y):
    """Bilinearly interpolate 2D array ``F`` at continuous pixel coordinates ``(x, y)``."""
    H, W = F.shape
    x0 = np.clip(np.floor(x).astype(np.int64), 0, W - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, H - 2)
    fx = np.clip(x - x0, 0.0, 1.0)
    fy = np.clip(y - y0, 0.0, 1.0)
    return (
        F[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + F[y0, x0 + 1] * fx * (1.0 - fy)
        + F[y0 + 1, x0] * (1.0 - fx) * fy
        + F[y0 + 1, x0 + 1] * fx * fy
    )


def _subcell_index(x, y, S, SH, SW):
    """Map continuous coordinates ``(x, y)`` to flattened SxS sub-cell indices."""
    return (
        np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW
        + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)
    )


def _collect_subtree_pixels(nodes, nid):
    """Collect all flattened pixel indices owned by basin ``nid`` and its descendants."""
    pxs = []
    stk = [nid]
    while stk:
        cur = stk.pop()
        pxs.extend(nodes[cur]["own_pixels"])
        stk.extend(nodes[cur]["children"])
    return np.asarray(pxs, dtype=np.int32)


# ---------------------------------------------------------------------------
# 2. Topological Depression Tree & Thin-Saddle Breaching
# ---------------------------------------------------------------------------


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
    n_floors : int
        Number of distinct closed flat-floor components.
    """
    H, W = z.shape
    N = H * W
    zf = z.ravel()

    has_lower = np.zeros((H, W), dtype=bool)
    has_lower[0, :] = has_lower[-1, :] = True
    has_lower[:, 0] = has_lower[:, -1] = True
    if outlet_mask is not None:
        has_lower |= outlet_mask
    for dr, dc in NB8:
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        has_lower[r0:r1, c0:c1] |= z[r0 + dr : r1 + dr, c0 + dc : c1 + dc] < z[r0:r1, c0:c1]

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
    """Build monotonic (hs, A, V) tables and exact spill volume for a closed basin node.

    Both ``A(h)`` and ``V(h)`` follow the exact right-continuous pixel-step column
    geometry: flooded area is constant ``A[k]`` over ``[hs[k], hs[k+1])``, so
    ``V(h) = int_{h_floor}^{h} A_step(u) du`` and ``V(h_spill) == V_exact_spill``
    identically.
    """
    z_own = np.asarray(node["own_z"], dtype=np.float64)
    z_own.sort()

    h_start = node["h_floor"]
    h_end = node["h_spill"]
    base_A = node["base_A"]
    base_V = node["base_V"]

    if z_own.size > 0:
        uz, counts = np.unique(z_own, return_counts=True)
        cum_counts = np.cumsum(counts)
    else:
        uz = np.empty(0, dtype=np.float64)
        cum_counts = np.empty(0, dtype=np.int64)

    pts_h = [h_start]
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

    if pts_h[-1] < h_end - 1e-12:
        pts_h.append(h_end)
        pts_A.append(pts_A[-1])

    hs = np.asarray(pts_h, dtype=np.float64)
    A = np.asarray(pts_A, dtype=np.float64)
    V_exact_spill = base_V + base_A * (h_end - h_start) + float(np.maximum(h_end - z_own, 0.0).sum())

    if hs.size == 1:
        V = np.array([base_V], dtype=np.float64)
    else:
        V = np.concatenate([[base_V], base_V + np.cumsum(A[:-1] * np.diff(hs))])

    node["hs"] = hs
    node["A"] = A
    node["V"] = V
    node["A_floor"] = float(A[0])
    node["A_spill"] = float(A[-1])
    node["V_spill"] = float(V[-1])
    node["V_exact_spill"] = float(V_exact_spill)
    node["depth"] = float(h_end - h_start)


def _detect_surface_lakes(
    z,
    tie,
    pixel_node,
    pixel_leaf,
    nodes,
    root_basins,
    outlet_mask=None,
    min_cells=25,
    min_max_tie=10,
    max_low_high_ratio=0.05,
    max_low_area_ratio=0.10,
):
    """Promote compact constant-elevation tie>0 pools (hydro-flattened lakes) to zero-depth lake roots."""
    H, W = z.shape
    tmask = (tie > 0) & (pixel_node < 0)
    tmask[0, :] = tmask[-1, :] = tmask[:, 0] = tmask[:, -1] = False
    if outlet_mask is not None:
        tmask &= ~outlet_mask

    vis = np.zeros((H, W), dtype=bool)
    rs, cs = np.nonzero(tmask)
    for r0, c0 in zip(rs.tolist(), cs.tolist()):
        if vis[r0, c0]:
            continue
        z0 = float(z[r0, c0])
        q = deque([(r0, c0)])
        vis[r0, c0] = True
        pts = []
        n_low = 0
        n_high = 0
        max_t = 0
        exit_rc = None
        exit_out_rc = None
        best_out_z = 1e300

        while q:
            r, c = q.popleft()
            pts.append((r, c))
            if tie[r, c] > max_t:
                max_t = int(tie[r, c])
            for dr, dc in NB8:
                rr, cc = r + dr, c + dc
                if 0 <= rr < H and 0 <= cc < W:
                    is_b = (
                        rr == 0
                        or rr == H - 1
                        or cc == 0
                        or cc == W - 1
                        or (outlet_mask is not None and bool(outlet_mask[rr, cc]))
                    )
                    if z[rr, cc] == z0 and tmask[rr, cc] and not vis[rr, cc]:
                        vis[rr, cc] = True
                        q.append((rr, cc))
                    elif z[rr, cc] < z0 or (is_b and z[rr, cc] <= z0):
                        n_low += 1
                        if z[rr, cc] < best_out_z:
                            best_out_z = float(z[rr, cc])
                            exit_rc = (r, c)
                            exit_out_rc = (rr, cc)
                    elif z[rr, cc] > z0:
                        n_high += 1

        area = len(pts)
        if (
            area >= min_cells
            and max_t >= min_max_tie
            and exit_rc is not None
            and n_low <= max_low_high_ratio * max(n_high, 1)
            and n_low <= max_low_area_ratio * area
        ):
            nid = len(nodes)
            own_px = [r * W + c for r, c in pts]
            nd = dict(
                id=nid,
                is_leaf=True,
                is_surface_lake=True,
                h_floor=z0,
                h_spill=z0,
                base_A=0.0,
                base_V=0.0,
                seed_rc=pts[0],
                children=[],
                parent=-1,
                spill_type="open",
                spill_rc=exit_rc,
                spill_out_rc=exit_out_rc,
                own_pixels=own_px,
                own_z=[z0] * area,
                n_cells=area,
            )
            _build_node_curves(nd, nodes)
            nodes.append(nd)
            root_basins.append(nid)
            for r, c in pts:
                pixel_node[r, c] = nid
                pixel_leaf[r, c] = nid


def build_depression_tree(z, outlet_mask=None, detect_flat_lakes=True, min_flat_lake_cells=25):
    """Build exact depression merge/spill tree from raw 2D DEM z.

    Parameters
    ----------
    z : float array (H, W)
        Terrain elevation.
    outlet_mask : bool array (H, W), optional
        Baselevel sink mask (e.g. ocean ``z <= sea_level``). Cells in ``outlet_mask``
        are immediately open sinks and excluded from closed-basin storage.
    detect_flat_lakes : bool, default True
        If True, promote compact constant-elevation ``tie > 0`` pools (hydro-flattened
        lakes/reservoirs touching a narrow spillway) to zero-depth root nodes without
        changing total depression fill volume.
    min_flat_lake_cells : int, default 25
        Minimum cell area for hydro-flattened surface-lake detection.

    Returns a dict containing:
    - nodes: list of basin node dicts (leaves and internal merged nodes)
    - root_basins: indices of top-level basins that spill to the open exterior
    - pixel_leaf: int32 (H, W), ID of leaf basin owning pixel (-1 if exterior/open slope)
    - pixel_node: int32 (H, W), ID of exact node (leaf or merged) owning pixel (-1 if exterior)
    - open_terrace_dist: int32 (H, W), plateau BFS distance (``tie``) for resolving open flats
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
                spill_type="open",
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

    root_basins = []
    for node in nodes:
        if node["parent"] < 0:
            _build_node_curves(node, nodes)
            root_basins.append(node["id"])

    for node in nodes:
        if node["is_leaf"]:
            node["n_cells"] = len(node["own_pixels"])
        else:
            node["n_cells"] = len(node["own_pixels"]) + sum(nodes[c]["n_cells"] for c in node["children"])

    pnode_2d = pixel_node.reshape(H, W)
    pleaf_2d = pixel_leaf.reshape(H, W)
    if detect_flat_lakes:
        _detect_surface_lakes(
            z,
            tie,
            pnode_2d,
            pleaf_2d,
            nodes,
            root_basins,
            outlet_mask=outlet_mask,
            min_cells=min_flat_lake_cells,
        )

    return dict(
        nodes=nodes,
        root_basins=root_basins,
        pixel_leaf=pleaf_2d,
        pixel_node=pnode_2d,
        open_terrace_dist=tie,
        flat_floor_id=flat_floor_id,
        n_floors=n_floors,
    )


def _find_thin_saddle_breach(
    zb,
    basin_tag,
    claimed,
    rid,
    rs_b,
    cs_b,
    nd,
    h_protect,
    max_width,
    max_carve_ratio,
    min_drop,
):
    """Find minimal-elevation, minimal-carve-volume 1..2 px culvert across a basin rim."""
    H, W = zb.shape
    h_sp = nd["h_spill"]
    v_sp = nd["V_exact_spill"]
    hs = nd["hs"]
    vs = nd["V"]
    cand_in = []
    for rr, cc in zip(rs_b.tolist(), cs_b.tolist()):
        z0 = float(zb[rr, cc])
        if z0 >= h_sp - min_drop or z0 < h_protect + 1e-6:
            continue
        for dr, dc in NB8:
            r2, c2 = rr + dr, cc + dc
            if 0 <= r2 < H and 0 <= c2 < W and basin_tag[r2, c2] != rid:
                cand_in.append((z0, rr, cc))
                break
    if not cand_in:
        return None
    cand_in.sort()

    best = None
    for z0, r0, c0 in cand_in:
        if best is not None and z0 > best[0] + 1e-9:
            break
        v_saved = max(v_sp - float(np.interp(z0, hs, vs)), 0.0)
        if v_saved <= 1e-9:
            continue
        vc_lim = max_carve_ratio * v_saved

        for dr1, dc1 in NB8:
            r1, c1 = r0 + dr1, c0 + dc1
            if not (0 <= r1 < H and 0 <= c1 < W) or basin_tag[r1, c1] == rid or claimed[r1, c1]:
                continue
            z1 = float(zb[r1, c1])
            if z1 < z0:
                continue
            vc1 = z1 - z0
            if vc1 > vc_lim:
                continue
            for dr2, dc2 in NB8:
                r2, c2 = r1 + dr2, c1 + dc2
                if not (0 <= r2 < H and 0 <= c2 < W) or basin_tag[r2, c2] == rid:
                    continue
                z2 = float(zb[r2, c2])
                if z2 < z0 - 1e-6:
                    if vc1 >= min_drop and (best is None or (z0, vc1) < (best[0], best[1])):
                        best = (z0, vc1, ((r1, c1),), z2)
                elif max_width >= 2 and not claimed[r2, c2]:
                    vc2 = vc1 + max(0.0, z2 - z0)
                    if vc2 > vc_lim or max(z1, z2) - z0 < min_drop:
                        continue
                    if best is not None and vc2 >= best[1]:
                        continue
                    for dr3, dc3 in NB8:
                        r3, c3 = r2 + dr3, c2 + dc3
                        if not (0 <= r3 < H and 0 <= c3 < W) or basin_tag[r3, c3] == rid:
                            continue
                        z3 = float(zb[r3, c3])
                        if z3 < z0 - 1e-6 and (best is None or (z0, vc2) < (best[0], best[1])):
                            best = (z0, vc2, ((r1, c1), (r2, c2)), z3)
    return best


def breach_thin_saddles(
    z,
    max_width=2,
    max_carve_ratio=0.05,
    min_drop=0.25,
    min_vol=2.0,
    min_flat_lake_cells=20,
    n_passes=3,
    outlet_mask=None,
    return_info=False,
):
    """Carve 1..2 px culverts through thin raised embankments while preserving flat lake floors.

    Parameters
    ----------
    z : float array (H, W)
        Raw terrain elevation.
    max_width : int, default 2
        Maximum barrier thickness (1 or 2 pixels) to breach across a basin rim.
    max_carve_ratio : float, default 0.05
        Maximum ratio ``V_carve / V_saved`` permitted for a breach.
    min_drop : float, default 0.25
        Minimum embankment height and head reduction (elevation units).
    min_vol : float, default 2.0
        Minimum depression spill volume ``V_exact_spill`` to consider for breaching.
    min_flat_lake_cells : int, default 20
        Minimum ``flat_floor_id`` area treated as a protected natural lake floor.
    n_passes : int, default 3
        Maximum cascading breach passes.
    outlet_mask : bool array (H, W), optional
        Baselevel outlets protected from carving (allowed as breach exit targets).
    return_info : bool, default False
        If True, return ``(z_breached, info_dict)``.
    """
    H, W = z.shape
    zb = np.ascontiguousarray(z, dtype=np.float64).copy()
    if max_width < 1 or n_passes < 1:
        info = dict(n_breached=0, carved_volume=0.0)
        return (zb, info) if return_info else zb

    n_breached = 0
    total_vc = 0.0
    basin_tag = np.full((H, W), -1, dtype=np.int32)
    non_carvable = np.zeros((H, W), dtype=bool)
    non_carvable[0, :] = non_carvable[-1, :] = True
    non_carvable[:, 0] = non_carvable[:, -1] = True
    if outlet_mask is not None:
        non_carvable |= np.asarray(outlet_mask, dtype=bool)

    for _ in range(n_passes):
        tree = build_depression_tree(zb, outlet_mask=outlet_mask)
        nodes = tree["nodes"]
        ff = tree["flat_floor_id"]
        ff_vals, ff_cnts = np.unique(ff[ff >= 0], return_counts=True)
        prot_ff = {int(v) for v, c in zip(ff_vals, ff_cnts) if c >= min_flat_lake_cells}

        roots = sorted(
            [
                r
                for r in tree["root_basins"]
                if (not nodes[r].get("is_surface_lake", False))
                and nodes[r]["V_exact_spill"] >= min_vol
                and nodes[r]["depth"] >= 0.01
            ],
            key=lambda r: nodes[r]["V_exact_spill"],
            reverse=True,
        )
        claimed = non_carvable.copy()
        basin_tag.fill(-1)
        did_any = False

        for rid in roots:
            nd = nodes[rid]
            pxs = _collect_subtree_pixels(nodes, rid)
            rs_b, cs_b = pxs // W, pxs % W
            if claimed[rs_b, cs_b].any():
                continue

            h_protect = -1e300
            if prot_ff:
                ff_b = ff[rs_b, cs_b]
                for fv in np.unique(ff_b[ff_b >= 0]):
                    if int(fv) in prot_ff:
                        h_protect = max(h_protect, float(zb[rs_b, cs_b][ff_b == fv][0]))
            h_sp = nd["h_spill"]
            if h_sp - max(h_protect, float(zb[rs_b, cs_b].min())) < min_drop:
                continue

            basin_tag[rs_b, cs_b] = rid
            best = _find_thin_saddle_breach(
                zb, basin_tag, claimed, rid, rs_b, cs_b, nd, h_protect, max_width, max_carve_ratio, min_drop
            )
            if best is None:
                continue

            h_new, _vc, path, z_out = best
            k_len = len(path)
            z_end = max(z_out, h_new - 0.05)
            for idx_p, (rp, cp) in enumerate(path):
                frac = float(idx_p + 1) / float(k_len + 1)
                z_target = h_new + frac * (z_end - h_new)
                if zb[rp, cp] > z_target:
                    total_vc += float(zb[rp, cp] - z_target)
                    zb[rp, cp] = z_target
                claimed[rp, cp] = True
            claimed[rs_b, cs_b] = True
            n_breached += 1
            did_any = True

        if not did_any:
            break

    info = dict(n_breached=n_breached, carved_volume=total_vc)
    return (zb, info) if return_info else zb


# ---------------------------------------------------------------------------
# 3. Aridity Equilibrium, Death-Informed Infill & S=4 Vector DAG Extractor
# ---------------------------------------------------------------------------


def _outlet_dist_bfs(H, W, z, pnode, outlet_mask=None):
    """Compute BFS step distance from open sinks (border | outlet_mask) along non-increasing z over open (pnode < 0) pixels."""
    seed = np.zeros((H, W), dtype=bool)
    seed[0, :] = seed[-1, :] = True
    seed[:, 0] = seed[:, -1] = True
    if outlet_mask is not None:
        seed |= outlet_mask
    dist = np.full((H, W), -1, dtype=np.int32)
    dist[seed] = 0
    q = deque(zip(*np.nonzero(seed)))
    while q:
        r, c = q.popleft()
        d_cur = int(dist[r, c])
        nd = d_cur + 1
        zr = z[r, c]
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and dist[rr, cc] < 0 and pnode[rr, cc] < 0:
                if d_cur == 0 or z[rr, cc] >= zr - 1e-12:
                    dist[rr, cc] = nd
                    q.append((rr, cc))
    return dist, seed


def build_raw_unfilled_field(z, tree, p=2.0, outlet_mask=None):
    """Build mfd_field(z, p) on slopes, resolving open quantization terraces and outlet-adjacent flats."""
    H, W = z.shape
    vx = np.zeros((H, W), dtype=np.float64)
    vy = np.zeros((H, W), dtype=np.float64)
    ws = np.zeros((H, W), dtype=np.float64)
    for dr, dc in NB8:
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        d = np.hypot(dr, dc)
        s = np.maximum((z - sh) / d, 0.0) ** p
        vx += s * dc / d
        vy += s * dr / d
        ws += s

    tie = tree["open_terrace_dist"].astype(np.float64)
    flat_open = (ws == 0) & (tie > 0)
    if flat_open.any():
        tvx = np.zeros((H, W), dtype=np.float64)
        tvy = np.zeros((H, W), dtype=np.float64)
        tws = np.zeros((H, W), dtype=np.float64)
        for dr, dc in NB8:
            sh_t = np.full((H, W), np.inf)
            sh_z = np.full((H, W), np.inf)
            r0, r1 = max(0, -dr), H - max(0, dr)
            c0, c1 = max(0, -dc), W - max(0, dc)
            sh_t[r0:r1, c0:c1] = tie[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            sh_z[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            d = np.hypot(dr, dc)
            valid = (sh_z <= z + 1e-12) & (tie > sh_t)
            s = np.where(valid, (tie - sh_t) / d, 0.0)
            tvx += s * dc / d
            tvy += s * dr / d
            tws += s
        use_t = flat_open & (tws > 0)
        vx[use_t] = tvx[use_t]
        vy[use_t] = tvy[use_t]
        ws[use_t] = tws[use_t]

    if outlet_mask is not None and "pixel_node" in tree:
        pnode = tree["pixel_node"]
        need_out = (ws == 0) & (~outlet_mask) & (pnode < 0)
        if need_out.any():
            dist_out, _ = _outlet_dist_bfs(H, W, z, pnode, outlet_mask=outlet_mask)
            ovx = np.zeros((H, W), dtype=np.float64)
            ovy = np.zeros((H, W), dtype=np.float64)
            ows = np.zeros((H, W), dtype=np.float64)
            for dr, dc in NB8:
                sh_d = np.full((H, W), 10**9, dtype=np.int32)
                sh_z = np.full((H, W), np.inf)
                r0, r1 = max(0, -dr), H - max(0, dr)
                c0, c1 = max(0, -dc), W - max(0, dc)
                sh_d[r0:r1, c0:c1] = dist_out[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
                sh_z[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
                d = np.hypot(dr, dc)
                valid = (dist_out > 0) & (sh_d >= 0) & (sh_d < dist_out) & ((sh_d == 0) | (sh_z <= z + 1e-12))
                s = np.where(valid, (dist_out - sh_d) / d, 0.0)
                ovx += s * dc / d
                ovy += s * dr / d
                ows += s
            use_o = need_out & (ows > 0)
            vx[use_o] = ovx[use_o]
            vy[use_o] = ovy[use_o]
            ws[use_o] = ows[use_o]

    ws[ws == 0] = 1.0
    return vx / ws, vy / ws


def _d8_open_dir(z, tree, outlet_mask=None):
    """Steepest-descent unit D8 vectors on z, breaking open-terrace ties and outlet-adjacent flats."""
    H, W = z.shape
    tie = tree["open_terrace_dist"].astype(np.float64)
    best_s = np.zeros((H, W), dtype=np.float64)
    best_dx = np.zeros((H, W), dtype=np.float64)
    best_dy = np.zeros((H, W), dtype=np.float64)
    for dr, dc in NB8:
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        d = np.hypot(dr, dc)
        s = (z - sh) / d
        m = s > best_s
        best_s[m] = s[m]
        best_dx[m] = dc / d
        best_dy[m] = dr / d

    need_t = (best_s == 0) & (tie > 0)
    if need_t.any():
        best_ts = np.zeros((H, W), dtype=np.float64)
        for dr, dc in NB8:
            sh_t = np.full((H, W), np.inf)
            sh_z = np.full((H, W), np.inf)
            r0, r1 = max(0, -dr), H - max(0, dr)
            c0, c1 = max(0, -dc), W - max(0, dc)
            sh_t[r0:r1, c0:c1] = tie[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            sh_z[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            d = np.hypot(dr, dc)
            valid = (sh_z <= z + 1e-12) & (tie > sh_t)
            ts = np.where(valid, (tie - sh_t) / d, 0.0)
            m = need_t & (ts > best_ts)
            best_ts[m] = ts[m]
            best_dx[m] = dc / d
            best_dy[m] = dr / d

    if outlet_mask is not None and "pixel_node" in tree:
        pnode = tree["pixel_node"]
        need_out = (np.hypot(best_dx, best_dy) < 1e-9) & (~outlet_mask) & (pnode < 0)
        if need_out.any():
            dist_out, _ = _outlet_dist_bfs(H, W, z, pnode, outlet_mask=outlet_mask)
            best_ds = np.zeros((H, W), dtype=np.float64)
            for dr, dc in NB8:
                sh_d = np.full((H, W), 10**9, dtype=np.int32)
                sh_z = np.full((H, W), np.inf)
                r0, r1 = max(0, -dr), H - max(0, dr)
                c0, c1 = max(0, -dc), W - max(0, dc)
                sh_d[r0:r1, c0:c1] = dist_out[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
                sh_z[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
                d = np.hypot(dr, dc)
                valid = (dist_out > 0) & (sh_d >= 0) & (sh_d < dist_out) & ((sh_d == 0) | (sh_z <= z + 1e-12))
                ds = np.where(valid, (dist_out - sh_d) / d, 0.0)
                m = need_out & (ds > best_ds)
                best_ds[m] = ds[m]
                best_dx[m] = dc / d
                best_dy[m] = dr / d
    return best_dx, best_dy


def pre_resolve_micropits(z, max_vol=0.0):
    """Optionally infill only sub-scale noise depressions with V_exact_spill <= max_vol in O(N)."""
    if max_vol <= 0.0:
        return z.copy()
    tree = build_depression_tree(z)
    nodes = tree["nodes"]
    z_out = z.copy().ravel()

    for nid, node in enumerate(nodes):
        if node["V_exact_spill"] <= max_vol:
            pid = node["parent"]
            if pid >= 0 and nodes[pid]["V_exact_spill"] <= max_vol:
                continue
            sub_px = _collect_subtree_pixels(nodes, nid)
            if sub_px.size > 0:
                z_out[sub_px] = np.maximum(z_out[sub_px], node["h_spill"])
    return z_out.reshape(z.shape)


def _trace_points(z, tree, vx, vy, d8x, d8y, px_in, py_in, forbid_mask_fn=None, outlet_mask=None, step=0.25, maxsteps=6000, S=4):
    """Trace points on (vx, vy) with D8 fallback until domain exit or leaf basin entry."""
    H, W = z.shape
    SH, SW = H * S, W * S
    pleaf = tree["pixel_leaf"]
    px = px_in.astype(np.float64).copy()
    py = py_in.astype(np.float64).copy()
    N = px.size
    ids = np.arange(N, dtype=np.int64)

    fate = np.zeros(N, dtype=np.int8)
    hit_leaf = np.full(N, -1, dtype=np.int32)
    hit_x = np.full(N, np.nan, dtype=np.float64)
    hit_y = np.full(N, np.nan, dtype=np.float64)

    hist = np.full((N, 8), -1, dtype=np.int64)
    hist[:, 0] = _subcell_index(px, py, S, SH, SW)
    hist_ptr = np.ones(N, dtype=np.int32)

    for _ in range(maxsteps):
        if ids.size == 0:
            break
        ri = np.clip(np.rint(py).astype(int), 0, H - 1)
        ci = np.clip(np.rint(px).astype(int), 0, W - 1)
        lf = pleaf[ri, ci]
        if forbid_mask_fn is not None:
            lf = np.where(forbid_mask_fn(ids, lf), -1, lf)
        in_leaf = lf >= 0
        out = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
        if outlet_mask is not None:
            out |= outlet_mask[ri, ci]
        done = in_leaf | out
        if in_leaf.any():
            j = ids[in_leaf]
            fate[j] = 2
            hit_leaf[j] = lf[in_leaf]
            hit_x[j] = px[in_leaf]
            hit_y[j] = py[in_leaf]
        if (out & ~in_leaf).any():
            j = ids[out & ~in_leaf]
            fate[j] = 1
            hit_x[j] = px[out & ~in_leaf]
            hit_y[j] = py[out & ~in_leaf]
        if done.any():
            k = ~done
            ids, px, py, hist, hist_ptr = ids[k], px[k], py[k], hist[k], hist_ptr[k]
        if ids.size == 0:
            break

        a = bilin(vx, px, py)
        b = bilin(vy, px, py)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))
        c_try = _subcell_index(px + step * hx_try, py + step * hy_try, S, SH, SW)
        need_fb = stall0 | np.any(hist == c_try[:, None], axis=1)
        if need_fb.any():
            rf = np.clip(np.rint(py[need_fb]).astype(int), 0, H - 1)
            cf = np.clip(np.rint(px[need_fb]).astype(int), 0, W - 1)
            a[need_fb] = d8x[rf, cf]
            b[need_fb] = d8y[rf, cf]
            m = np.hypot(a, b)

        stall = m < 1e-9
        if stall.any():
            fate[ids[stall]] = 3
            hit_x[ids[stall]] = px[stall]
            hit_y[ids[stall]] = py[stall]
            k2 = ~stall
            ids, px, py, a, b, m, hist, hist_ptr = (
                ids[k2], px[k2], py[k2], a[k2], b[k2], m[k2], hist[k2], hist_ptr[k2]
            )
        if ids.size == 0:
            break

        px += step * a / m
        py += step * b / m
        c_new = _subcell_index(px, py, S, SH, SW)
        moved = c_new != hist[np.arange(ids.size), (hist_ptr - 1) % 8]
        if moved.any():
            mi = np.flatnonzero(moved)
            hist[mi, hist_ptr[mi] % 8] = c_new[mi]
            hist_ptr[mi] += 1

    if ids.size > 0:
        fate[ids] = 3
        hit_x[ids] = px
        hit_y[ids] = py
    return fate, hit_leaf, hit_x, hit_y


def _get_subtree_leaves(nodes, nid):
    """Return leaf node IDs inside the depression subtree rooted at ``nid``."""
    leaves = []
    stack = [nid]
    while stack:
        cur = stack.pop()
        if nodes[cur]["is_leaf"]:
            leaves.append(cur)
        else:
            stack.extend(nodes[cur]["children"])
    return leaves


def compute_hillslope_and_spill_links(z, tree, seed=0, outlet_mask=None):
    """Trace stratified droplets to measure local leaf catchments A_local and acyclic spill cascade links."""
    H, W = z.shape
    nodes = tree["nodes"]
    n_nodes = len(nodes)
    vx, vy = build_raw_unfilled_field(z, tree, p=2.0, outlet_mask=outlet_mask)
    d8x, d8y = _d8_open_dir(z, tree, outlet_mask=outlet_mask)

    rng = np.random.default_rng(seed)
    if outlet_mask is not None:
        rr, cc = np.nonzero(~outlet_mask)
        px = np.clip(cc.astype(np.float64) + rng.uniform(-0.5, 0.5, cc.size), 0.0, W - 1.0)
        py = np.clip(rr.astype(np.float64) + rng.uniform(-0.5, 0.5, rr.size), 0.0, H - 1.0)
    else:
        rr, cc = np.mgrid[0:H, 0:W]
        px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, W - 1.0)
        py = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, H - 1.0)

    fate, hit_leaf, _, _ = _trace_points(z, tree, vx, vy, d8x, d8y, px, py, outlet_mask=outlet_mask)
    valid_d = hit_leaf >= 0
    A_local = np.bincount(hit_leaf[valid_d], minlength=n_nodes).astype(np.float64)
    hillslope_outlet = float((fate == 1).sum())
    hillslope_stalls = int((fate == 3).sum())

    open_nodes = [n["id"] for n in nodes if n["spill_type"] == "open" and n["spill_out_rc"] is not None]
    downstream_leaf = np.full(n_nodes, -1, dtype=np.int32)
    if open_nodes:
        sx = np.array([nodes[nid]["spill_out_rc"][1] for nid in open_nodes], dtype=np.float64)
        sy = np.array([nodes[nid]["spill_out_rc"][0] for nid in open_nodes], dtype=np.float64)
        spill_h = np.array([nodes[nid]["h_spill"] for nid in open_nodes], dtype=np.float64)

        leaf_root_h = np.zeros(n_nodes, dtype=np.float64)
        for n in nodes:
            if n["is_leaf"]:
                cur = n
                while cur["parent"] >= 0:
                    cur = nodes[cur["parent"]]
                leaf_root_h[n["id"]] = cur["h_spill"]

        def forbid_fn(idx_arr, lf_arr):
            bad = np.zeros(idx_arr.size, dtype=bool)
            ok = lf_arr >= 0
            if ok.any():
                bad[ok] = leaf_root_h[lf_arr[ok]] >= spill_h[idx_arr[ok]] - 1e-9
            return bad

        sfate, sh_leaf, _, _ = _trace_points(z, tree, vx, vy, d8x, d8y, sx, sy, forbid_mask_fn=forbid_fn, outlet_mask=outlet_mask)
        for j, nid in enumerate(open_nodes):
            downstream_leaf[nid] = int(sh_leaf[j]) if sfate[j] == 2 else -1

    return dict(
        A_local=A_local,
        hillslope_outlet=hillslope_outlet,
        hillslope_stalls=hillslope_stalls,
        downstream_leaf=downstream_leaf,
        vx=vx,
        vy=vy,
        d8x=d8x,
        d8y=d8y,
        droplet_fate=fate,
        droplet_leaf=hit_leaf,
    )


def _eval_single_basin_eq(node, q_in, k, CW=None):
    """Compute steady-state equilibrium (h_eq, A_eq, Q_evap, Q_out, overtop) for one node."""
    hs, A = node["hs"], node["A"]
    h_fl, h_sp = node["h_floor"], node["h_spill"]
    a_fl, a_sp = node["A_floor"], node["A_spill"]

    if q_in <= 0.0:
        return dict(h_eq=h_fl, A_eq=a_fl, Q_in=0.0, Q_evap=0.0, Q_out=0.0, overtop=False, status="dry")
    if q_in <= k * a_fl + 1e-12:
        return dict(h_eq=h_fl, A_eq=a_fl, Q_in=q_in, Q_evap=q_in, Q_out=0.0, overtop=False, status="dry")
    if q_in <= k * a_sp + 1e-12:
        if hs.size == 1 or abs(h_sp - h_fl) < 1e-12:
            h_eq = h_sp
        else:
            idx = int(np.searchsorted(k * A, q_in, side="left"))
            h_eq = float(hs[min(idx, hs.size - 1)])
        return dict(h_eq=h_eq, A_eq=q_in / max(k, 1e-15), Q_in=q_in, Q_evap=q_in, Q_out=0.0, overtop=False, status="eq_lake")

    if CW is None or CW <= 0:
        h_eq = h_sp
        a_eq = a_sp
        q_ev = k * a_eq
        q_out = max(q_in - q_ev, 0.0)
    else:
        def fw(dh):
            return CW * (dh ** 1.5) + k * a_sp - q_in

        dh_max = ((q_in / CW) ** (2.0 / 3.0)) + 1.0
        dh = float(brentq(fw, 0.0, dh_max))
        h_eq = h_sp + dh
        a_eq = a_sp
        q_ev = k * a_eq
        q_out = max(q_in - q_ev, 0.0)
    return dict(h_eq=h_eq, A_eq=a_eq, Q_in=q_in, Q_evap=q_ev, Q_out=q_out, overtop=True, status="spilling")


def solve_aridity_equilibrium(tree, routing, k, rain=1.0, CW=None):
    """Solve exact steady-state aridity equilibrium across the entire depression merge/cascade tree."""
    nodes = tree["nodes"]
    n_nodes = len(nodes)
    A_local = routing["A_local"]
    downstream_leaf = routing["downstream_leaf"]

    leaf_to_root = np.full(n_nodes, -1, dtype=np.int32)
    for n in nodes:
        if n["is_leaf"]:
            cur = n
            while cur["parent"] >= 0:
                cur = nodes[cur["parent"]]
            leaf_to_root[n["id"]] = cur["id"]

    roots_desc = sorted(tree["root_basins"], key=lambda r: nodes[r]["h_spill"], reverse=True)

    leaf_q = rain * A_local.copy()
    subtree_q = np.zeros(n_nodes, dtype=np.float64)
    for nid_i in range(n_nodes):
        if nodes[nid_i]["is_leaf"]:
            subtree_q[nid_i] = leaf_q[nid_i]
        else:
            subtree_q[nid_i] = sum(subtree_q[c] for c in nodes[nid_i]["children"])

    node_state = [None] * n_nodes
    root_state = {}

    def _mark_children_merged(children, parent_nid, h_eq):
        stack = list(children)
        while stack:
            sub = stack.pop()
            node_state[sub] = dict(
                node_id=sub,
                active_mode="merged_under_parent",
                merged_parent=parent_nid,
                h_eq=h_eq,
                Q_in=0.0,
                Q_evap=0.0,
                Q_out=0.0,
                overtop=False,
                status="merged_under_parent",
            )
            if not nodes[sub]["is_leaf"]:
                stack.extend(nodes[sub]["children"])

    def solve_subtree(nid, extra_q=0.0):
        node = nodes[nid]
        q_tot = float(subtree_q[nid]) + float(extra_q)
        if node["is_leaf"]:
            st = _eval_single_basin_eq(node, q_tot, k, CW=CW)
            st["node_id"] = nid
            st["active_mode"] = st["status"]
            node_state[nid] = st
            return st

        children = node["children"]
        if q_tot >= k * node["A_floor"] - 1e-12:
            st_m = _eval_single_basin_eq(node, q_tot, k, CW=CW)
            st_m["node_id"] = nid
            st_m["active_mode"] = "merged_spilling" if st_m["overtop"] else "merged_closed"
            node_state[nid] = st_m
            _mark_children_merged(children, nid, st_m["h_eq"])
            return st_m

        child_extra = np.zeros(len(children), dtype=np.float64)
        if extra_q > 0.0:
            best_c = min(range(len(children)), key=lambda i: nodes[children[i]]["h_floor"])
            child_extra[best_c] = extra_q

        sum_k_asp = sum(k * nodes[cid]["A_spill"] for cid in children)
        if q_tot >= sum_k_asp - 1e-12:
            st_m = dict(
                h_eq=node["h_floor"],
                A_eq=q_tot / max(k, 1e-15),
                Q_in=q_tot,
                Q_evap=q_tot,
                Q_out=0.0,
                overtop=False,
                status="saddle_borderline",
                node_id=nid,
                active_mode="saddle_borderline",
            )
            node_state[nid] = st_m
            _mark_children_merged(children, nid, node["h_floor"])
            return st_m

        q_c = [float(subtree_q[cid]) + float(child_extra[i]) for i, cid in enumerate(children)]
        over_idx = [i for i, cid in enumerate(children) if q_c[i] > k * nodes[cid]["A_spill"] + 1e-12]
        under_idx = [i for i, cid in enumerate(children) if q_c[i] <= k * nodes[cid]["A_spill"] + 1e-12]

        if over_idx and under_idx:
            e_tot = sum(
                _eval_single_basin_eq(nodes[children[i]], q_c[i], k, CW=CW)["Q_out"]
                for i in over_idx
            )
            deficits = np.array([max(k * nodes[children[i]]["A_spill"] - q_c[i], 0.0) for i in under_idx])
            d_sum = float(deficits.sum())
            if d_sum > 1e-12:
                shares = deficits / d_sum
                for pos, u_i in enumerate(under_idx):
                    child_extra[u_i] += e_tot * float(shares[pos])

        c_res = []
        for idx_c, cid in enumerate(children):
            c_res.append(solve_subtree(cid, extra_q=child_extra[idx_c]))

        if over_idx and under_idx:
            for o_i in over_idx:
                c_res[o_i]["active_mode"] = "saddle_spill"
                node_state[children[o_i]]["active_mode"] = "saddle_spill"

        q_ev_sum = sum(st["Q_evap"] for st in c_res)
        st_m = dict(
            h_eq=max(st["h_eq"] for st in c_res),
            A_eq=sum(st["A_eq"] for st in c_res),
            Q_in=q_tot,
            Q_evap=q_ev_sum,
            Q_out=0.0,
            overtop=False,
            status="separate",
            node_id=nid,
            active_mode="separate",
        )
        node_state[nid] = st_m
        return st_m

    outlet_from_spills = 0.0
    total_evap = 0.0
    for rid in roots_desc:
        st_r = solve_subtree(rid)
        root_state[rid] = st_r
        total_evap += st_r["Q_evap"]
        q_out = st_r["Q_out"]
        if q_out > 0.0:
            dl = int(downstream_leaf[rid])
            if dl >= 0:
                leaf_q[dl] += q_out
                cur_up = dl
                while cur_up >= 0:
                    subtree_q[cur_up] += q_out
                    cur_up = nodes[cur_up]["parent"]
            else:
                outlet_from_spills += q_out

    return dict(
        k=k,
        rain=rain,
        node_state=node_state,
        root_state=root_state,
        leaf_q_total=leaf_q,
        total_evap=total_evap,
        outlet_from_spills=outlet_from_spills,
        outlet_total=rain * routing["hillslope_outlet"] + outlet_from_spills,
    )


def _sink_seeded_priority_flood_eps(z_eff, sink_basin, eps=1e-5, outlet_mask=None):
    """Ensure every non-sink pixel drains strictly downhill to border or a terminal sink_basin."""
    H, W = z_eff.shape
    out = z_eff.copy()
    closed = np.zeros((H, W), dtype=bool)
    pq = []
    seed_mask = sink_basin >= 0
    seed_mask[0, :] = seed_mask[-1, :] = True
    seed_mask[:, 0] = seed_mask[:, -1] = True
    if outlet_mask is not None:
        seed_mask |= outlet_mask
    sr, sc = np.nonzero(seed_mask)
    for r, c in zip(sr.tolist(), sc.tolist()):
        closed[r, c] = True
        heapq.heappush(pq, (float(out[r, c]), r, c))

    while pq:
        h, r, c = heapq.heappop(pq)
        for dr, dc in NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and not closed[rr, cc]:
                closed[rr, cc] = True
                if out[rr, cc] <= h:
                    out[rr, cc] = h + eps
                heapq.heappush(pq, (float(out[rr, cc]), rr, cc))
    return out


def build_death_informed_surface(z, tree, eq, eps=1e-5, outlet_mask=None):
    """Build partially infilled DEM z_eff & terminal sink mask from aridity equilibrium."""
    H, W = z.shape
    nodes = tree["nodes"]
    z_eff = z.copy()
    sink_basin = np.full((H, W), -1, dtype=np.int32)
    spill_node_alpha = np.ones(len(nodes), dtype=np.float64)
    spill_mask_id = np.full((H, W), -1, dtype=np.int32)

    spilling_nodes = []

    def mark_active(nid):
        st = eq["node_state"][nid]
        if st is None:
            return
        mode = st["active_mode"]
        if mode in ("dry", "eq_lake", "merged_closed", "saddle_borderline"):
            h_eq = st["h_eq"]
            pxs = _collect_subtree_pixels(nodes, nid)
            if pxs.size > 0:
                r = pxs // W
                c = pxs % W
                wet = z[r, c] <= h_eq + 1e-9
                if mode == "dry":
                    wet |= z[r, c] <= nodes[nid]["h_floor"] + 1e-9
                sink_basin[r[wet], c[wet]] = nid
                z_eff[r[wet], c[wet]] = np.maximum(z_eff[r[wet], c[wet]], h_eq)
        elif mode in ("spilling", "merged_spilling", "saddle_spill"):
            q_in = max(st["Q_in"], 1e-12)
            spill_node_alpha[nid] = st["Q_out"] / q_in
            pxs = _collect_subtree_pixels(nodes, nid)
            if pxs.size > 0:
                r = pxs // W
                c = pxs % W
                spill_mask_id[r, c] = nid
                spilling_nodes.append((nid, r, c))
        elif mode == "separate":
            for cid in nodes[nid]["children"]:
                mark_active(cid)

    for rid in tree["root_basins"]:
        mark_active(rid)

    if spilling_nodes:
        dist = np.full((H, W), -1, dtype=np.int32)
        q = deque()
        for nid, _r, _c in spilling_nodes:
            sp_r, sp_c = nodes[nid]["spill_rc"]
            if spill_mask_id[sp_r, sp_c] == nid:
                dist[sp_r, sp_c] = 0
                q.append((sp_r, sp_c, nid))
            else:
                for dr, dc in NB8:
                    rr, cc2 = sp_r + dr, sp_c + dc
                    if 0 <= rr < H and 0 <= cc2 < W and spill_mask_id[rr, cc2] == nid and dist[rr, cc2] < 0:
                        dist[rr, cc2] = 1
                        q.append((rr, cc2, nid))
        while q:
            cr, cc, nid = q.popleft()
            dnext = dist[cr, cc] + 1
            for dr, dc in NB8:
                rr, cc2 = cr + dr, cc + dc
                if 0 <= rr < H and 0 <= cc2 < W and spill_mask_id[rr, cc2] == nid and dist[rr, cc2] < 0:
                    dist[rr, cc2] = dnext
                    q.append((rr, cc2, nid))
        for nid, r, c in spilling_nodes:
            h_sp = nodes[nid]["h_spill"]
            d_sub = dist[r, c]
            max_d = max(int(d_sub.max()), 1)
            d_val = np.where(d_sub >= 0, d_sub, max_d + 1)
            z_eff[r, c] = np.maximum(z_eff[r, c], h_sp + eps * d_val)

    z_eff = _sink_seeded_priority_flood_eps(z_eff, sink_basin, eps=eps, outlet_mask=outlet_mask)
    return z_eff, sink_basin, spill_mask_id, spill_node_alpha


def _pt_seg_dist_sq(px, py, ax, ay, bx, by):
    """Vectorized squared distance from point (px, py) to segment (ax, ay)-(bx, by)."""
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay
    ab2 = abx * abx + aby * aby
    t = np.where(ab2 > 1e-18, (apx * abx + apy * aby) / np.maximum(ab2, 1e-18), 0.0)
    t = np.clip(t, 0.0, 1.0)
    dx = px - (ax + t * abx)
    dy = py - (ay + t * aby)
    return dx * dx + dy * dy


def _seg_seg_dist_sq(ax, ay, bx, by, cx, cy, dx, dy):
    """Exact vectorized squared distance between 2D segments AB and CD."""
    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy
    acx, acy = cx - ax, cy - ay
    adx, ady = dx - ax, dy - ay
    cax, cay = -acx, -acy
    cbx, cby = bx - cx, by - cy

    o1 = abx * acy - aby * acx
    o2 = abx * ady - aby * adx
    o3 = cdx * cay - cdy * cax
    o4 = cdx * cby - cdy * cbx
    inter = ((o1 * o2) < 0.0) & ((o3 * o4) < 0.0)

    d1 = _pt_seg_dist_sq(ax, ay, cx, cy, dx, dy)
    d2 = _pt_seg_dist_sq(bx, by, cx, cy, dx, dy)
    d3 = _pt_seg_dist_sq(cx, cy, ax, ay, bx, by)
    d4 = _pt_seg_dist_sq(dx, dy, ax, ay, bx, by)
    dmin = np.minimum(np.minimum(d1, d2), np.minimum(d3, d4))
    return np.where(inter, 0.0, dmin)


def build_death_attenuated_dag(
    z,
    tree,
    eq,
    S=4,
    dot_thresh=0.7,
    step=0.15,
    r_merge=None,
    maxsteps=20000,
    seed=0,
    outlet_mask=None,
):
    """Extract S=4 vector DAG on the death-informed surface with isotropic merging and exact lake attenuation."""
    H, W = z.shape
    SH, SW = H * S, W * S
    if r_merge is None:
        r_merge = 0.22 * (4.0 / float(S))
    z_eff, sink_basin, spill_mask_id, spill_node_alpha = build_death_informed_surface(z, tree, eq, outlet_mask=outlet_mask)

    empty_tie = np.zeros((H, W), dtype=np.int32)
    tree_eff_flats = dict(open_terrace_dist=empty_tie)
    vx, vy = build_raw_unfilled_field(z_eff, tree_eff_flats, p=2.0)
    d8x, d8y = _d8_open_dir(z_eff, tree_eff_flats)

    rng = np.random.default_rng(seed)
    if outlet_mask is not None:
        rr, cc = np.nonzero(~outlet_mask)
        px = np.clip(cc.astype(np.float64) + rng.uniform(-0.5, 0.5, cc.size), 0.0, W - 1.0)
        py = np.clip(rr.astype(np.float64) + rng.uniform(-0.5, 0.5, rr.size), 0.0, H - 1.0)
    else:
        rr, cc = np.mgrid[0:H, 0:W]
        px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, W - 1.0)
        py = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, H - 1.0)
    N = px.size

    orig_order = np.arange(N, dtype=np.int64)
    perm0 = rng.permutation(N)
    px = px[perm0]
    py = py[perm0]
    orig_order = orig_order[perm0]

    def sub_rc(x, y):
        sr = np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1)
        sc = np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)
        return sr, sc

    def cell(x, y):
        sr, sc = sub_rc(x, y)
        return sr * SW + sc

    def at_edge(x, y):
        r = np.clip(np.rint(y).astype(int), 0, H - 1)
        c = np.clip(np.rint(x).astype(int), 0, W - 1)
        out = (r <= 0) | (r >= H - 1) | (c <= 0) | (c >= W - 1)
        if outlet_mask is not None:
            out |= outlet_mask[r, c]
        return out

    def at_sink(x, y):
        r = np.clip(np.rint(y).astype(int), 0, H - 1)
        c = np.clip(np.rint(x).astype(int), 0, W - 1)
        return sink_basin[r, c]

    cap = N * 3
    node_x = np.empty(cap, np.float32)
    node_y = np.empty(cap, np.float32)
    node_px = np.empty(cap, np.float32)
    node_py = np.empty(cap, np.float32)
    node_hx = np.empty(cap, np.float32)
    node_hy = np.empty(cap, np.float32)
    node_next = np.full(cap, -1, np.int32)
    node_stream = np.full(cap, -1, np.int32)
    node_w = np.zeros(cap, np.float64)
    node_edge = np.zeros(cap, bool)
    node_sink = np.full(cap, -1, np.int32)
    n_nodes = 0

    def ensure_cap(need):
        nonlocal cap, node_x, node_y, node_px, node_py, node_hx, node_hy
        nonlocal node_next, node_stream, node_w, node_edge, node_sink
        if n_nodes + need <= cap:
            return
        new_cap = max(cap * 2, n_nodes + need + 4096)
        node_x = np.resize(node_x, new_cap)
        node_y = np.resize(node_y, new_cap)
        node_px = np.resize(node_px, new_cap)
        node_py = np.resize(node_py, new_cap)
        node_hx = np.resize(node_hx, new_cap)
        node_hy = np.resize(node_hy, new_cap)
        nn = np.full(new_cap, -1, np.int32)
        nn[:cap] = node_next
        node_next = nn
        ns = np.full(new_cap, -1, np.int32)
        ns[:cap] = node_stream
        node_stream = ns
        nw = np.zeros(new_cap, np.float64)
        nw[:cap] = node_w
        node_w = nw
        ne = np.zeros(new_cap, bool)
        ne[:cap] = node_edge
        node_edge = ne
        nsnk = np.full(new_cap, -1, np.int32)
        nsnk[:cap] = node_sink
        node_sink = nsnk
        cap = new_cap

    subgrid_slots = np.full((SH * SW, 2), -1, np.int32)
    droplet_root_perm = np.full(N, -1, np.int32)
    uf_parent = np.arange(N, dtype=np.int32)

    def uf_find(x):
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    a0, b0 = bilin(vx, px, py), bilin(vy, px, py)
    m0 = np.hypot(a0, b0)
    m0[m0 < 1e-9] = 1.0
    c0 = cell(px, py)
    e0 = at_edge(px, py)
    s0 = at_sink(px, py)
    term0 = e0 | (s0 >= 0)

    _, uniq_i, inv_i = np.unique(c0, return_index=True, return_inverse=True)
    ensure_cap(uniq_i.size)
    r_ids = np.arange(n_nodes, n_nodes + uniq_i.size, dtype=np.int32)
    node_x[r_ids], node_y[r_ids] = px[uniq_i], py[uniq_i]
    node_px[r_ids], node_py[r_ids] = px[uniq_i], py[uniq_i]
    node_hx[r_ids], node_hy[r_ids] = a0[uniq_i] / m0[uniq_i], b0[uniq_i] / m0[uniq_i]
    node_edge[r_ids] = e0[uniq_i] & (s0[uniq_i] < 0)
    node_sink[r_ids] = s0[uniq_i]
    node_stream[r_ids] = np.arange(uniq_i.size, dtype=np.int32)
    n_nodes += uniq_i.size
    subgrid_slots[c0[uniq_i], 0] = r_ids
    droplet_root_perm[:] = r_ids[inv_i]

    droplet_root = np.empty(N, dtype=np.int32)
    droplet_root[orig_order] = droplet_root_perm
    np.add.at(node_w, droplet_root, eq["rain"])

    active_ids = np.where(~term0[uniq_i])[0]
    cur_node = r_ids[active_ids]
    cur_stream = active_ids.astype(np.int32)
    apx, apy = px[uniq_i[active_ids]].copy(), py[uniq_i[active_ids]].copy()
    alast = c0[uniq_i[active_ids]].copy()
    hist = np.full((cur_node.size, 8), -1, np.int64)
    hist[:, 0] = alast
    hist_ptr = np.ones(cur_node.size, np.int32)
    stay_count = np.zeros(cur_node.size, np.int32)
    max_stay = max(4, int(np.ceil(2.0 / max(S * step, 1e-6))) + 1)

    nbr_offsets = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)], dtype=np.int64)
    r_merge_sq = r_merge * r_merge

    for _ in range(maxsteps):
        if cur_node.size == 0:
            break
        old_x = apx.copy()
        old_y = apy.copy()

        a, b = bilin(vx, apx, apy), bilin(vy, apx, apy)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))
        c_try = cell(apx + step * hx_try, apy + step * hy_try)
        need_fb = (
            stall0
            | (stay_count >= max_stay)
            | ((c_try != alast) & np.any(hist == c_try[:, None], axis=1))
        )
        if need_fb.any():
            rf = np.clip(np.rint(apy[need_fb]).astype(int), 0, H - 1)
            cf = np.clip(np.rint(apx[need_fb]).astype(int), 0, W - 1)
            a[need_fb], b[need_fb] = d8x[rf, cf], d8y[rf, cf]
            m = np.hypot(a, b)

        stall = m < 1e-9
        m[stall] = 1.0
        hx, hy = a / m, b / m
        apx = np.where(stall, apx, apx + step * hx)
        apy = np.where(stall, apy, apy + step * hy)

        snk = at_sink(apx, apy)
        out = at_edge(apx, apy) & (snk < 0)
        term_hit = out | (snk >= 0)
        c = cell(apx, apy)
        moved = (c != alast) & (~stall)

        mv_idx = np.where(moved)[0]
        merge_mask = np.zeros(cur_node.size, dtype=bool)
        if mv_idx.size > 0:
            sr_m, sc_m = sub_rc(apx[mv_idx], apy[mv_idx])
            nr = np.clip(sr_m[:, None] + nbr_offsets[None, :, 0], 0, SH - 1)
            nc9 = np.clip(sc_m[:, None] + nbr_offsets[None, :, 1], 0, SW - 1)
            cands = subgrid_slots[nr * SW + nc9].reshape(mv_idx.size, -1)

            valid_c = cands >= 0
            safe_c = np.where(valid_c, cands, 0)
            not_self = node_stream[safe_c] != cur_stream[mv_idx, None]
            dot = hx[mv_idx, None] * node_hx[safe_c] + hy[mv_idx, None] * node_hy[safe_c]
            cand_ok = valid_c & not_self & (dot > dot_thresh)

            ri_ok, ci_ok = np.nonzero(cand_ok)
            if ri_ok.size > 0:
                mi_ok = mv_idx[ri_ok]
                tg_ok = cands[ri_ok, ci_ok]
                d2_ok = _seg_seg_dist_sq(
                    old_x[mi_ok],
                    old_y[mi_ok],
                    apx[mi_ok],
                    apy[mi_ok],
                    node_px[tg_ok],
                    node_py[tg_ok],
                    node_x[tg_ok],
                    node_y[tg_ok],
                )
                within = d2_ok <= r_merge_sq
                if within.any():
                    ri_w = ri_ok[within]
                    tg_w = tg_ok[within]
                    d2_w = d2_ok[within]
                    order_w = np.lexsort((d2_w, ri_w))
                    prev_row = -1
                    for idx_w in order_w:
                        rj = int(ri_w[idx_w])
                        if rj == prev_row:
                            continue
                        i_act = int(mv_idx[rj])
                        s_cur = uf_find(int(cur_stream[i_act]))
                        tgt = int(tg_w[idx_w])
                        s_tgt = uf_find(int(node_stream[tgt]))
                        if s_tgt != s_cur:
                            uf_parent[s_cur] = s_tgt
                            merge_mask[i_act] = True
                            node_next[cur_node[i_act]] = tgt
                            prev_row = rj

        need_new = moved & (~merge_mask)
        stay = (~moved) & (~term_hit) & (~stall)
        if need_new.any():
            nn_idx = np.where(need_new)[0]
            nn_idx = nn_idx[rng.permutation(nn_idx.size)]
            nc = c[nn_idx]
            _, u_pos, u_inv = np.unique(nc, return_index=True, return_inverse=True)
            ensure_cap(u_pos.size)
            new_ids = np.arange(n_nodes, n_nodes + u_pos.size, dtype=np.int32)
            src = nn_idx[u_pos]
            node_x[new_ids], node_y[new_ids] = apx[src], apy[src]
            node_px[new_ids], node_py[new_ids] = old_x[src], old_y[src]
            node_hx[new_ids], node_hy[new_ids] = hx[src], hy[src]
            node_edge[new_ids] = out[src]
            node_sink[new_ids] = snk[src]
            node_stream[new_ids] = cur_stream[src]
            n_nodes += u_pos.size

            u_cells = nc[u_pos]
            empty0 = subgrid_slots[u_cells, 0] < 0
            subgrid_slots[u_cells[empty0], 0] = new_ids[empty0]
            empty1 = (~empty0) & (subgrid_slots[u_cells, 1] < 0)
            subgrid_slots[u_cells[empty1], 1] = new_ids[empty1]

            winner_idx = src[u_inv]
            winner_nid = new_ids[u_inv]
            non_winner = np.arange(nn_idx.size) != u_pos[u_inv]
            if non_winner.any():
                nw_i = nn_idx[non_winner]
                wn_i = winner_idx[non_winner]
                sim_d2 = _seg_seg_dist_sq(
                    old_x[nw_i],
                    old_y[nw_i],
                    apx[nw_i],
                    apy[nw_i],
                    old_x[wn_i],
                    old_y[wn_i],
                    apx[wn_i],
                    apy[wn_i],
                )
                sim_dot = hx[nw_i] * hx[wn_i] + hy[nw_i] * hy[wn_i]
                sim_ok = (sim_d2 <= r_merge_sq) & (sim_dot > dot_thresh)
            else:
                sim_ok = np.empty(0, dtype=bool)

            node_next[cur_node[src]] = new_ids
            keep_extra = np.empty(0, dtype=np.int64)
            keep_extra_nodes = np.empty(0, dtype=np.int32)
            if non_winner.any():
                nw_pos = np.where(non_winner)[0]
                for k_m in np.flatnonzero(sim_ok):
                    pos_m = nw_pos[k_m]
                    act_m = nn_idx[pos_m]
                    tgt_m = int(winner_nid[pos_m])
                    s_a = uf_find(int(cur_stream[act_m]))
                    s_b = uf_find(int(node_stream[tgt_m]))
                    if s_a != s_b:
                        uf_parent[s_a] = s_b
                        node_next[cur_node[act_m]] = tgt_m
                    else:
                        sim_ok[k_m] = False

                nw_sep = nw_pos[~sim_ok]
                if nw_sep.size > 0:
                    ensure_cap(nw_sep.size)
                    sep_ids = np.arange(n_nodes, n_nodes + nw_sep.size, dtype=np.int32)
                    sep_act = nn_idx[nw_sep]
                    node_x[sep_ids], node_y[sep_ids] = apx[sep_act], apy[sep_act]
                    node_px[sep_ids], node_py[sep_ids] = old_x[sep_act], old_y[sep_act]
                    node_hx[sep_ids], node_hy[sep_ids] = hx[sep_act], hy[sep_act]
                    node_edge[sep_ids] = out[sep_act]
                    node_sink[sep_ids] = snk[sep_act]
                    node_stream[sep_ids] = cur_stream[sep_act]
                    n_nodes += nw_sep.size
                    node_next[cur_node[sep_act]] = sep_ids
                    k_sep = ~term_hit[sep_act]
                    keep_extra = sep_act[k_sep]
                    keep_extra_nodes = sep_ids[k_sep]

            keep_mask = ~term_hit[src]
            keep_new = src[keep_mask]
            keep_new_nodes = new_ids[keep_mask]
            if keep_extra.size > 0:
                keep_new = np.concatenate([keep_new, keep_extra])
                keep_new_nodes = np.concatenate([keep_new_nodes, keep_extra_nodes])
        else:
            keep_new = np.empty(0, dtype=np.int64)
            keep_new_nodes = np.empty(0, dtype=np.int32)

        if (term_hit & (~moved)).any():
            tm = term_hit & (~moved)
            node_edge[cur_node[tm]] = out[tm]
            node_sink[cur_node[tm]] = snk[tm]

        stay_idx = np.where(stay)[0]
        next_idx = np.concatenate([stay_idx, keep_new])
        cur_node = np.concatenate([cur_node[stay_idx], keep_new_nodes])
        cur_stream = cur_stream[next_idx]
        apx, apy, alast = apx[next_idx], apy[next_idx], c[next_idx]
        hist = hist[next_idx]
        hist_ptr = hist_ptr[next_idx]
        stay_count = np.concatenate(
            [stay_count[stay_idx] + 1, np.zeros(keep_new.size, dtype=np.int32)]
        )
        if keep_new.size > 0:
            m_tail = np.arange(stay_idx.size, next_idx.size)
            hist[m_tail, hist_ptr[m_tail] % 8] = alast[m_tail]
            hist_ptr[m_tail] += 1

    node_x, node_y = node_x[:n_nodes], node_y[:n_nodes]
    node_next, node_w = node_next[:n_nodes], node_w[:n_nodes]
    node_edge, node_sink = node_edge[:n_nodes], node_sink[:n_nodes]

    node_r = np.clip(np.rint(node_y).astype(int), 0, H - 1)
    node_c = np.clip(np.rint(node_x).astype(int), 0, W - 1)
    node_sp_id = spill_mask_id[node_r, node_c]

    head = np.full(n_nodes, -1, dtype=np.int32)
    nxt_sib = np.full(n_nodes, -1, dtype=np.int32)
    term_nodes = []
    for u in range(n_nodes):
        v = int(node_next[u])
        if v >= 0:
            nxt_sib[u] = head[v]
            head[v] = u
        else:
            term_nodes.append(u)

    is_final_exit = np.zeros(n_nodes, dtype=bool)
    count_below = np.zeros(len(tree["nodes"]), dtype=np.int32)
    dfs_stack = [(t_u, 0) for t_u in term_nodes]
    while dfs_stack:
        u, phase = dfs_stack.pop()
        sp_u = int(node_sp_id[u])
        if phase == 0:
            if sp_u >= 0:
                if count_below[sp_u] == 0:
                    is_final_exit[u] = True
                count_below[sp_u] += 1
            dfs_stack.append((u, 1))
            c_idx = int(head[u])
            while c_idx >= 0:
                dfs_stack.append((c_idx, 0))
                c_idx = int(nxt_sib[c_idx])
        else:
            if sp_u >= 0:
                count_below[sp_u] -= 1

    indeg = np.zeros(n_nodes, np.int32)
    ve = node_next >= 0
    np.add.at(indeg, node_next[ve], 1)
    q = deque(np.where(indeg == 0)[0].tolist())
    Q = node_w.copy()
    Q_evap_dag = 0.0
    vis = 0
    while q:
        u = q.popleft()
        vis += 1
        v = int(node_next[u])
        q_pass = Q[u]
        if is_final_exit[u]:
            alpha_u = spill_node_alpha[int(node_sp_id[u])]
            q_loss = q_pass * (1.0 - alpha_u)
            q_pass = q_pass * alpha_u
            Q_evap_dag += q_loss
        if v >= 0:
            Q[v] += q_pass
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    term = node_next < 0
    nx = np.where(term, np.arange(n_nodes, dtype=np.int32), node_next)
    for _ in range(20):
        nx = nx[nx]
    reaches_term = term[nx]
    reaches_edge = reaches_term & node_edge[nx]
    reaches_sink = reaches_term & (node_sink[nx] >= 0)

    d_end = nx[droplet_root]
    d_fate = np.full(N, FATE_STALL, dtype=np.int8)
    d_fate[node_edge[d_end]] = FATE_OUTLET
    snk_d = node_sink[d_end]
    for nid in np.unique(snk_d[snk_d >= 0]):
        st = eq["node_state"][int(nid)]
        code = FATE_PLAYA_DRY if (st is not None and st["active_mode"] == "dry") else FATE_LAKE_EQ
        d_fate[snk_d == nid] = code

    q_out_dag = float(Q[term & node_edge].sum())
    q_sink_dag = float(Q[term & (node_sink >= 0)].sum())

    return dict(
        n_nodes=n_nodes,
        cycle_frac=1.0 - vis / max(n_nodes, 1),
        Q=Q,
        node_x=node_x,
        node_y=node_y,
        node_next=node_next,
        node_edge=node_edge,
        node_sink=node_sink,
        droplet_root=droplet_root,
        droplet_fate=d_fate,
        droplet_end=d_end,
        reaches_edge=reaches_edge,
        reaches_sink=reaches_sink,
        Q_outlet_dag=q_out_dag,
        Q_sink_dag=q_sink_dag,
        Q_evap_spill_dag=Q_evap_dag,
        z_eff=z_eff,
        sink_basin=sink_basin,
        spill_mask_id=spill_mask_id,
        spill_node_alpha=spill_node_alpha,
        vx=vx,
        vy=vy,
        d8x=d8x,
        d8y=d8y,
    )


def extract_dag(
    z,
    sea_level=None,
    k=2.5,
    rain=1.0,
    S=4,
    dot_thresh=0.7,
    step=0.15,
    r_merge=None,
    maxsteps=20000,
    breach=False,
    breach_kwargs=None,
    detect_flat_lakes=True,
    min_flat_lake_cells=25,
    seed=0,
    outlet_mask=None,
):
    """End-to-end convenience wrapper for depression tree, aridity equilibrium, and S=4 DAG extraction."""
    if outlet_mask is None and sea_level is not None:
        outlet_mask = z <= sea_level
    z_work = z
    breach_info = None
    if breach:
        bkw = dict(breach_kwargs) if breach_kwargs is not None else {}
        z_work, breach_info = breach_thin_saddles(z, outlet_mask=outlet_mask, return_info=True, **bkw)
    tree = build_depression_tree(
        z_work,
        outlet_mask=outlet_mask,
        detect_flat_lakes=detect_flat_lakes,
        min_flat_lake_cells=min_flat_lake_cells,
    )
    routing = compute_hillslope_and_spill_links(z_work, tree, seed=seed, outlet_mask=outlet_mask)
    eq = solve_aridity_equilibrium(tree, routing, k=k, rain=rain)
    dag = build_death_attenuated_dag(
        z_work,
        tree,
        eq,
        S=S,
        dot_thresh=dot_thresh,
        step=step,
        r_merge=r_merge,
        maxsteps=maxsteps,
        seed=seed,
        outlet_mask=outlet_mask,
    )
    return dict(z=z_work, tree=tree, routing=routing, eq=eq, dag=dag, breach_info=breach_info)


def build_hydrology_snapshot(z, sea_level=None, k=2.5, c_brune=1.0, seed=0, dag_S=2):
    """Build full coupled depression-tree, aridity equilibrium, and S=dag_S merged DAG Q_grid snapshot."""
    H, W = z.shape
    outlet_mask = (z <= sea_level) if sea_level is not None else None
    tree = build_depression_tree(z, outlet_mask=outlet_mask)
    routing = compute_hillslope_and_spill_links(z, tree, seed=seed, outlet_mask=outlet_mask)
    eq = solve_aridity_equilibrium(tree, routing, k=k, rain=1.0)
    dag = build_death_attenuated_dag(
        z, tree, eq, S=dag_S, dot_thresh=0.7, step=0.25, maxsteps=12000, seed=seed, outlet_mask=outlet_mask
    )
    z_eff = dag["z_eff"]
    sink_basin = dag["sink_basin"]
    spill_mask_id = dag["spill_mask_id"]
    spill_node_alpha = dag["spill_node_alpha"]
    vx_eff, vy_eff = dag["vx"], dag["vy"]
    d8x_eff, d8y_eff = dag["d8x"], dag["d8y"]

    Q_grid = np.zeros((H, W), dtype=np.float64)
    nr = np.clip(np.rint(dag["node_y"]).astype(np.int64), 0, H - 1)
    nc = np.clip(np.rint(dag["node_x"]).astype(np.int64), 0, W - 1)
    np.maximum.at(Q_grid, (nr, nc), dag["Q"])
    if outlet_mask is not None:
        Q_grid[~outlet_mask] = np.maximum(Q_grid[~outlet_mask], 1.0)
    else:
        Q_grid = np.maximum(Q_grid, 1.0)

    nodes = tree["nodes"]
    n_nodes = len(nodes)
    basin_h_eq = np.zeros(n_nodes, dtype=np.float64)
    basin_h_spill = np.zeros(n_nodes, dtype=np.float64)
    basin_eta_trap = np.zeros(n_nodes, dtype=np.float64)
    basin_alpha = np.ones(n_nodes, dtype=np.float64)
    basin_spill_xy = np.zeros((n_nodes, 2), dtype=np.float64)
    basin_pixels = [None] * n_nodes

    for nid in range(n_nodes):
        st = eq["node_state"][nid]
        if st is None:
            continue
        node = nodes[nid]
        basin_h_eq[nid] = st["h_eq"]
        basin_h_spill[nid] = node["h_spill"]
        mode = st["active_mode"]
        if mode in ("dry", "eq_lake", "merged_closed", "saddle_borderline"):
            basin_eta_trap[nid] = 1.0
            basin_alpha[nid] = 0.0
            basin_pixels[nid] = _collect_subtree_pixels(nodes, nid)
        elif mode in ("spilling", "merged_spilling", "saddle_spill"):
            q_in = max(st["Q_in"], 1e-12)
            pxs = _collect_subtree_pixels(nodes, nid)
            basin_pixels[nid] = pxs
            v_rem = float(np.maximum(node["h_spill"] - z.ravel()[pxs], 0.0).sum()) if pxs.size else 0.0
            tau = v_rem / q_in
            basin_eta_trap[nid] = 1.0 - 1.0 / (1.0 + c_brune * tau)
            basin_alpha[nid] = st["Q_out"] / q_in
            if node["spill_out_rc"] is not None:
                sr, sc = node["spill_out_rc"]
                basin_spill_xy[nid] = (float(sc), float(sr))
            elif node["spill_rc"] is not None:
                sr, sc = node["spill_rc"]
                basin_spill_xy[nid] = (float(sc), float(sr))

    return dict(
        outlet_mask=outlet_mask,
        tree=tree,
        routing=routing,
        eq=eq,
        z_eff=z_eff,
        sink_basin=sink_basin,
        spill_mask_id=spill_mask_id,
        spill_node_alpha=spill_node_alpha,
        Q_grid=Q_grid,
        vx_eff=vx_eff,
        vy_eff=vy_eff,
        d8x_eff=d8x_eff,
        d8y_eff=d8y_eff,
        basin_h_eq=basin_h_eq,
        basin_h_spill=basin_h_spill,
        basin_eta_trap=basin_eta_trap,
        basin_alpha=basin_alpha,
        basin_spill_xy=basin_spill_xy,
        basin_pixels=basin_pixels,
    )


# ---------------------------------------------------------------------------
# 4. Hybrid McDonald Momentum- & Lake-Coupled Particle Eroder
# ---------------------------------------------------------------------------


def _splat_bilinear(arr, x, y, val, mask=None):
    """Add ``val`` to 2D ``arr`` using exact bilinear 2x2 weights; returns (total_applied, per_particle_applied)."""
    H, W = arr.shape
    x0 = np.clip(np.floor(x).astype(np.int64), 0, W - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, H - 2)
    fx = np.clip(x - x0, 0.0, 1.0)
    fy = np.clip(y - y0, 0.0, 1.0)
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    if mask is None:
        np.add.at(arr, (y0, x0), val * w00)
        np.add.at(arr, (y0, x0 + 1), val * w10)
        np.add.at(arr, (y0 + 1, x0), val * w01)
        np.add.at(arr, (y0 + 1, x0 + 1), val * w11)
        return float(val.sum()), val

    m00 = mask[y0, x0]
    m10 = mask[y0, x0 + 1]
    m01 = mask[y0 + 1, x0]
    m11 = mask[y0 + 1, x0 + 1]
    wsum = np.where(m00, w00, 0.0) + np.where(m10, w10, 0.0) + np.where(m01, w01, 0.0) + np.where(m11, w11, 0.0)
    ok_p = wsum > 1e-12
    inv = np.where(ok_p, 1.0 / np.maximum(wsum, 1e-12), 0.0)
    scale = val * inv
    applied = np.where(ok_p, val, 0.0)
    if m00.any():
        u = m00 & ok_p
        if u.any():
            np.add.at(arr, (y0[u], x0[u]), scale[u] * w00[u])
    if m10.any():
        u = m10 & ok_p
        if u.any():
            np.add.at(arr, (y0[u], x0[u] + 1), scale[u] * w10[u])
    if m01.any():
        u = m01 & ok_p
        if u.any():
            np.add.at(arr, (y0[u] + 1, x0[u]), scale[u] * w01[u])
    if m11.any():
        u = m11 & ok_p
        if u.any():
            np.add.at(arr, (y0[u] + 1, x0[u] + 1), scale[u] * w11[u])
    return float(applied.sum()), applied


def _deposit_lake_pool(z, hydro, basin_sed_pool, delta_deposits, return_details=False):
    """Deposit trapped lake sediment horizontally from basin floor up (capped at h_spill)."""
    z_flat = z.ravel()
    total_deposited = 0.0
    total_overflow = 0.0
    overflow_by_nid = {}
    full_nids = set()

    pool = dict(basin_sed_pool)
    for (nid, _r_e, _c_e), amt in delta_deposits.items():
        if amt > 0.0:
            pool[nid] = pool.get(nid, 0.0) + amt

    for nid, vol in pool.items():
        if vol <= 0.0:
            continue
        pxs = hydro["basin_pixels"][nid]
        if pxs is None or pxs.size == 0:
            total_overflow += vol
            overflow_by_nid[nid] = overflow_by_nid.get(nid, 0.0) + vol
            full_nids.add(nid)
            continue
        h_sp = hydro["basin_h_spill"][nid]
        vals = z_flat[pxs]
        cap = float(np.maximum(h_sp - vals, 0.0).sum())
        if cap <= 1e-14:
            total_overflow += vol
            overflow_by_nid[nid] = overflow_by_nid.get(nid, 0.0) + vol
            full_nids.add(nid)
            continue
        dep = min(vol, cap)
        if dep >= cap - 1e-14:
            new_vals = np.maximum(vals, h_sp)
            actual_dep = float((new_vals - vals).sum())
            z_flat[pxs] = new_vals
            full_nids.add(nid)
        else:
            svals = np.sort(vals)
            uz, counts = np.unique(svals, return_counts=True)
            cum = np.cumsum(counts).astype(np.float64)
            keep = uz < h_sp
            hs = uz[keep]
            A = cum[keep]
            if hs.size == 0:
                total_overflow += vol
                overflow_by_nid[nid] = overflow_by_nid.get(nid, 0.0) + vol
                full_nids.add(nid)
                continue
            hs = np.append(hs, h_sp)
            A = np.append(A, A[-1])
            V_tab = np.concatenate([[0.0], np.cumsum(A[:-1] * np.diff(hs))])
            z_bed = float(np.interp(dep, V_tab, hs))
            new_vals = np.maximum(vals, np.minimum(z_bed, h_sp))
            actual_dep = float((new_vals - vals).sum())
            z_flat[pxs] = new_vals
            if actual_dep >= cap - 1e-12:
                full_nids.add(nid)
        total_deposited += actual_dep
        ov = max(vol - dep, 0.0)
        total_overflow += ov
        if ov > 0.0:
            overflow_by_nid[nid] = overflow_by_nid.get(nid, 0.0) + ov

    if return_details:
        return total_deposited, total_overflow, overflow_by_nid, full_nids
    return total_deposited, total_overflow


def ray_stepsize_pixel_center(px, py, hx, hy, max_step=np.sqrt(2.0)):
    """Cell-wall midpoint ray-stepper for pixel-center coordinates [k-0.5, k+0.5)."""
    wx = np.where(hx >= 0.0, np.floor(px + 0.5) + 0.5, np.ceil(px - 0.5) - 0.5)
    wy = np.where(hy >= 0.0, np.floor(py + 0.5) + 0.5, np.ceil(py - 0.5) - 0.5)

    eps = 1e-12
    tx = np.where(np.abs(hx) > eps, (wx - px) / np.where(np.abs(hx) > eps, hx, 1.0), max_step)
    ty = np.where(np.abs(hy) > eps, (wy - py) / np.where(np.abs(hy) > eps, hy, 1.0), max_step)

    tx = np.clip(tx, 1e-6, max_step)
    ty = np.clip(ty, 1e-6, max_step)
    return 0.5 * (tx + ty)


def upwind_downhill_grad(z, cell_spacing, outlet_mask=None):
    """Per-cell steepest downhill upwind gradient (Paper section 6 / erosion_map.cu __glocal)."""
    H, W = z.shape
    inv_dx = 1.0 / float(cell_spacing)

    gxn = np.zeros((H, W), dtype=np.float64)
    gxp = np.zeros((H, W), dtype=np.float64)
    gyn = np.zeros((H, W), dtype=np.float64)
    gyp = np.zeros((H, W), dtype=np.float64)

    gxn[:, 1:] = np.maximum((z[:, 1:] - z[:, :-1]) * inv_dx, 0.0)
    gxp[:, :-1] = np.minimum((z[:, 1:] - z[:, :-1]) * inv_dx, 0.0)
    gyn[1:, :] = np.maximum((z[1:, :] - z[:-1, :]) * inv_dx, 0.0)
    gyp[:-1, :] = np.minimum((z[1:, :] - z[:-1, :]) * inv_dx, 0.0)

    gx = np.where(np.abs(gxn) >= np.abs(gxp), gxn, gxp)
    gy = np.where(np.abs(gyn) >= np.abs(gyp), gyn, gyp)
    if outlet_mask is not None:
        gx[outlet_mask] = 0.0
        gy[outlet_mask] = 0.0
    return gx, gy


def _stratified_spawn_indices(n_land, n_samples, stratified, rng):
    """Select ``n_samples`` land indices with spatial stratification when requested."""
    if n_samples == n_land and stratified:
        return np.arange(n_land, dtype=np.int64)
    if stratified:
        if n_samples < n_land:
            stride = n_land / float(n_samples)
            offsets = rng.uniform(0.0, stride, size=n_samples)
            return np.clip(
                np.floor(np.arange(n_samples) * stride + offsets).astype(np.int64),
                0,
                n_land - 1,
            )
        reps = n_samples // n_land
        rem = n_samples - reps * n_land
        extra = rng.choice(n_land, size=rem, replace=False) if rem > 0 else np.empty(0, dtype=np.int64)
        return np.concatenate([np.tile(np.arange(n_land, dtype=np.int64), reps), extra])
    return rng.integers(0, n_land, size=n_samples, dtype=np.int64)


def solve_quasi_static_transport(
    vx_flow,
    vy_flow,
    source,
    decay,
    hydro,
    cell_spacing=1.0,
    sample_ratio=0.5,
    stratified=True,
    apply_lake_atten=True,
    v_floor=1e-4,
    maxsteps=None,
    seed=0,
    z=None,
):
    """Solve steady-state ``nabla . (phi v) = S - R phi`` via ray-stepped Monte Carlo."""
    H, W = vx_flow.shape
    is_vec = source.ndim == 3
    K = source.shape[2] if is_vec else 1
    src = source if is_vec else source[..., None]

    outlet_mask = hydro["outlet_mask"]
    sink_basin = hydro["sink_basin"]
    spill_mask_id = hydro["spill_mask_id"]
    spill_node_alpha = hydro["spill_node_alpha"]
    basin_h_spill = hydro["basin_h_spill"]
    basin_spill_xy = hydro["basin_spill_xy"]
    vx_mfd, vy_mfd = hydro["vx_eff"], hydro["vy_eff"]
    d8x, d8y = hydro["d8x_eff"], hydro["d8y_eff"]

    has_wet_spill = (z is not None) and (basin_h_spill.size > 0)
    if has_wet_spill:
        wet_spill = (spill_mask_id >= 0) & (z <= basin_h_spill[np.maximum(spill_mask_id, 0)] + 1e-6)
    else:
        wet_spill = None

    if maxsteps is None:
        maxsteps = 2 * (H + W)

    dx_m = float(cell_spacing)
    A = dx_m * dx_m

    vmag_grid = np.hypot(vx_flow, vy_flow)
    use_mfd_grid = vmag_grid < v_floor
    hx_grid = np.where(use_mfd_grid, vx_mfd, vx_flow / np.maximum(vmag_grid, 1e-12))
    hy_grid = np.where(use_mfd_grid, vy_mfd, vy_flow / np.maximum(vmag_grid, 1e-12))
    hm_grid = np.hypot(hx_grid, hy_grid)
    hx_grid = np.where(hm_grid > 1e-9, hx_grid / np.maximum(hm_grid, 1e-12), d8x)
    hy_grid = np.where(hm_grid > 1e-9, hy_grid / np.maximum(hm_grid, 1e-12), d8y)

    v_eff_grid = np.maximum(vmag_grid, v_floor)
    norm_grid = v_eff_grid * np.maximum(np.abs(hx_grid) + np.abs(hy_grid), 1.0) * dx_m

    u_grid = np.maximum(decay, 0.0) * dx_m / v_eff_grid
    self_att = np.where(u_grid > 1e-6, -np.expm1(-u_grid) / np.maximum(u_grid, 1e-12), 1.0 - 0.5 * u_grid)

    flux_flat = np.zeros((H * W, K), dtype=np.float64)

    if outlet_mask is not None:
        rr, cc = np.nonzero(~outlet_mask)
    else:
        rr, cc = np.mgrid[0:H, 0:W]
        rr, cc = rr.ravel(), cc.ravel()
    n_land = rr.size
    if n_land == 0:
        out = flux_flat.reshape(H, W, K)
        return out if is_vec else out[..., 0]

    land_flat = rr * W + cc
    flux_flat[land_flat] = src[rr, cc] * (A * self_att[rr, cc, None])

    rng = np.random.default_rng(seed)
    n_samples = max(1, int(round(n_land * sample_ratio)))
    idx_s = _stratified_spawn_indices(n_land, n_samples, stratified, rng)

    px = np.clip(cc[idx_s].astype(np.float64) + rng.uniform(-0.5, 0.5, n_samples), 0.0, W - 1.0)
    py = np.clip(rr[idx_s].astype(np.float64) + rng.uniform(-0.5, 0.5, n_samples), 0.0, H - 1.0)

    r0 = np.clip(np.floor(py + 0.5).astype(np.int64), 0, H - 1)
    c0 = np.clip(np.floor(px + 0.5).astype(np.int64), 0, W - 1)
    c_cur = r0 * W + c0

    sample_weight = A * float(n_land) / float(n_samples)
    S_vec = src[r0, c0] * sample_weight
    att = np.ones(n_samples, dtype=np.float64)

    nonzero_s = np.linalg.norm(S_vec, axis=1) > 1e-15
    if not nonzero_s.any():
        phi = flux_flat / np.maximum(norm_grid.reshape(-1, 1), 1e-12)
        out = phi.reshape(H, W, K)
        return out if is_vec else out[..., 0]

    px, py = px[nonzero_s], py[nonzero_s]
    S_vec, att = S_vec[nonzero_s], att[nonzero_s]
    c_cur, r0, c0 = c_cur[nonzero_s], r0[nonzero_s], c0[nonzero_s]
    n_act = px.size

    last_cell = c_cur.copy()
    last_sp = np.full(n_act, -1, dtype=np.int32) if has_wet_spill else spill_mask_id[r0, c0].copy()
    can_acc = np.zeros(n_act, dtype=bool)
    cell_att_int = np.zeros(n_act, dtype=np.float64)
    cell_dt_sum = np.zeros(n_act, dtype=np.float64)

    K_CELL_HIST = 32
    cell_hist = np.full((n_act, K_CELL_HIST), -1, dtype=np.int64)
    cell_hist[:, 0] = c_cur
    cell_hist_ptr = np.ones(n_act, dtype=np.int32)

    S_sub = 4
    SH, SW = H * S_sub, W * S_sub

    hist = np.full((n_act, 8), -1, dtype=np.int64)
    hist[:, 0] = _subcell_index(px, py, S_sub, SH, SW)
    hist_ptr = np.ones(n_act, dtype=np.int32)
    ids = np.arange(n_act, dtype=np.int64)

    def _filter_active(k):
        nonlocal ids, px, py, S_vec, att, last_cell, last_sp, can_acc
        nonlocal cell_att_int, cell_dt_sum, hist, hist_ptr, cell_hist, cell_hist_ptr
        ids = ids[k]
        px = px[k]
        py = py[k]
        S_vec = S_vec[k]
        att = att[k]
        last_cell = last_cell[k]
        last_sp = last_sp[k]
        can_acc = can_acc[k]
        cell_att_int = cell_att_int[k]
        cell_dt_sum = cell_dt_sum[k]
        hist = hist[k]
        hist_ptr = hist_ptr[k]
        cell_hist = cell_hist[k]
        cell_hist_ptr = cell_hist_ptr[k]

    for _ in range(maxsteps):
        if ids.size == 0:
            break
        ri = np.clip(np.floor(py + 0.5).astype(np.int64), 0, H - 1)
        ci = np.clip(np.floor(px + 0.5).astype(np.int64), 0, W - 1)
        out = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
        if outlet_mask is not None:
            out |= outlet_mask[ri, ci]
        snk = sink_basin[ri, ci] >= 0
        done = out | snk | (att <= 1e-12)
        if done.any():
            k = ~done
            _filter_active(k)
            ri, ci = ri[k], ci[k]
        if ids.size == 0:
            break

        if has_wet_spill:
            sp_cur = spill_mask_id[ri, ci]
            in_sp = wet_spill[ri, ci] & (sp_cur != last_sp)
            if in_sp.any():
                si = np.flatnonzero(in_sp)
                nid_s = sp_cur[si]
                if apply_lake_atten:
                    att[si] *= spill_node_alpha[nid_s]
                px[si] = np.clip(basin_spill_xy[nid_s, 0], 0.0, W - 1.0)
                py[si] = np.clip(basin_spill_xy[nid_s, 1], 0.0, H - 1.0)
                last_sp[si] = nid_s
                rs = np.clip(np.floor(py[si] + 0.5).astype(np.int64), 0, H - 1)
                cs = np.clip(np.floor(px[si] + 0.5).astype(np.int64), 0, W - 1)
                c_sp = rs * W + cs
                last_cell[si] = c_sp
                can_acc[si] = True
                cell_att_int[si] = 0.0
                cell_dt_sum[si] = 0.0
                hist[si] = -1
                hist[si, 0] = _subcell_index(px[si], py[si], S_sub, SH, SW)
                hist_ptr[si] = 1
                cell_hist[si] = -1
                cell_hist[si, 0] = c_sp
                cell_hist_ptr[si] = 1
                done_sp = (rs <= 0) | (rs >= H - 1) | (cs <= 0) | (cs >= W - 1) | (sink_basin[rs, cs] >= 0) | (att[si] <= 1e-12)
                if outlet_mask is not None:
                    done_sp |= outlet_mask[rs, cs]
                if done_sp.any():
                    keep = np.ones(ids.size, dtype=bool)
                    keep[si[done_sp]] = False
                    _filter_active(keep)
                if ids.size == 0:
                    break

        fx = bilin(vx_flow, px, py)
        fy = bilin(vy_flow, px, py)
        fm = np.hypot(fx, fy)
        use_mfd = fm < v_floor
        if use_mfd.any():
            mx = bilin(vx_mfd, px[use_mfd], py[use_mfd])
            my = bilin(vy_mfd, px[use_mfd], py[use_mfd])
            fx[use_mfd] = mx
            fy[use_mfd] = my
            fm = np.hypot(fx, fy)

        stall0 = fm < 1e-9
        hx = np.where(stall0, 0.0, fx / np.where(stall0, 1.0, fm))
        hy = np.where(stall0, 0.0, fy / np.where(stall0, 1.0, fm))

        dt_try = ray_stepsize_pixel_center(px, py, hx, hy)
        sc_try = _subcell_index(px + dt_try * hx, py + dt_try * hy, S_sub, SH, SW)
        need_fb = stall0 | np.any(hist == sc_try[:, None], axis=1)
        if need_fb.any():
            rf = np.clip(np.floor(py[need_fb] + 0.5).astype(np.int64), 0, H - 1)
            cf = np.clip(np.floor(px[need_fb] + 0.5).astype(np.int64), 0, W - 1)
            fx[need_fb] = d8x[rf, cf]
            fy[need_fb] = d8y[rf, cf]
            fm = np.hypot(fx, fy)
            dead = fm < 1e-9
            if dead.any():
                k = ~dead
                _filter_active(k)
                need_fb = need_fb[k]
                fx, fy, fm = fx[k], fy[k], fm[k]
                if ids.size == 0:
                    break
            hx = fx / fm
            hy = fy / fm
            dt_try = ray_stepsize_pixel_center(px, py, hx, hy)

        v_loc = np.maximum(bilin(vmag_grid, px, py), v_floor)
        r_loc = np.maximum(bilin(decay, px, py), 0.0)
        dL = dt_try * dx_m
        u_step = (dL / v_loc) * r_loc
        avg_fac = np.where(u_step > 1e-6, -np.expm1(-u_step) / np.maximum(u_step, 1e-12), 1.0 - 0.5 * u_step)
        cell_att_int += (att * avg_fac) * dt_try
        cell_dt_sum += dt_try
        att *= np.exp(-u_step)

        px = np.clip(px + dt_try * hx, 0.0, W - 1.0)
        py = np.clip(py + dt_try * hy, 0.0, H - 1.0)

        sc_new = _subcell_index(px, py, S_sub, SH, SW)
        sc_moved = sc_new != hist[np.arange(ids.size), (hist_ptr - 1) % 8]
        if sc_moved.any():
            mi = np.flatnonzero(sc_moved)
            hist[mi, hist_ptr[mi] % 8] = sc_new[mi]
            hist_ptr[mi] += 1

        rn = np.clip(np.floor(py + 0.5).astype(np.int64), 0, H - 1)
        cn = np.clip(np.floor(px + 0.5).astype(np.int64), 0, W - 1)
        c_new = rn * W + cn
        entered = c_new != last_cell

        if entered.any():
            ent_idx = np.flatnonzero(entered)
            acc_mask = can_acc[ent_idx] & (cell_dt_sum[ent_idx] > 0.0)
            if acc_mask.any():
                ai = ent_idx[acc_mask]
                att_cell = cell_att_int[ai] / cell_dt_sum[ai]
                contrib = S_vec[ai] * att_cell[:, None]
                for kk in range(K):
                    np.add.at(flux_flat[:, kk], last_cell[ai], contrib[:, kk])

            c_ent = c_new[ent_idx]
            revisited = np.any(cell_hist[ent_idx] == c_ent[:, None], axis=1)
            fresh_mask = ~revisited
            if fresh_mask.any():
                fi = ent_idx[fresh_mask]
                if (not has_wet_spill) and apply_lake_atten:
                    sp_new = spill_mask_id[rn[fi], cn[fi]]
                    sp_old = last_sp[fi]
                    exited_lake = (sp_old >= 0) & (sp_new != sp_old)
                    if exited_lake.any():
                        att[fi[exited_lake]] *= spill_node_alpha[sp_old[exited_lake]]
                    last_sp[fi] = sp_new

                last_cell[fi] = c_new[fi]
                can_acc[fi] = True
                cell_att_int[fi] = 0.0
                cell_dt_sum[fi] = 0.0
                cell_hist[fi, cell_hist_ptr[fi] % K_CELL_HIST] = c_new[fi]
                cell_hist_ptr[fi] += 1

            if revisited.any():
                ri_loop = ent_idx[revisited]
                kill_loop = need_fb[ri_loop]
                if kill_loop.any():
                    att[ri_loop[kill_loop]] = 0.0
                keep_loop = ri_loop[~kill_loop]
                if keep_loop.any():
                    last_cell[keep_loop] = c_new[keep_loop]
                    if not has_wet_spill:
                        last_sp[keep_loop] = spill_mask_id[rn[keep_loop], cn[keep_loop]]
                    can_acc[keep_loop] = False
                    cell_att_int[keep_loop] = 0.0
                    cell_dt_sum[keep_loop] = 0.0

    phi = flux_flat / np.maximum(norm_grid.reshape(-1, 1), 1e-12)
    out = phi.reshape(H, W, K)
    return out if is_vec else out[..., 0]


def update_hydrodynamics_step(
    z,
    hydro,
    v_f,
    h_f,
    cell_spacing=1.0,
    rain_phys=1e-3,
    evap_rate=0.0,
    gravity=9.81,
    friction_factor=0.06,
    viscosity=0.001,
    rho_w=1000.0,
    ema_beta=0.2,
    sample_ratio=0.5,
    seed=0,
    return_q=False,
):
    """Advance quasi-static momentum ``v_f`` and water depth ``h_f`` by one McDonald step."""
    H, W = z.shape
    dx_m = float(cell_spacing)
    nu = float(viscosity) / float(rho_w)
    gx, gy = upwind_downhill_grad(hydro["z_eff"], dx_m, outlet_mask=hydro["outlet_mask"])
    slope_mag = np.hypot(gx, gy)

    vmag = np.hypot(v_f[..., 0], v_f[..., 1])
    if (vmag < 1e-6).all():
        h0 = np.maximum(h_f, 1e-2)
        spd0 = np.sqrt(8.0 * gravity * h0 * np.maximum(slope_mag, 1e-4) / max(friction_factor, 1e-4))
        ux0 = np.where(slope_mag > 1e-4, -gx / np.maximum(slope_mag, 1e-12), hydro["vx_eff"])
        uy0 = np.where(slope_mag > 1e-4, -gy / np.maximum(slope_mag, 1e-12), hydro["vy_eff"])
        v_f = np.stack([spd0 * ux0, spd0 * uy0], axis=-1)
        if hydro["outlet_mask"] is not None:
            v_f[hydro["outlet_mask"]] = 0.0
        vmag = np.hypot(v_f[..., 0], v_f[..., 1])

    v_nbr = np.zeros_like(v_f)
    v_nbr[1:, :, :] += v_f[:-1, :, :]
    v_nbr[:-1, :, :] += v_f[1:, :, :]
    v_nbr[:, 1:, :] += v_f[:, :-1, :]
    v_nbr[:, :-1, :] += v_f[:, 1:, :]
    inv_dx2 = 1.0 / (dx_m * dx_m)

    src_v = np.empty_like(v_f)
    src_v[..., 0] = -gravity * gx + nu * inv_dx2 * v_nbr[..., 0]
    src_v[..., 1] = -gravity * gy + nu * inv_dx2 * v_nbr[..., 1]

    h_eff = np.maximum(h_f, 1e-3)
    v_eq_loc = np.sqrt(8.0 * gravity * h_eff * np.maximum(slope_mag, 1e-4) / max(friction_factor, 1e-4))
    v_damp = np.maximum(vmag, 0.5 * v_eq_loc)
    decay_v = (0.125 * friction_factor * v_damp) / h_eff + 4.0 * nu * inv_dx2

    v_new = solve_quasi_static_transport(
        v_f[..., 0],
        v_f[..., 1],
        src_v,
        decay_v,
        hydro,
        cell_spacing=dx_m,
        sample_ratio=sample_ratio,
        stratified=True,
        apply_lake_atten=True,
        v_floor=1e-2,
        seed=seed,
        z=z,
    )
    if hydro["outlet_mask"] is not None:
        v_new[hydro["outlet_mask"]] = 0.0
    v_new_mag = np.hypot(v_new[..., 0], v_new[..., 1])
    v_cap = np.maximum(2.0 * v_eq_loc, 10.0)
    over_cap = v_new_mag > v_cap
    if over_cap.any():
        v_new[over_cap] *= (v_cap[over_cap] / np.maximum(v_new_mag[over_cap], 1e-12))[..., None]
    v_f_next = ema_beta * v_new + (1.0 - ema_beta) * v_f

    src_w = np.full((H, W), float(rain_phys), dtype=np.float64)
    if hydro["outlet_mask"] is not None:
        src_w[hydro["outlet_mask"]] = 0.0
    decay_w = np.full((H, W), float(evap_rate), dtype=np.float64)

    v_floor_h = 0.1
    h_new = solve_quasi_static_transport(
        v_f_next[..., 0],
        v_f_next[..., 1],
        src_w,
        decay_w,
        hydro,
        cell_spacing=dx_m,
        sample_ratio=sample_ratio,
        stratified=True,
        apply_lake_atten=True,
        v_floor=v_floor_h,
        seed=seed + 1000,
        z=z,
    )
    if hydro["outlet_mask"] is not None:
        h_new[hydro["outlet_mask"]] = 0.0
    h_f_next = ema_beta * h_new + (1.0 - ema_beta) * h_f
    if return_q:
        v_eff_h = np.maximum(np.hypot(v_f_next[..., 0], v_f_next[..., 1]), v_floor_h)
        q_new = h_new * v_eff_h
        return v_f_next, h_f_next, q_new
    return v_f_next, h_f_next


def run_hybrid_eroder(
    z0,
    cell_spacing=1.0,
    sea_level=None,
    k=2.5,
    c_brune=1.0,
    n_epochs=5,
    batches_per_epoch=8,
    batch_size=2500,
    max_particle_steps=None,
    rain_phys=1e-3,
    friction_factor=0.06,
    viscosity=0.001,
    rho_w=1000.0,
    gravity=9.81,
    ema_beta=0.25,
    hydro_sample_ratio=0.5,
    K_cap=0.03,
    m_q=0.35,
    m_er=-0.5,
    shear_weight=0.25,
    min_slope=0.005,
    erode_rate=0.25,
    dep_rate=0.15,
    max_erode_step=0.04,
    seed=42,
    verbose=True,
):
    """Run hybrid McDonald momentum-coupled + lake-coupled particle eroder (exact mass closure)."""
    t_start = time.time()
    z = np.array(z0, dtype=np.float64, copy=True)
    H, W = z.shape
    rng = np.random.default_rng(seed)
    baselevel = (
        float(sea_level)
        if sea_level is not None
        else float(np.min(np.r_[z[0, :], z[-1, :], z[:, 0], z[:, -1]]))
    )
    if max_particle_steps is None:
        max_particle_steps = 2 * (H + W)

    dx_m = float(cell_spacing)
    v_f = np.zeros((H, W, 2), dtype=np.float64)
    h_f = np.full((H, W), 1e-2, dtype=np.float64)
    q_f = None

    total_eroded = 0.0
    total_hill_dep = 0.0
    total_lake_dep = 0.0
    total_coast_dep = 0.0
    total_sed_exited = 0.0
    total_sed_unplaced = 0.0
    history = []

    for epoch in range(n_epochs):
        t_ep = time.time()
        hydro = build_hydrology_snapshot(z, sea_level=sea_level, k=k, c_brune=c_brune, seed=seed + epoch)
        outlet_mask = hydro["outlet_mask"]
        sink_basin = hydro["sink_basin"]
        spill_mask_id = hydro["spill_mask_id"]
        vx_eff, vy_eff = hydro["vx_eff"], hydro["vy_eff"]
        d8x_eff, d8y_eff = hydro["d8x_eff"], hydro["d8y_eff"]

        land_mask = ~outlet_mask if outlet_mask is not None else np.ones((H, W), dtype=bool)
        erodible_mask = land_mask.copy()
        erodible_mask[0, :] = erodible_mask[-1, :] = False
        erodible_mask[:, 0] = erodible_mask[:, -1] = False
        land_rc = np.argwhere(erodible_mask)
        if land_rc.shape[0] == 0:
            break

        def _compute_erosion_fields(tau_ref_in=None):
            vmag_l = np.hypot(v_f[..., 0], v_f[..., 1])
            q_mom_l = np.maximum(q_f / max(rain_phys * dx_m, 1e-12), 1.0)
            q_eff_l = maximum_filter(q_mom_l, size=3)
            if outlet_mask is not None:
                q_eff_l[outlet_mask] = q_mom_l[outlet_mask]
            q_pow_l = np.power(q_eff_l, m_q)
            q_er_l = np.power(q_eff_l, m_er)
            tau_f_l = 0.125 * friction_factor * rho_w * (vmag_l ** 2)
            t_ref = max(float(np.percentile(tau_f_l[erodible_mask], 75)), 1e-6) if tau_ref_in is None else tau_ref_in
            tau_sc_l = np.clip(np.sqrt(np.maximum(tau_f_l / t_ref, 0.0)), 0.25, 4.0)
            return q_pow_l, q_er_l, tau_sc_l, t_ref

        n_warmup = 2 if epoch == 0 else 1
        for w_i in range(n_warmup):
            beta_w = 0.5 if (epoch == 0 and w_i == 0) else ema_beta
            v_f, h_f, q_new = update_hydrodynamics_step(
                z,
                hydro,
                v_f,
                h_f,
                cell_spacing=dx_m,
                rain_phys=rain_phys,
                evap_rate=0.0,
                gravity=gravity,
                friction_factor=friction_factor,
                viscosity=viscosity,
                rho_w=rho_w,
                ema_beta=beta_w,
                sample_ratio=hydro_sample_ratio,
                seed=seed + 100 * epoch + 10 * w_i,
                return_q=True,
            )
            q_f = q_new.copy() if q_f is None else (beta_w * q_new + (1.0 - beta_w) * q_f)

        Q_pow, Q_er, tau_scale, tau_ref = _compute_erosion_fields()

        ep_erode = 0.0
        ep_dep_hill = 0.0
        ep_dep_lake = 0.0
        ep_dep_coast = 0.0
        ep_exit_sed = 0.0
        ep_unplaced = 0.0
        basin_full = np.zeros(hydro["basin_h_spill"].size, dtype=bool)
        need_hydro_refresh = False
        mid_hydro_rebuilds = 0

        def _refresh_hydro(seed_off):
            nonlocal hydro, outlet_mask, sink_basin, spill_mask_id, vx_eff, vy_eff, d8x_eff, d8y_eff
            nonlocal land_mask, erodible_mask, land_rc, basin_full
            hydro = build_hydrology_snapshot(z, sea_level=sea_level, k=k, c_brune=c_brune, seed=seed_off)
            outlet_mask = hydro["outlet_mask"]
            sink_basin = hydro["sink_basin"]
            spill_mask_id = hydro["spill_mask_id"]
            vx_eff, vy_eff = hydro["vx_eff"], hydro["vy_eff"]
            d8x_eff, d8y_eff = hydro["d8x_eff"], hydro["d8y_eff"]
            land_mask = ~outlet_mask if outlet_mask is not None else np.ones((H, W), dtype=bool)
            erodible_mask = land_mask.copy()
            erodible_mask[0, :] = erodible_mask[-1, :] = False
            erodible_mask[:, 0] = erodible_mask[:, -1] = False
            land_rc = np.argwhere(erodible_mask)
            basin_full = np.zeros(hydro["basin_h_spill"].size, dtype=bool)

        for b_idx in range(batches_per_epoch):
            if land_rc.shape[0] == 0:
                break
            if need_hydro_refresh and mid_hydro_rebuilds < 2:
                _refresh_hydro(seed + 1000 * epoch + b_idx)
                need_hydro_refresh = False
                mid_hydro_rebuilds += 1
                v_f, h_f, q_new = update_hydrodynamics_step(
                    z,
                    hydro,
                    v_f,
                    h_f,
                    cell_spacing=dx_m,
                    rain_phys=rain_phys,
                    evap_rate=0.0,
                    gravity=gravity,
                    friction_factor=friction_factor,
                    viscosity=viscosity,
                    rho_w=rho_w,
                    ema_beta=ema_beta,
                    sample_ratio=hydro_sample_ratio,
                    seed=seed + 100 * epoch + b_idx,
                    return_q=True,
                )
                q_f = ema_beta * q_new + (1.0 - ema_beta) * q_f
                Q_pow, Q_er, tau_scale, _ = _compute_erosion_fields(tau_ref_in=tau_ref)
            elif b_idx > 0 and (b_idx % 4 == 0):
                need_hydro_refresh = False
                v_f, h_f, q_new = update_hydrodynamics_step(
                    z,
                    hydro,
                    v_f,
                    h_f,
                    cell_spacing=dx_m,
                    rain_phys=rain_phys,
                    evap_rate=0.0,
                    gravity=gravity,
                    friction_factor=friction_factor,
                    viscosity=viscosity,
                    rho_w=rho_w,
                    ema_beta=ema_beta,
                    sample_ratio=hydro_sample_ratio,
                    seed=seed + 100 * epoch + b_idx,
                    return_q=True,
                )
                q_f = ema_beta * q_new + (1.0 - ema_beta) * q_f
                Q_pow, Q_er, tau_scale, _ = _compute_erosion_fields(tau_ref_in=tau_ref)

            pick = _stratified_spawn_indices(land_rc.shape[0], batch_size, True, rng)
            py = np.clip(land_rc[pick, 0].astype(np.float64) + rng.uniform(-0.45, 0.45, batch_size), 0.5, H - 1.5)
            px = np.clip(land_rc[pick, 1].astype(np.float64) + rng.uniform(-0.45, 0.45, batch_size), 0.5, W - 1.5)
            sed = np.zeros(batch_size, dtype=np.float64)
            alive = np.ones(batch_size, dtype=bool)
            last_sp_nid = np.full(batch_size, -1, dtype=np.int32)

            S_sub = 4
            SH, SW = H * S_sub, W * S_sub

            hist = np.full((batch_size, 8), -1, dtype=np.int64)
            hist[:, 0] = _subcell_index(px, py, S_sub, SH, SW)
            hist_ptr = np.ones(batch_size, dtype=np.int32)

            basin_sed_pool = {}
            delta_deposits = {}

            def _is_domain_exit_cell(rr_arr, cc_arr):
                out_m = (rr_arr <= 0) | (rr_arr >= H - 1) | (cc_arr <= 0) | (cc_arr >= W - 1)
                if outlet_mask is not None:
                    out_m |= outlet_mask[rr_arr, cc_arr]
                return out_m

            def _exit_domain_particles(p_indices, rr_arr, cc_arr):
                nonlocal ep_dep_coast, ep_exit_sed
                if p_indices.size == 0:
                    return
                if sea_level is not None and outlet_mask is not None:
                    for p_k, rr_k, cc_k in zip(p_indices.tolist(), rr_arr.tolist(), cc_arr.tolist()):
                        s_val = sed[p_k]
                        if s_val > 0.0:
                            hr = max(sea_level - z[rr_k, cc_k], 0.0)
                            d_c = min(s_val, hr)
                            if d_c > 0.0:
                                z[rr_k, cc_k] += d_c
                                ep_dep_coast += d_c
                                s_val -= d_c
                            ep_exit_sed += s_val
                            sed[p_k] = 0.0
                else:
                    ep_exit_sed += float(sed[p_indices].sum())
                    sed[p_indices] = 0.0
                alive[p_indices] = False

            def _deposit_pit_fill_neighborhood(r0, c0, amt):
                nonlocal ep_dep_hill, ep_unplaced
                if amt <= 0.0:
                    return
                if land_rc.shape[0] == 0:
                    ep_unplaced += amt
                    return
                pr = np.empty(0, dtype=np.int64)
                pc = np.empty(0, dtype=np.int64)
                for rad in (3, 7, 15):
                    ra, rb = max(1, r0 - rad), min(H - 1, r0 + rad + 1)
                    ca, cb = max(1, c0 - rad), min(W - 1, c0 + rad + 1)
                    sub_r, sub_c = np.nonzero(erodible_mask[ra:rb, ca:cb])
                    if sub_r.size > 0:
                        pr = sub_r + ra
                        pc = sub_c + ca
                        break
                if pr.size == 0:
                    d2 = (land_rc[:, 0] - r0) ** 2 + (land_rc[:, 1] - c0) ** 2
                    nr, nc = land_rc[int(np.argmin(d2))]
                    pr = np.array([nr], dtype=np.int64)
                    pc = np.array([nc], dtype=np.int64)

                vals = z[pr, pc]
                h_rim = float(vals.max())
                cap_rim = float(np.maximum(h_rim - vals, 0.0).sum())
                if amt <= cap_rim and cap_rim > 1e-14:
                    svals = np.sort(vals)
                    uz, counts = np.unique(svals, return_counts=True)
                    cum = np.cumsum(counts).astype(np.float64)
                    below = uz < h_rim
                    hs = uz[below]
                    A_p = cum[below]
                    a_top = float(cum[-1])
                    hs = np.append(hs, h_rim) if hs.size else np.array([h_rim], dtype=np.float64)
                    A_p = np.append(A_p, a_top) if A_p.size else np.array([a_top], dtype=np.float64)
                    V_tab = np.concatenate([[0.0], np.cumsum(A_p[:-1] * np.diff(hs))])
                    z_bed = float(np.interp(amt, V_tab, hs))
                    new_vals = np.maximum(vals, np.minimum(z_bed, h_rim))
                    actual = float((new_vals - vals).sum())
                    z[pr, pc] = new_vals
                    rem_amt = amt - actual
                    if rem_amt > 0.0:
                        z[pr, pc] += rem_amt / float(pr.size)
                else:
                    z[pr, pc] = h_rim + (amt - cap_rim) / float(pr.size)
                ep_dep_hill += amt

            def _find_unfilled_basin(nid_start):
                nodes = hydro["tree"]["nodes"]
                cur = int(nid_start)
                while cur >= 0:
                    if cur < basin_full.size and (not basin_full[cur]) and hydro["basin_pixels"][cur] is not None:
                        return cur
                    cur = int(nodes[cur]["parent"])
                return -1

            def _deposit_stalled_particles(p_indices):
                if p_indices.size == 0:
                    return
                alive[p_indices] = False
                has_sed = sed[p_indices] > 0.0
                if not has_sed.any():
                    return
                pi = p_indices[has_sed]
                ri_p = np.clip(np.floor(py[pi] + 0.5).astype(np.int64), 0, H - 1)
                ci_p = np.clip(np.floor(px[pi] + 0.5).astype(np.int64), 0, W - 1)

                out_p = _is_domain_exit_cell(ri_p, ci_p)
                if out_p.any():
                    _exit_domain_particles(pi[out_p], ri_p[out_p], ci_p[out_p])

                rem = pi[~out_p]
                if rem.size == 0:
                    return
                ri_r = ri_p[~out_p]
                ci_r = ci_p[~out_p]

                cell_sums = {}
                for p_k, rr_k, cc_k in zip(rem.tolist(), ri_r.tolist(), ci_r.tolist()):
                    s_val = float(sed[p_k])
                    sed[p_k] = 0.0
                    if s_val <= 0.0:
                        continue
                    nid_hit = -1
                    if hydro["basin_h_spill"].size > 0:
                        snk_r = int(sink_basin[rr_k, cc_k])
                        sp_r = int(spill_mask_id[rr_k, cc_k])
                        cand = snk_r if snk_r >= 0 else sp_r
                        if cand >= 0:
                            anc = _find_unfilled_basin(cand)
                            if anc >= 0 and z[rr_k, cc_k] <= hydro["basin_h_spill"][anc] + 1e-6:
                                nid_hit = anc
                    if nid_hit >= 0:
                        key = (nid_hit, rr_k, cc_k)
                        delta_deposits[key] = delta_deposits.get(key, 0.0) + s_val
                    else:
                        ckey = (rr_k, cc_k)
                        cell_sums[ckey] = cell_sums.get(ckey, 0.0) + s_val

                for (rr_k, cc_k), amt in cell_sums.items():
                    _deposit_pit_fill_neighborhood(rr_k, cc_k, amt)

            def _route_overflow_to_spill(ov_map):
                nonlocal ep_dep_coast, ep_exit_sed
                nodes = hydro["tree"]["nodes"]
                parent_pool = {}
                for nid_o, ov_amt in ov_map.items():
                    if ov_amt <= 0.0:
                        continue
                    anc = _find_unfilled_basin(nodes[nid_o]["parent"])
                    if anc >= 0:
                        parent_pool[anc] = parent_pool.get(anc, 0.0) + ov_amt
                        continue
                    node = nodes[nid_o]
                    sp_rc = node["spill_out_rc"] if node["spill_out_rc"] is not None else node["spill_rc"]
                    if sp_rc is not None:
                        sr, sc = sp_rc
                        is_b = (sr <= 0) or (sr >= H - 1) or (sc <= 0) or (sc >= W - 1)
                        if outlet_mask is not None:
                            is_b = is_b or bool(outlet_mask[sr, sc])
                        if is_b:
                            if sea_level is not None and outlet_mask is not None:
                                hr = max(sea_level - z[sr, sc], 0.0)
                                d_c = min(ov_amt, hr)
                                if d_c > 0.0:
                                    z[sr, sc] += d_c
                                    ep_dep_coast += d_c
                                    ov_amt -= d_c
                            ep_exit_sed += ov_amt
                        else:
                            _deposit_pit_fill_neighborhood(sr, sc, ov_amt)
                    else:
                        _deposit_pit_fill_neighborhood(H // 2, W // 2, ov_amt)
                return parent_pool

            for _step in range(max_particle_steps):
                if not alive.any():
                    break
                idx = np.flatnonzero(alive)
                px_i = px[idx]
                py_i = py[idx]
                ri = np.clip(np.floor(py_i + 0.5).astype(np.int64), 0, H - 1)
                ci = np.clip(np.floor(px_i + 0.5).astype(np.int64), 0, W - 1)

                is_out = _is_domain_exit_cell(ri, ci)
                if is_out.any():
                    _exit_domain_particles(idx[is_out], ri[is_out], ci[is_out])

                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                px_i, py_i = px[idx], py[idx]
                ri = np.clip(np.floor(py_i + 0.5).astype(np.int64), 0, H - 1)
                ci = np.clip(np.floor(px_i + 0.5).astype(np.int64), 0, W - 1)

                if hydro["basin_h_spill"].size > 0:
                    snk_id = sink_basin[ri, ci]
                    has_snk = snk_id >= 0
                    if has_snk.any():
                        nid_s = snk_id[has_snk]
                        can_trap = (~basin_full[nid_s]) & (
                            z[ri[has_snk], ci[has_snk]] <= hydro["basin_h_spill"][nid_s] + 1e-6
                        )
                        if can_trap.any():
                            ti = idx[has_snk][can_trap]
                            for p_k, nid_k, rr_k, cc_k in zip(
                                ti.tolist(),
                                nid_s[can_trap].tolist(),
                                ri[has_snk][can_trap].tolist(),
                                ci[has_snk][can_trap].tolist(),
                            ):
                                s_val = sed[p_k]
                                if s_val > 0.0:
                                    key = (nid_k, rr_k, cc_k)
                                    delta_deposits[key] = delta_deposits.get(key, 0.0) + s_val
                                    sed[p_k] = 0.0
                            alive[ti] = False

                        filled_mask = ~can_trap
                        if filled_mask.any():
                            fi = idx[has_snk][filled_mask]
                            nodes = hydro["tree"]["nodes"]
                            exit_p, exit_r, exit_c = [], [], []
                            for p_k, nid_k in zip(fi.tolist(), nid_s[filled_mask].tolist()):
                                if nid_k == last_sp_nid[p_k]:
                                    continue
                                node = nodes[nid_k]
                                sp_rc = node["spill_out_rc"] if node["spill_out_rc"] is not None else node["spill_rc"]
                                if sp_rc is None:
                                    continue
                                sr, sc = sp_rc
                                px[p_k] = np.clip(float(sc), 0.0, W - 1.0)
                                py[p_k] = np.clip(float(sr), 0.0, H - 1.0)
                                last_sp_nid[p_k] = nid_k
                                hist[p_k] = -1
                                hist[p_k, 0] = _subcell_index(px[p_k], py[p_k], S_sub, SH, SW)
                                hist_ptr[p_k] = 1
                                rs_k = int(np.clip(np.floor(py[p_k] + 0.5), 0, H - 1))
                                cs_k = int(np.clip(np.floor(px[p_k] + 0.5), 0, W - 1))
                                is_b = (rs_k <= 0) or (rs_k >= H - 1) or (cs_k <= 0) or (cs_k >= W - 1)
                                if outlet_mask is not None:
                                    is_b = is_b or bool(outlet_mask[rs_k, cs_k])
                                if is_b:
                                    exit_p.append(p_k)
                                    exit_r.append(rs_k)
                                    exit_c.append(cs_k)
                            if exit_p:
                                _exit_domain_particles(
                                    np.asarray(exit_p, dtype=np.int64),
                                    np.asarray(exit_r, dtype=np.int64),
                                    np.asarray(exit_c, dtype=np.int64),
                                )

                        idx = np.flatnonzero(alive)
                        if idx.size == 0:
                            break
                        px_i, py_i = px[idx], py[idx]
                        ri = np.clip(np.floor(py_i + 0.5).astype(np.int64), 0, H - 1)
                        ci = np.clip(np.floor(px_i + 0.5).astype(np.int64), 0, W - 1)

                if hydro["basin_h_spill"].size > 0:
                    sp_id = spill_mask_id[ri, ci]
                    in_sp = (sp_id >= 0) & (sp_id != last_sp_nid[idx]) & (z[ri, ci] <= hydro["basin_h_spill"][np.maximum(sp_id, 0)] + 1e-6)
                    if in_sp.any():
                        si = idx[in_sp]
                        exit_p, exit_r, exit_c = [], [], []
                        for p_k, nid_k, rr_k, cc_k in zip(si.tolist(), sp_id[in_sp].tolist(), ri[in_sp].tolist(), ci[in_sp].tolist()):
                            eta = hydro["basin_eta_trap"][nid_k]
                            alpha = hydro["basin_alpha"][nid_k]
                            s_val = sed[p_k]
                            trapped = eta * s_val
                            rem_s = s_val - trapped
                            if alpha <= 1e-12:
                                trapped += rem_s
                                rem_s = 0.0
                                alive[p_k] = False
                            else:
                                sx, sy = hydro["basin_spill_xy"][nid_k]
                                px[p_k] = np.clip(sx, 0.0, W - 1.0)
                                py[p_k] = np.clip(sy, 0.0, H - 1.0)
                                last_sp_nid[p_k] = nid_k
                                hist[p_k] = -1
                                hist[p_k, 0] = _subcell_index(px[p_k], py[p_k], S_sub, SH, SW)
                                hist_ptr[p_k] = 1
                                rs_k = int(np.clip(np.floor(py[p_k] + 0.5), 0, H - 1))
                                cs_k = int(np.clip(np.floor(px[p_k] + 0.5), 0, W - 1))
                                is_b = (rs_k <= 0) or (rs_k >= H - 1) or (cs_k <= 0) or (cs_k >= W - 1)
                                if outlet_mask is not None:
                                    is_b = is_b or bool(outlet_mask[rs_k, cs_k])
                                if is_b:
                                    exit_p.append(p_k)
                                    exit_r.append(rs_k)
                                    exit_c.append(cs_k)
                            sed[p_k] = rem_s
                            if trapped > 0.0:
                                key = (nid_k, rr_k, cc_k)
                                delta_deposits[key] = delta_deposits.get(key, 0.0) + trapped
                        if exit_p:
                            _exit_domain_particles(
                                np.asarray(exit_p, dtype=np.int64),
                                np.asarray(exit_r, dtype=np.int64),
                                np.asarray(exit_c, dtype=np.int64),
                            )

                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                px_i, py_i = px[idx], py[idx]

                vfx = bilin(v_f[..., 0], px_i, py_i)
                vfy = bilin(v_f[..., 1], px_i, py_i)
                vfm = np.hypot(vfx, vfy)

                low_v = vfm < 1e-4
                if low_v.any():
                    vfx[low_v] = bilin(vx_eff, px_i[low_v], py_i[low_v])
                    vfy[low_v] = bilin(vy_eff, px_i[low_v], py_i[low_v])
                    vfm = np.hypot(vfx, vfy)

                stall0 = vfm < 1e-9
                hx = np.where(stall0, 0.0, vfx / np.where(stall0, 1.0, vfm))
                hy = np.where(stall0, 0.0, vfy / np.where(stall0, 1.0, vfm))

                dt_try = ray_stepsize_pixel_center(px_i, py_i, hx, hy)
                sc_try = _subcell_index(px_i + dt_try * hx, py_i + dt_try * hy, S_sub, SH, SW)
                need_fb = stall0 | np.any(hist[idx] == sc_try[:, None], axis=1)
                if need_fb.any():
                    rf = np.clip(np.floor(py_i[need_fb] + 0.5).astype(np.int64), 0, H - 1)
                    cf = np.clip(np.floor(px_i[need_fb] + 0.5).astype(np.int64), 0, W - 1)
                    vfx[need_fb] = d8x_eff[rf, cf]
                    vfy[need_fb] = d8y_eff[rf, cf]
                    vfm = np.hypot(vfx, vfy)

                still_bad = vfm < 1e-9
                if still_bad.any():
                    _deposit_stalled_particles(idx[still_bad])
                    keep = ~still_bad
                    idx = idx[keep]
                    px_i, py_i, vfx, vfy, vfm = px_i[keep], py_i[keep], vfx[keep], vfy[keep], vfm[keep]
                    if idx.size == 0:
                        break

                hx = vfx / vfm
                hy = vfy / vfm
                dt_step = ray_stepsize_pixel_center(px_i, py_i, hx, hy)

                nx = np.clip(px_i + dt_step * hx, 0.0, W - 1.0)
                ny = np.clip(py_i + dt_step * hy, 0.0, H - 1.0)

                z_old = bilin(z, px_i, py_i)
                z_new = bilin(z, nx, ny)
                dz = z_new - z_old

                uphill = dz > 0.0
                if uphill.any():
                    vx_u = bilin(vx_eff, px_i[uphill], py_i[uphill])
                    vy_u = bilin(vy_eff, px_i[uphill], py_i[uphill])
                    vm = np.hypot(vx_u, vy_u)
                    ok_v = vm >= 1e-9
                    if ok_v.any():
                        u_sub = np.flatnonzero(uphill)[ok_v]
                        hx[u_sub] = vx_u[ok_v] / vm[ok_v]
                        hy[u_sub] = vy_u[ok_v] / vm[ok_v]
                        dt_step[u_sub] = ray_stepsize_pixel_center(px_i[u_sub], py_i[u_sub], hx[u_sub], hy[u_sub])
                        nx[u_sub] = np.clip(px_i[u_sub] + dt_step[u_sub] * hx[u_sub], 0.0, W - 1.0)
                        ny[u_sub] = np.clip(py_i[u_sub] + dt_step[u_sub] * hy[u_sub], 0.0, H - 1.0)
                        z_new[u_sub] = bilin(z, nx[u_sub], ny[u_sub])
                        dz[u_sub] = z_new[u_sub] - z_old[u_sub]

                sc_new = _subcell_index(nx, ny, S_sub, SH, SW)
                sc_moved = sc_new != hist[idx, (hist_ptr[idx] - 1) % 8]
                if sc_moved.any():
                    mi = idx[sc_moved]
                    hist[mi, hist_ptr[mi] % 8] = sc_new[sc_moved]
                    hist_ptr[mi] += 1

                ds_phys = np.maximum(dt_step * dx_m, 1e-6)
                q_p = bilin(Q_pow, px_i, py_i)
                q_e = bilin(Q_er, px_i, py_i)
                tau_loc = bilin(tau_scale, px_i, py_i)
                s_loc = np.maximum(-dz / ds_phys, min_slope)
                cap = K_cap * q_p * ((1.0 - shear_weight) * s_loc + shear_weight * s_loc * tau_loc)

                s_cur = sed[idx]
                over = s_cur > cap
                step_scale = dt_step
                dep_amt = np.minimum(np.maximum((s_cur - cap) * dep_rate * q_e * step_scale, 0.0), s_cur)
                er_amt = np.minimum(np.maximum((cap - s_cur) * erode_rate * q_e * step_scale, 0.0), max_erode_step)
                er_amt = np.minimum(er_amt, np.maximum(z_old - baselevel, 0.0))

                er_mask = (~over) & (er_amt > 1e-12)
                dep_mask = over & (dep_amt > 1e-12)
                if er_mask.any():
                    ex = px_i[er_mask]
                    ey = py_i[er_mask]
                    ev = er_amt[er_mask]
                    x0 = np.clip(np.floor(ex).astype(np.int64), 0, W - 2)
                    y0 = np.clip(np.floor(ey).astype(np.int64), 0, H - 2)
                    fx_w = np.clip(ex - x0, 0.0, 1.0)
                    fy_w = np.clip(ey - y0, 0.0, 1.0)
                    ws = [
                        (y0, x0, (1.0 - fx_w) * (1.0 - fy_w)),
                        (y0, x0 + 1, fx_w * (1.0 - fy_w)),
                        (y0 + 1, x0, (1.0 - fx_w) * fy_w),
                        (y0 + 1, x0 + 1, fx_w * fy_w),
                    ]
                    cell_req = np.zeros((H, W), dtype=np.float64)
                    for rr_w, cc_w, ww in ws:
                        ok = erodible_mask[rr_w, cc_w]
                        if ok.any():
                            np.add.at(cell_req, (rr_w[ok], cc_w[ok]), ev[ok] * ww[ok])
                    headroom = np.maximum(z - baselevel, 0.0)
                    scale_cell = np.where(cell_req > headroom, headroom / np.maximum(cell_req, 1e-30), 1.0)
                    actual_er = np.zeros_like(ev)
                    for rr_w, cc_w, ww in ws:
                        ok = erodible_mask[rr_w, cc_w]
                        if ok.any():
                            take = ev[ok] * ww[ok] * scale_cell[rr_w[ok], cc_w[ok]]
                            np.add.at(z, (rr_w[ok], cc_w[ok]), -take)
                            actual_er[ok] += take
                    sed[idx[er_mask]] += actual_er
                    ep_erode += float(actual_er.sum())

                if dep_mask.any():
                    dv = dep_amt[dep_mask]
                    app_sum, app_vec = _splat_bilinear(z, px_i[dep_mask], py_i[dep_mask], dv, mask=erodible_mask)
                    sed[idx[dep_mask]] -= app_vec
                    ep_dep_hill += app_sum

                px[idx], py[idx] = nx, ny

            if alive.any():
                _deposit_stalled_particles(np.flatnonzero(alive))

            l_dep, _l_ov, ov_by_nid, full_nids = _deposit_lake_pool(
                z, hydro, basin_sed_pool, delta_deposits, return_details=True
            )
            ep_dep_lake += l_dep
            for nid_f in full_nids:
                basin_full[nid_f] = True
                pxs_f = hydro["basin_pixels"][nid_f]
                if pxs_f is not None and pxs_f.size >= 8:
                    need_hydro_refresh = True
            if ov_by_nid:
                parent_pool = _route_overflow_to_spill(ov_by_nid)
                if parent_pool:
                    p_dep, _, p_ov, p_full = _deposit_lake_pool(
                        z, hydro, parent_pool, {}, return_details=True
                    )
                    ep_dep_lake += p_dep
                    for nid_f in p_full:
                        basin_full[nid_f] = True
                        pxs_f = hydro["basin_pixels"][nid_f]
                        if pxs_f is not None and pxs_f.size >= 8:
                            need_hydro_refresh = True
                    if p_ov:
                        nodes = hydro["tree"]["nodes"]
                        for nid_po, ov_amt in p_ov.items():
                            if ov_amt <= 0.0:
                                continue
                            node = nodes[nid_po]
                            sp_rc = node["spill_out_rc"] if node["spill_out_rc"] is not None else node["spill_rc"]
                            sr, sc = sp_rc if sp_rc is not None else (H // 2, W // 2)
                            is_b = (sr <= 0) or (sr >= H - 1) or (sc <= 0) or (sc >= W - 1)
                            if outlet_mask is not None:
                                is_b = is_b or bool(outlet_mask[sr, sc])
                            if is_b:
                                if sea_level is not None and outlet_mask is not None:
                                    hr = max(sea_level - z[sr, sc], 0.0)
                                    d_c = min(ov_amt, hr)
                                    if d_c > 0.0:
                                        z[sr, sc] += d_c
                                        ep_dep_coast += d_c
                                        ov_amt -= d_c
                                ep_exit_sed += ov_amt
                            else:
                                _deposit_pit_fill_neighborhood(sr, sc, ov_amt)

        total_eroded += ep_erode
        total_hill_dep += ep_dep_hill
        total_lake_dep += ep_dep_lake
        total_coast_dep += ep_dep_coast
        total_sed_exited += ep_exit_sed
        total_sed_unplaced += ep_unplaced

        dz_net = float((z - z0).sum())
        mass_err = abs(dz_net + total_sed_exited + total_sed_unplaced) / max(total_eroded, 1.0)
        n_sp = sum(
            1
            for st in hydro["eq"]["node_state"]
            if st is not None and st.get("active_mode") in ("spilling", "merged_spilling", "saddle_spill")
        )
        n_cl = sum(
            1
            for st in hydro["eq"]["node_state"]
            if st is not None and st.get("active_mode") in ("dry", "eq_lake", "merged_closed", "saddle_borderline")
        )
        rec = dict(
            epoch=epoch,
            elapsed_s=time.time() - t_ep,
            ep_erode=ep_erode,
            ep_dep_hill=ep_dep_hill,
            ep_dep_lake=ep_dep_lake,
            ep_dep_coast=ep_dep_coast,
            ep_exit_sed=ep_exit_sed,
            mass_closure_rel=mass_err,
            n_spilling=n_sp,
            n_closed=n_cl,
            Q_out=hydro["eq"]["outlet_total"],
            Q_evap=hydro["eq"]["total_evap"],
        )
        history.append(rec)
        if verbose:
            print(
                f"  [hybrid epoch {epoch+1:2d}/{n_epochs}] {rec['elapsed_s']:5.1f}s | er={ep_erode:8.1f} "
                f"dep(hill={ep_dep_hill:7.1f}, lake={ep_dep_lake:7.1f}, coast={ep_dep_coast:6.1f}) "
                f"exit={ep_exit_sed:8.1f} | lakes(sp={n_sp}, cl={n_cl}) | closure={mass_err:.2e}",
                flush=True,
            )

    hydro_final = build_hydrology_snapshot(z, sea_level=sea_level, k=k, c_brune=c_brune, seed=seed + n_epochs)
    return dict(
        z=z,
        v_f=v_f,
        h_f=h_f,
        q_f=q_f,
        hydro_final=hydro_final,
        history=history,
        total_eroded=total_eroded,
        total_hillslope_dep=total_hill_dep,
        total_lake_dep=total_lake_dep,
        total_coastal_dep=total_coast_dep,
        total_sed_exited=total_sed_exited,
        total_sed_unplaced=total_sed_unplaced,
        total_time_s=time.time() - t_start,
    )


run_eroder = run_hybrid_eroder


__all__ = [
    "NB8",
    "FATE_OUTLET",
    "FATE_PLAYA_DRY",
    "FATE_LAKE_EQ",
    "FATE_EVAP_SPILL",
    "FATE_STALL",
    "priority_flood_eps",
    "bilin",
    "build_depression_tree",
    "breach_thin_saddles",
    "build_raw_unfilled_field",
    "pre_resolve_micropits",
    "compute_hillslope_and_spill_links",
    "solve_aridity_equilibrium",
    "build_death_informed_surface",
    "build_death_attenuated_dag",
    "extract_dag",
    "build_hydrology_snapshot",
    "ray_stepsize_pixel_center",
    "upwind_downhill_grad",
    "solve_quasi_static_transport",
    "update_hydrodynamics_step",
    "run_hybrid_eroder",
    "run_eroder",
]


def _smoke_check():
    """Run a self-contained synthetic dammed-valley smoke check for both eroder and DAG."""
    H, W = 64, 64
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    # Tilted V-valley with a transverse ridge dam across y in [36, 42]
    valley = 0.08 * (H - 1 - yy) + 0.14 * np.abs(xx - (W - 1) * 0.5)
    dam = 1.6 * np.exp(-0.5 * ((yy - 39.0) / 2.2) ** 2)
    z0 = valley + dam

    print("Running monolithic eroder smoke check (64x64 dammed valley, k=0.5)...", flush=True)
    res = run_eroder(
        z0,
        cell_spacing=1.0,
        sea_level=None,
        k=0.5,
        n_epochs=2,
        batches_per_epoch=4,
        batch_size=1000,
        seed=42,
        verbose=True,
    )
    z_er = res["z"]
    last_rec = res["history"][-1]

    print("Running monolithic S=4 DAG extraction on eroded terrain...", flush=True)
    out = extract_dag(z_er, k=0.5, S=4, seed=42)
    dag = out["dag"]
    fates = dag["droplet_fate"]
    print(
        f"Smoke summary: closure={last_rec['mass_closure_rel']:.2e} | "
        f"dag_nodes={dag['n_nodes']} | cycle_frac={dag['cycle_frac']:.6f} | "
        f"Q_out={dag['Q_outlet_dag']:.1f} | Q_evap={dag['Q_evap_spill_dag']:.1f} | "
        f"stalls={int((fates == FATE_STALL).sum())}",
        flush=True,
    )


if __name__ == "__main__":
    _smoke_check()
