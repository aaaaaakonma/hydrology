"""Death-Informed Infill & Aridity-Coupled Vector DAG Hydrological Solver.

Replaces blind infinite-water pit-filling (priority_flood_eps) with:
1. Explicit droplet death semantics:
   - OUTLET (0): exits domain boundary
   - DEATH_PLAYA_DRY (1): dies on dry floor (Q_in <= k * A_floor)
   - DEATH_LAKE_EQ (2): dies in closed equilibrium lake (h_floor < h_eq < h_spill)
   - DEATH_EVAP_SPILL (3): evaporative flux fraction consumed in spilling lake
   - SOLVER_STALL (4): numerical failure diagnostic (target ~0%)
2. Exact aridity-informed equilibrium solver (k = E/P) on the general depression tree:
   - Handles separate basins, one-way saddle spills, sibling merges, and multi-tier cascades.
3. Death-informed partial water-surface infill + death-attenuated S=4 vector DAG:
   - Terminal/dry lakes remain sinks at h_eq (no fake spill across rim).
   - Spilling lakes route across h_spill and attenuate downstream Q by exact Q_evap = k*A(h_eq).
"""
from collections import deque
import heapq
import numpy as np
from scipy.optimize import brentq

from . import sim
from .depression_tree import build_depression_tree, _classify_flats, NB8

# Causal death fate codes
FATE_OUTLET = 0
FATE_PLAYA_DRY = 1
FATE_LAKE_EQ = 2
FATE_EVAP_SPILL = 3
FATE_STALL = 4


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

    # On open terraces with no strictly lower z neighbor, fall back to -tie descent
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

    # Only fill maximal subtrees whose total V_exact_spill <= max_vol (avoids redundant child walks)
    for nid, node in enumerate(nodes):
        if node["V_exact_spill"] <= max_vol:
            pid = node["parent"]
            if pid >= 0 and nodes[pid]["V_exact_spill"] <= max_vol:
                continue
            stack = [nid]
            sub_px = []
            while stack:
                cur = stack.pop()
                sub_px.extend(nodes[cur]["own_pixels"])
                stack.extend(nodes[cur]["children"])
            if sub_px:
                idx = np.asarray(sub_px, dtype=np.int32)
                z_out[idx] = np.maximum(z_out[idx], node["h_spill"])
    return z_out.reshape(z.shape)


def _trace_points(z, tree, vx, vy, d8x, d8y, px_in, py_in, forbid_mask_fn=None, outlet_mask=None, step=0.25, maxsteps=6000, S=4):
    """Trace points on (vx, vy) with sec4_repeat D8 fallback until domain exit or leaf basin entry."""
    H, W = z.shape
    SH, SW = H * S, W * S
    pleaf = tree["pixel_leaf"]
    px = px_in.astype(np.float64).copy()
    py = py_in.astype(np.float64).copy()
    N = px.size
    ids = np.arange(N, dtype=np.int64)

    def cell(x, y):
        return (
            np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW
            + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)
        )

    fate = np.zeros(N, dtype=np.int8)  # 1=exit, 2=leaf, 3=stall
    hit_leaf = np.full(N, -1, dtype=np.int32)
    hit_x = np.full(N, np.nan, dtype=np.float64)
    hit_y = np.full(N, np.nan, dtype=np.float64)

    hist = np.full((N, 8), -1, dtype=np.int64)
    hist[:, 0] = cell(px, py)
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

        a = sim.bilin(vx, px, py)
        b = sim.bilin(vy, px, py)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))
        c_try = cell(px + step * hx_try, py + step * hy_try)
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
        c_new = cell(px, py)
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

    # Resolve exterior spill targets for all root basins (and any node with spill_type == 'open')
    open_nodes = [n["id"] for n in nodes if n["spill_type"] == "open" and n["spill_out_rc"] is not None]
    downstream_leaf = np.full(n_nodes, -1, dtype=np.int32)
    if open_nodes:
        sx = np.array([nodes[nid]["spill_out_rc"][1] for nid in open_nodes], dtype=np.float64)
        sy = np.array([nodes[nid]["spill_out_rc"][0] for nid in open_nodes], dtype=np.float64)
        spill_h = np.array([nodes[nid]["h_spill"] for nid in open_nodes], dtype=np.float64)

        # Find root h_spill for every leaf to forbid self/higher-basin hits
        leaf_root_h = np.zeros(n_nodes, dtype=np.float64)
        for n in nodes:
            if n["is_leaf"]:
                cur = n
                while cur["parent"] >= 0:
                    cur = nodes[cur["parent"]]
                leaf_root_h[n["id"]] = cur["h_spill"]

        def forbid_fn(idx_arr, lf_arr):
            # Ignore hit if leaf belongs to a root whose h_spill >= spawner's h_spill
            bad = np.zeros(idx_arr.size, dtype=bool)
            ok = lf_arr >= 0
            if ok.any():
                bad[ok] = leaf_root_h[lf_arr[ok]] >= spill_h[idx_arr[ok]] - 1e-9
            return bad

        sfate, sh_leaf, _, _ = _trace_points(z, tree, vx, vy, d8x, d8y, sx, sy, forbid_mask_fn=forbid_fn, outlet_mask=outlet_mask)
        for j, nid in enumerate(open_nodes):
            if sfate[j] == 2:
                downstream_leaf[nid] = int(sh_leaf[j])
            else:
                downstream_leaf[nid] = -1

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
    """Compute steady-state equilibrium (h_eq, A_eq, Q_evap, Q_out, overtop) for one node.

    Solves ``h_eq = inf{h in [h_floor, h_spill] : k * A_step(h) >= q_in}`` on the
    exact discrete pixel-step area curve ``A_step``, matching ``node['V']`` identically
    (``V'(h) = A_step(h)``).
    """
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

    # Overtopping / spilling above h_sp
    if CW is None or CW <= 0:
        h_eq = h_sp
        a_eq = a_sp
        q_ev = k * a_eq
        q_out = max(q_in - q_ev, 0.0)
    else:
        # Solve CW*(h - h_sp)^1.5 + k*A_sp = q_in (analytic head above spill crest)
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

    # Leaf -> root mapping
    leaf_to_root = np.full(n_nodes, -1, dtype=np.int32)
    for n in nodes:
        if n["is_leaf"]:
            cur = n
            while cur["parent"] >= 0:
                cur = nodes[cur["parent"]]
            leaf_to_root[n["id"]] = cur["id"]

    # Root trees sorted strictly descending by h_spill (guarantees acyclic cascade evaluation)
    roots_desc = sorted(tree["root_basins"], key=lambda r: nodes[r]["h_spill"], reverse=True)

    # External inflow per leaf (rain * A_local + upstream root spills)
    leaf_q = rain * A_local.copy()
    # Bottom-up additive subtree_q (updated O(depth) when upstream roots spill onto lower leaves)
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
            # All children merge above h_saddle: solve parent directly in O(subtree) without re-solving children!
            st_m = _eval_single_basin_eq(node, q_tot, k, CW=CW)
            st_m["node_id"] = nid
            st_m["active_mode"] = "merged_spilling" if st_m["overtop"] else "merged_closed"
            node_state[nid] = st_m
            _mark_children_merged(children, nid, st_m["h_eq"])
            return st_m

        # Children remain un-merged below node['h_floor'] (h_saddle)
        child_extra = np.zeros(len(children), dtype=np.float64)
        if extra_q > 0.0:
            best_c = min(range(len(children)), key=lambda i: nodes[children[i]]["h_floor"])
            child_extra[best_c] = extra_q

        sum_k_asp = sum(k * nodes[cid]["A_spill"] for cid in children)
        if q_tot >= sum_k_asp - 1e-12:
            # Saddle-level equilibrium: children are filled to h_saddle (= node["h_floor"]) and merged under parent.
            st_m = dict(
                h_eq=node["h_floor"], A_eq=q_tot / max(k, 1e-15), Q_in=q_tot,
                Q_evap=q_tot, Q_out=0.0, overtop=False, status="saddle_borderline",
                node_id=nid, active_mode="saddle_borderline",
            )
            node_state[nid] = st_m
            _mark_children_merged(children, nid, node["h_floor"])
            return st_m

        # Identify overtopping vs underfilled children in O(1) per child BEFORE recursing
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
            h_eq=max(st["h_eq"] for st in c_res), A_eq=sum(st["A_eq"] for st in c_res),
            Q_in=q_tot, Q_evap=q_ev_sum, Q_out=0.0, overtop=False,
            status="separate", node_id=nid, active_mode="separate",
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
    """Ensure every non-sink pixel drains strictly downhill to border or a terminal sink_basin.

    Terminal/dry lakes (sink_basin >= 0) are frozen boundary sinks (never filled or raised!),
    while any residual flat rims around spilling lakes receive a minimal monotone eps-ramp.
    """
    H, W = z_eff.shape
    out = z_eff.copy()
    closed = np.zeros((H, W), dtype=bool)
    pq = []
    # Seed domain border, optional ocean outlet_mask, AND all terminal/dry sink pixels at exact z_eff (= h_eq)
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
    """Build partially infilled DEM z_eff & terminal sink mask from aridity equilibrium.

    - Closed/dry basins: NOT filled to h_spill; pixels <= h_eq form terminal sink mask (no fake rim spill).
    - Spilling/merged-spilling basins: filled ONLY to h_spill + local eps ramp toward spill_rc so
      surviving outflow routes cleanly across the lake surface while preserving exact Q_evap loss.
    """
    H, W = z.shape
    nodes = tree["nodes"]
    pnode = tree["pixel_node"]
    z_eff = z.copy()
    sink_basin = np.full((H, W), -1, dtype=np.int32)
    spill_node_alpha = np.ones(len(nodes), dtype=np.float64)
    spill_mask_id = np.full((H, W), -1, dtype=np.int32)

    # Walk active states: determine for each node whether it is terminal (sink) or spilling (routed)
    def collect_subtree_pixels(nid):
        pxs = []
        st = [nid]
        while st:
            cur = st.pop()
            pxs.extend(nodes[cur]["own_pixels"])
            st.extend(nodes[cur]["children"])
        return np.asarray(pxs, dtype=np.int32)

    spilling_nodes = []

    def mark_active(nid):
        st = eq["node_state"][nid]
        if st is None:
            return
        mode = st["active_mode"]
        if mode in ("dry", "eq_lake", "merged_closed", "saddle_borderline"):
            h_eq = st["h_eq"]
            pxs = collect_subtree_pixels(nid)
            if pxs.size > 0:
                r = pxs // W
                c = pxs % W
                wet = z[r, c] <= h_eq + 1e-9
                if mode == "dry":
                    wet |= (z[r, c] <= nodes[nid]["h_floor"] + 1e-9)
                sink_basin[r[wet], c[wet]] = nid
                z_eff[r[wet], c[wet]] = np.maximum(z_eff[r[wet], c[wet]], h_eq)
        elif mode in ("spilling", "merged_spilling", "saddle_spill"):
            q_in = max(st["Q_in"], 1e-12)
            spill_node_alpha[nid] = st["Q_out"] / q_in
            pxs = collect_subtree_pixels(nid)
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

    # Single O(N) multi-source BFS across all spilling lakes simultaneously (from each lake's spill_rc).
    # Seed neighbors inside each lake's disjoint spill_mask_id so lakes sharing a spill_rc never collide.
    if spilling_nodes:
        dist = np.full((H, W), -1, dtype=np.int32)
        q = deque()
        for nid, r, c in spilling_nodes:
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

    # Fill only residual flat rims around spilling lakes while keeping sink_basin frozen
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

    # z_eff is strictly downhill outside sink_basin -> standard mfd_field(z_eff) + D8(z_eff) has 0 flat stalls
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

    # Shuffle spawn order so scanline index order never biases simultaneous tie-breaking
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

    # Allocate node buffers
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
        nn = np.full(new_cap, -1, np.int32); nn[:cap] = node_next; node_next = nn
        ns = np.full(new_cap, -1, np.int32); ns[:cap] = node_stream; node_stream = ns
        nw = np.zeros(new_cap, np.float64); nw[:cap] = node_w; node_w = nw
        ne = np.zeros(new_cap, bool); ne[:cap] = node_edge; node_edge = ne
        nsnk = np.full(new_cap, -1, np.int32); nsnk[:cap] = node_sink; node_sink = nsnk
        cap = new_cap

    # 2 slots per sub-cell bucket for 3x3 isotropic segment lookup; Union-Find prevents cycles
    subgrid_slots = np.full((SH * SW, 2), -1, np.int32)
    droplet_root_perm = np.full(N, -1, np.int32)
    uf_parent = np.arange(N, dtype=np.int32)

    def uf_find(x):
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    a0, b0 = sim.bilin(vx, px, py), sim.bilin(vy, px, py)
    m0 = np.hypot(a0, b0); m0[m0 < 1e-9] = 1.0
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

        a, b = sim.bilin(vx, apx, apy), sim.bilin(vy, apx, apy)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))
        c_try = cell(apx + step * hx_try, apy + step * hy_try)
        # Fire D8 fallback on stagnation, sub-cell revisit loop, or trapped in-cell oscillation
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

        # Isotropic 3x3-bucketed segment-to-segment merging (eliminates square capture anisotropy)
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

            # Evaluate exact segment-segment distance only on sparse aligned candidates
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

    # Tag nodes sitting on a spilling lake's spill_rc with evaporative attenuation
    # (Specifically, find nodes entering vs exiting a spilling lake, or scale at the spill outlet link!)
    node_r = np.clip(np.rint(node_y).astype(int), 0, H - 1)
    node_c = np.clip(np.rint(node_x).astype(int), 0, W - 1)
    node_sp_id = spill_mask_id[node_r, node_c]

    # Exact O(n_nodes) iterative DFS from all terminals to mark each node u that is the
    # FINAL exit of spilling lake sp_u along its unique downstream path (prevents rim-bounce double counting).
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
    dfs_stack = []
    for t_u in term_nodes:
        dfs_stack.append((t_u, 0))
    while dfs_stack:
        u, phase = dfs_stack.pop()
        sp_u = int(node_sp_id[u])
        if phase == 0:
            if sp_u >= 0:
                if count_below[sp_u] == 0:
                    is_final_exit[u] = True
                count_below[sp_u] += 1
            dfs_stack.append((u, 1))
            c = int(head[u])
            while c >= 0:
                dfs_stack.append((c, 0))
                c = int(nxt_sib[c])
        else:
            if sp_u >= 0:
                count_below[sp_u] -= 1

    # Kahn topological propagation with exact single-exit lake evaporation attenuation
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

    # Summarize causal droplet fates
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

    # Map merged DAG node Q onto (H, W) cell discharge without double-counting sequential steps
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

    def collect_pixels(nid):
        pxs = []
        st = [nid]
        while st:
            cur = st.pop()
            pxs.extend(nodes[cur]["own_pixels"])
            st.extend(nodes[cur]["children"])
        return np.asarray(pxs, dtype=np.int32)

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
            basin_pixels[nid] = collect_pixels(nid)
        elif mode in ("spilling", "merged_spilling", "saddle_spill"):
            q_in = max(st["Q_in"], 1e-12)
            # Recompute exact remaining volume below h_spill from current z
            pxs = collect_pixels(nid)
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
