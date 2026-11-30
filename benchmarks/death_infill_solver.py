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

import sim
from depression_tree import build_depression_tree, _classify_flats, NB8

# Causal death fate codes
FATE_OUTLET = 0
FATE_PLAYA_DRY = 1
FATE_LAKE_EQ = 2
FATE_EVAP_SPILL = 3
FATE_STALL = 4


def build_raw_unfilled_field(z, tree, p=2.0):
    """Build mfd_field(z, p) on slopes, resolving open quantization terraces via tie BFS."""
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

    ws[ws == 0] = 1.0
    return vx / ws, vy / ws


def _d8_open_dir(z, tree):
    """Steepest-descent unit D8 vectors on z, breaking open-terrace ties via open_terrace_dist."""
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
    vx, vy = build_raw_unfilled_field(z, tree, p=2.0)
    d8x, d8y = _d8_open_dir(z, tree)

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
            f = lambda h: k * float(np.interp(h, hs, A)) - q_in
            if f(hs[0]) >= 0:
                h_eq = float(hs[0])
            elif f(hs[-1]) <= 0:
                h_eq = float(hs[-1])
            else:
                h_eq = float(brentq(f, float(hs[0]), float(hs[-1])))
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
            stack = list(children)
            while stack:
                sub = stack.pop()
                node_state[sub] = dict(
                    node_id=sub,
                    active_mode="merged_under_parent",
                    merged_parent=nid,
                    h_eq=st_m["h_eq"],
                    Q_in=0.0,
                    Q_evap=0.0,
                    Q_out=0.0,
                    overtop=False,
                    status="merged_under_parent",
                )
                if not nodes[sub]["is_leaf"]:
                    stack.extend(nodes[sub]["children"])
            return st_m

        # Children remain un-merged below node['h_floor'] (h_saddle)
        child_extra = np.zeros(len(children), dtype=np.float64)
        if extra_q > 0.0:
            best_c = min(range(len(children)), key=lambda i: nodes[children[i]]["h_floor"])
            child_extra[best_c] = extra_q

        sum_k_asp = sum(k * nodes[cid]["A_spill"] for cid in children)
        if q_tot >= sum_k_asp - 1e-12:
            for idx_c, cid in enumerate(children):
                solve_subtree(cid, extra_q=child_extra[idx_c])
            st_m = dict(
                h_eq=node["h_floor"], A_eq=q_tot / max(k, 1e-15), Q_in=q_tot,
                Q_evap=q_tot, Q_out=0.0, overtop=False, status="saddle_borderline",
                node_id=nid, active_mode="saddle_borderline",
            )
            node_state[nid] = st_m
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
        if mode in ("dry", "eq_lake", "merged_closed"):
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
        elif mode in ("separate", "saddle_borderline"):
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


def build_death_attenuated_dag(z, tree, eq, S=4, dot_thresh=0.7, step=0.25, maxsteps=20000, seed=0, outlet_mask=None):
    """Extract S=4 vector DAG on the death-informed surface with exact lake evaporation attenuation."""
    H, W = z.shape
    SH, SW = H * S, W * S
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

    def cell(x, y):
        return (
            np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW
            + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)
        )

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
    cap = N * 2
    node_x = np.empty(cap, np.float32)
    node_y = np.empty(cap, np.float32)
    node_hx = np.empty(cap, np.float32)
    node_hy = np.empty(cap, np.float32)
    node_next = np.full(cap, -1, np.int32)
    node_w = np.zeros(cap, np.float64)
    node_edge = np.zeros(cap, bool)
    node_sink = np.full(cap, -1, np.int32)
    n_nodes = 0

    def ensure_cap(need):
        nonlocal cap, node_x, node_y, node_hx, node_hy, node_next, node_w, node_edge, node_sink
        if n_nodes + need <= cap:
            return
        new_cap = max(cap * 2, n_nodes + need + 1024)
        node_x = np.resize(node_x, new_cap)
        node_y = np.resize(node_y, new_cap)
        node_hx = np.resize(node_hx, new_cap)
        node_hy = np.resize(node_hy, new_cap)
        nn = np.full(new_cap, -1, np.int32); nn[:cap] = node_next; node_next = nn
        nw = np.zeros(new_cap, np.float64); nw[:cap] = node_w; node_w = nw
        ne = np.zeros(new_cap, bool); ne[:cap] = node_edge; node_edge = ne
        ns = np.full(new_cap, -1, np.int32); ns[:cap] = node_sink; node_sink = ns
        cap = new_cap

    subgrid_node = np.full(SH * SW, -1, np.int32)
    droplet_root = np.full(N, -1, np.int32)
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
    node_hx[r_ids], node_hy[r_ids] = a0[uniq_i] / m0[uniq_i], b0[uniq_i] / m0[uniq_i]
    node_edge[r_ids] = e0[uniq_i] & (s0[uniq_i] < 0)
    node_sink[r_ids] = s0[uniq_i]
    n_nodes += uniq_i.size
    subgrid_node[c0[uniq_i]] = r_ids
    droplet_root[:] = r_ids[inv_i]
    np.add.at(node_w, droplet_root, eq["rain"])

    active_ids = np.where(~term0[uniq_i])[0]
    cur_node = r_ids[active_ids]
    apx, apy = px[uniq_i[active_ids]].copy(), py[uniq_i[active_ids]].copy()
    alast = c0[uniq_i[active_ids]].copy()
    hist = np.full((cur_node.size, 8), -1, np.int64)
    hist[:, 0] = alast
    hist_ptr = np.ones(cur_node.size, np.int32)

    for _ in range(maxsteps):
        if cur_node.size == 0:
            break
        a, b = sim.bilin(vx, apx, apy), sim.bilin(vy, apx, apy)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))
        c_try = cell(apx + step * hx_try, apy + step * hy_try)
        need_fb = stall0 | np.any(hist == c_try[:, None], axis=1)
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

        ex_node = np.where(moved, subgrid_node[c], -1)
        has_ex = ex_node >= 0
        aligned = np.zeros(cur_node.size, dtype=bool)
        if has_ex.any():
            en = ex_node[has_ex]
            aligned[has_ex] = (hx[has_ex] * node_hx[en] + hy[has_ex] * node_hy[en]) > dot_thresh
        merge_mask = moved & aligned
        if merge_mask.any():
            node_next[cur_node[merge_mask]] = ex_node[merge_mask]

        need_new = moved & (~merge_mask)
        stay = (~moved) & (~term_hit) & (~stall)
        if need_new.any():
            nn_idx = np.where(need_new)[0]
            nc = c[nn_idx]
            _, u_pos, u_inv = np.unique(nc, return_index=True, return_inverse=True)
            ensure_cap(u_pos.size)
            new_ids = np.arange(n_nodes, n_nodes + u_pos.size, dtype=np.int32)
            src = nn_idx[u_pos]
            node_x[new_ids], node_y[new_ids] = apx[src], apy[src]
            node_hx[new_ids], node_hy[new_ids] = hx[src], hy[src]
            node_edge[new_ids] = out[src]
            node_sink[new_ids] = snk[src]
            n_nodes += u_pos.size
            empty_c = subgrid_node[nc[u_pos]] < 0
            subgrid_node[nc[u_pos][empty_c]] = new_ids[empty_c]
            node_next[cur_node[nn_idx]] = new_ids[u_inv]
            keep_mask = ~term_hit[src]
            keep_new = src[keep_mask]
            keep_new_nodes = new_ids[keep_mask]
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
        apx, apy, alast = apx[next_idx], apy[next_idx], c[next_idx]
        hist = hist[next_idx]
        hist_ptr = hist_ptr[next_idx]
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
        droplet_fate=d_fate,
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
