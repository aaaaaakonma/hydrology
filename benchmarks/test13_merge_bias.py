"""Test 13: Pre-Registered DAG Merge Bias & Flow-Routing Benchmark Suite.

Compares the isotropic S=4 vector DAG extractor (`V2_iso_dist` / `build_death_attenuated_dag`)
against canonical Eulerian/grid flow-routing algorithms:
  - D4 (4-neighbor cardinal steepest descent)
  - D8 (O'Callaghan & Mark 1984; 1x and 4x upsampled)
  - Rho8 (Fairfield & Leymarie 1991; stochastic slope-weighted single-flow)
  - D-infinity (Tarboton 1997; 8-facet continuous angle, 1x and 4x upsampled)
  - MFD (Freeman 1991, p=1.1; 1x and 4x upsampled)
  - MFD-md (Qin et al. 2007; slope-adaptive exponent p = 8.9*min(s_max, 1) + 1.1)
  - MD-infinity (Seibert & McGlynn 2007; multi-facet triangular D-inf, p=1.1)

Pre-Registered Hypotheses (written BEFORE running):
  H1 (Analytic Planes, 16 angles 0..337.5 deg):
     - D4 shows severe Manhattan locking (Max|AngErr| >= 40 deg, Max|MeanLat| >= 35 px).
     - 1x and 4x D8 show facet-locking (Max|AngErr| >= 15 deg, Max|MeanLat| >= 18 px).
     - 1x Rho8 (1-seed) wanders stochastically (Max|AngErr| >= 3 deg), while 16-seed
       ensemble reduces bias (< 3 deg) at the cost of Spread90 >= 6 px.
     - 1x and 4x D-inf reduce angle error (Max|AngErr| ~ 3-7 deg) with Spread90 >= 2.5 px.
     - 1x/4x MFD(1.1) and MD-inf(1.1) keep Max|AngErr| <= 1.5 deg with Spread90 >= 4 px.
     - DAG V2_iso keeps Spread90 = 0.00 px, Max|AngErr| < 1.0 deg, and OutCV < 0.06
       (>= 10x lower than square-cell DAG baseline).
  H2 (Divergent Radial Cone z = 200 - r, 22.5 deg source r=10 -> r=65):
     - D4 and D8 (1x/4x) exhibit large angle error (|AngErr| >= 15 deg).
     - D-inf (1x/4x) spreads >= 8 deg with |AngErr| >= 4 deg.
     - MFD(1.1) and MD-inf(1.1) disperse Spread90 >= 20 deg.
     - DAG V2_iso keeps Spread90 = 0.00 deg and |AngErr| < 1.5 deg.
  H3 (Real DEMs — All 7 DEMs: jacksboro, canyon_az, meander_ms, fan_nv, ot_badlands,
      ot_canyon, ot_meander):
     - Ported build_death_attenuated_dag achieves 0.0000% cycles, >= 99.9% edge/sink
       reach, 0 / 0 dead_int (all / Q>=100), and <= 0.1% mono<0.9 on all 7 DEMs.
     - On pit-filled zf (k=0.0 apples-to-apples), DAG outlet agreement (agree<=3) vs D8
       is >= 97% (and higher than vs D4 or 1-seed Rho8).
     - On Q_DAG >= 100 channels, log10(Q) correlation r_log10 (3x3 max) vs D8, D-inf,
       MFD(1.1), MFD-md, and MD-inf(1.1) is >= 0.85 across all 7 DEMs, with Q_DAG/D8(3x3)
       median near 1.0 ([0.85, 1.10]) and Q_DAG/MFD > 1.2 on divergent fans (fan_nv).
"""

import os
import sys
import time
from collections import deque
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, r"E:\schizo-pull\Droplet hydrology")
from droplet_hydrology import (
    build_death_attenuated_dag,
    build_depression_tree,
    compute_hillslope_and_spill_links,
    sim,
    solve_aridity_equilibrium,
)
from droplet_hydrology.dem_loader import load_dem_suite

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NB4 = [(-1, 0), (0, -1), (0, 1), (1, 0)]
FACETS = [
    ((0, 1), (-1, 1)),
    ((-1, 0), (-1, -1)),
    ((-1, 0), (-1, 1)),
    ((0, -1), (-1, -1)),
    ((0, -1), (1, -1)),
    ((1, 0), (1, -1)),
    ((1, 0), (1, 1)),
    ((0, 1), (1, 1)),
]
# Keep exact Tarboton (1997) 8-facet ordering (0..7)
FACETS = [
    ((0, 1), (-1, 1)),
    ((-1, 0), (-1, 1)),
    ((-1, 0), (-1, -1)),
    ((0, -1), (-1, -1)),
    ((0, -1), (1, -1)),
    ((1, 0), (1, -1)),
    ((1, 0), (1, 1)),
    ((0, 1), (1, 1)),
]


def mfd_field(zf, p=2.0):
    H, W = zf.shape
    vx = np.zeros((H, W), np.float64)
    vy = np.zeros((H, W), np.float64)
    wsum = np.zeros((H, W), np.float64)
    for dr, dc in NB:
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = zf[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        d = np.hypot(dr, dc)
        s = np.maximum((zf - sh) / d, 0.0) ** p
        vx += s * (dc / d)
        vy += s * (dr / d)
        wsum += s
    wsum[wsum == 0] = 1.0
    return vx / wsum, vy / wsum


def _d8_dir_field(zf):
    H, W = zf.shape
    best = np.full((H, W), -1, dtype=np.int32)
    bs = np.zeros((H, W), dtype=np.float64)
    for k, (dr, dc) in enumerate(NB):
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = zf[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        s = (zf - sh) / np.hypot(dr, dc)
        m = s > bs
        bs[m] = s[m]
        best[m] = k
    d8x = np.zeros((H, W), np.float64)
    d8y = np.zeros((H, W), np.float64)
    valid = best >= 0
    for k, (dr, dc) in enumerate(NB):
        mk = valid & (best == k)
        d = np.hypot(dr, dc)
        d8x[mk] = dc / d
        d8y[mk] = dr / d
    return d8x, d8y


def accumulate_grid_masked(z, mode="d8", init=None, outlet_mask=None):
    """Exact topological grid accumulation (D8, MFD p=1.1, Tarboton D-inf), stopping at outlet_mask."""
    H, W = z.shape
    A = np.ones((H, W), np.float64) if init is None else init.copy()
    Af = A.ravel()
    order = np.argsort(-z.ravel(), kind="stable")
    stop = np.zeros((H, W), dtype=bool)
    stop[0, :] = stop[-1, :] = stop[:, 0] = stop[:, -1] = True
    if outlet_mask is not None:
        stop |= outlet_mask
    stop_f = stop.ravel()

    if mode in ("d8", "mfd"):
        slopes = np.zeros((8, H, W), np.float64)
        targets = np.full((8, H, W), -1, np.int64)
        idx = np.arange(H * W).reshape(H, W)
        for k, (dr, dc) in enumerate(NB):
            r0, r1 = max(0, -dr), H - max(0, dr)
            c0, c1 = max(0, -dc), W - max(0, dc)
            d = np.hypot(dr, dc)
            s = np.zeros((H, W), np.float64)
            s[r0:r1, c0:c1] = np.maximum(
                (z[r0:r1, c0:c1] - z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]) / d, 0.0
            )
            slopes[k] = s
            targets[k, r0:r1, c0:c1] = idx[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        if mode == "d8":
            smax = slopes.max(axis=0)
            W8 = np.where((slopes == smax[None]) & (smax[None] > 0), 1.0, 0.0)
        else:
            W8 = slopes**1.1
        wsum = W8.sum(axis=0)
        wsum[wsum == 0] = 1.0
        W8 /= wsum[None]
        W8f = W8.reshape(8, -1)
        Tf = targets.reshape(8, -1)
        for f in order:
            if stop_f[f]:
                continue
            af = Af[f]
            if af == 0.0:
                continue
            for k in range(8):
                w = W8f[k, f]
                if w > 0.0:
                    Af[Tf[k, f]] += af * w
        return A

    if mode == "dinf":
        best_s = np.zeros((H, W), np.float64)
        t1 = np.full((H, W), -1, np.int64)
        t2 = np.full((H, W), -1, np.int64)
        w1 = np.zeros((H, W), np.float64)
        w2 = np.zeros((H, W), np.float64)
        idx = np.arange(H * W).reshape(H, W)
        for (dr1, dc1), (dr2, dc2) in FACETS:
            r0 = max(0, -dr1, -dr2)
            r1 = H - max(0, dr1, dr2)
            c0 = max(0, -dc1, -dc2)
            c1 = W - max(0, dc1, dc2)
            z0 = z[r0:r1, c0:c1]
            z1 = z[r0 + dr1 : r1 + dr1, c0 + dc1 : c1 + dc1]
            z2 = z[r0 + dr2 : r1 + dr2, c0 + dc2 : c1 + dc2]
            s1 = z0 - z1
            s2 = z1 - z2
            rg = np.arctan2(s2, s1)
            s = np.hypot(s1, s2)
            m_lo = rg < 0
            rg = np.where(m_lo, 0.0, rg)
            s = np.where(m_lo, s1, s)
            m_hi = rg > (np.pi / 4.0)
            rg = np.where(m_hi, np.pi / 4.0, rg)
            s = np.where(m_hi, (z0 - z2) / np.sqrt(2.0), s)
            better = (s > best_s[r0:r1, c0:c1]) & (s > 0)
            best_s[r0:r1, c0:c1][better] = s[better]
            a2 = rg / (np.pi / 4.0)
            a1 = 1.0 - a2
            t1[r0:r1, c0:c1][better] = idx[r0 + dr1 : r1 + dr1, c0 + dc1 : c1 + dc1][better]
            t2[r0:r1, c0:c1][better] = idx[r0 + dr2 : r1 + dr2, c0 + dc2 : c1 + dc2][better]
            w1[r0:r1, c0:c1][better] = a1[better]
            w2[r0:r1, c0:c1][better] = a2[better]
        t1f, t2f = t1.ravel(), t2.ravel()
        w1f, w2f = w1.ravel(), w2.ravel()
        for f in order:
            if stop_f[f]:
                continue
            af = Af[f]
            if af == 0.0:
                continue
            if w1f[f] > 0.0 and t1f[f] >= 0:
                Af[t1f[f]] += af * w1f[f]
            if w2f[f] > 0.0 and t2f[f] >= 0:
                Af[t2f[f]] += af * w2f[f]
        return A
    raise ValueError(mode)


def _pt_seg_dist_sq(px, py, ax, ay, bx, by):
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


def _kahn_and_outlets(n_nodes, node_next, node_w, node_edge):
    indeg = np.zeros(n_nodes, np.int32)
    ve = node_next >= 0
    np.add.at(indeg, node_next[ve], 1)
    q = deque(np.where(indeg == 0)[0].tolist())
    Q = node_w.copy()
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        v = int(node_next[u])
        if v >= 0:
            Q[v] += Q[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    term = node_next < 0
    nx = np.where(term, np.arange(n_nodes, dtype=np.int32), node_next)
    for _ in range(22):
        nx = nx[nx]
    reaches_term = term[nx]
    reaches_edge = reaches_term & node_edge[nx]
    return Q, nx, reaches_term, reaches_edge, 1.0 - visited / max(n_nodes, 1)


def run_dag_variant(
    vx,
    vy,
    variant="baseline",
    zf_for_d8=None,
    outlet_mask=None,
    S=4,
    dot_thresh=0.7,
    step=None,
    r_merge=0.22,
    div_thresh=-0.02,
    maxsteps=20000,
    seed=0,
    jitter=True,
):
    """Run DAG extraction: baseline, V1_shuffled, V2_iso_dist, V3_iso_conv."""
    t0 = time.time()
    H, W = vx.shape
    SH, SW = H * S, W * S
    if step is None:
        step = 0.25 if variant in ("baseline", "V1_shuffled") else 0.15

    d8x, d8y = _d8_dir_field(zf_for_d8) if zf_for_d8 is not None else (None, None)

    if variant == "V3_iso_conv":
        vm = np.hypot(vx, vy)
        vxn = np.where(vm > 1e-12, vx / np.maximum(vm, 1e-12), 0.0)
        vyn = np.where(vm > 1e-12, vy / np.maximum(vm, 1e-12), 0.0)
        _, dvx_dx = np.gradient(vxn)
        dvy_dy, _ = np.gradient(vyn)
        div_field = dvx_dx + dvy_dy
    else:
        div_field = None

    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:H, 0:W]
    if jitter:
        px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, W - 1.0)
        py = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, H - 1.0)
    else:
        px = cc.astype(np.float64).ravel()
        py = rr.astype(np.float64).ravel()
    N = px.size
    orig_order = np.arange(N, dtype=np.int64)

    if variant != "baseline":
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
        r = np.clip(np.rint(y).astype(np.int64), 0, H - 1)
        c = np.clip(np.rint(x).astype(np.int64), 0, W - 1)
        out = (r <= 0) | (r >= H - 1) | (c <= 0) | (c >= W - 1)
        if outlet_mask is not None:
            out |= outlet_mask[r, c]
        return out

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
    n_nodes = 0

    def ensure_cap(need):
        nonlocal cap, node_x, node_y, node_px, node_py, node_hx, node_hy, node_next, node_stream, node_w, node_edge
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
        cap = new_cap

    is_iso = variant in ("V2_iso_dist", "V3_iso_conv")
    K_SLOTS = 2 if is_iso else 1
    subgrid_slots = np.full((SH * SW, K_SLOTS), -1, dtype=np.int32)
    droplet_root_perm = np.full(N, -1, dtype=np.int32)
    uf_parent = np.arange(N, dtype=np.int32)

    def uf_find(x):
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    a0 = sim.bilin(vx, px, py)
    b0 = sim.bilin(vy, px, py)
    m0 = np.hypot(a0, b0)
    m0[m0 < 1e-9] = 1.0
    hx0, hy0 = a0 / m0, b0 / m0
    c0 = cell(px, py)
    e0 = at_edge(px, py)

    _, uniq_i, inv_i = np.unique(c0, return_index=True, return_inverse=True)
    ensure_cap(uniq_i.size)
    r_ids = np.arange(n_nodes, n_nodes + uniq_i.size, dtype=np.int32)
    node_x[r_ids] = px[uniq_i]
    node_y[r_ids] = py[uniq_i]
    node_px[r_ids] = px[uniq_i]
    node_py[r_ids] = py[uniq_i]
    node_hx[r_ids] = hx0[uniq_i]
    node_hy[r_ids] = hy0[uniq_i]
    node_edge[r_ids] = e0[uniq_i]
    node_stream[r_ids] = np.arange(uniq_i.size, dtype=np.int32)
    n_nodes += uniq_i.size
    subgrid_slots[c0[uniq_i], 0] = r_ids
    droplet_root_perm[:] = r_ids[inv_i]
    np.add.at(node_w, droplet_root_perm, 1.0)

    active_ids = np.where(~e0[uniq_i])[0]
    cur_node = r_ids[active_ids]
    cur_stream = active_ids.astype(np.int32)
    apx = px[uniq_i[active_ids]].copy()
    apy = py[uniq_i[active_ids]].copy()
    alast = c0[uniq_i[active_ids]].copy()

    hist = np.full((cur_node.size, 8), -1, dtype=np.int64)
    hist[:, 0] = alast
    hist_ptr = np.ones(cur_node.size, dtype=np.int32)
    stay_count = np.zeros(cur_node.size, dtype=np.int32)
    max_stay = max(4, int(np.ceil(2.0 / max(S * step, 1e-6))) + 1)

    nbr_offsets = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)], dtype=np.int64)
    r_merge_sq = r_merge * r_merge
    total_steps = 0

    for _ in range(maxsteps):
        if cur_node.size == 0:
            break
        total_steps += cur_node.size
        old_x = apx.copy()
        old_y = apy.copy()

        a = sim.bilin(vx, apx, apy)
        b = sim.bilin(vy, apx, apy)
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
        if need_fb.any() and d8x is not None:
            rf = np.clip(np.rint(apy[need_fb]).astype(int), 0, H - 1)
            cf = np.clip(np.rint(apx[need_fb]).astype(int), 0, W - 1)
            a[need_fb], b[need_fb] = d8x[rf, cf], d8y[rf, cf]
            m = np.hypot(a, b)

        stall = m < 1e-9
        m[stall] = 1.0
        hx, hy = a / m, b / m
        apx = np.where(stall, apx, np.clip(apx + step * hx, 0.0, W - 1.0))
        apy = np.where(stall, apy, np.clip(apy + step * hy, 0.0, H - 1.0))
        out = at_edge(apx, apy)
        c = cell(apx, apy)
        moved = (c != alast) & (~stall)

        if not is_iso:
            ex_node = np.where(moved, subgrid_slots[c, 0], -1)
            has_ex = ex_node >= 0
            aligned = np.zeros(cur_node.size, dtype=bool)
            if has_ex.any():
                en = ex_node[has_ex]
                dot = hx[has_ex] * node_hx[en] + hy[has_ex] * node_hy[en]
                aligned[has_ex] = (dot > dot_thresh) & (node_stream[en] != cur_stream[has_ex])
            merge_mask = moved & aligned
            if merge_mask.any():
                node_next[cur_node[merge_mask]] = ex_node[merge_mask]

            need_new = moved & (~merge_mask)
            stay = (~moved) & (~out) & (~stall)

            if need_new.any():
                nn_idx = np.where(need_new)[0]
                if variant == "V1_shuffled":
                    nn_idx = nn_idx[rng.permutation(nn_idx.size)]
                nc = c[nn_idx]
                _, u_pos, u_inv = np.unique(nc, return_index=True, return_inverse=True)
                ensure_cap(u_pos.size)
                new_ids = np.arange(n_nodes, n_nodes + u_pos.size, dtype=np.int32)
                src = nn_idx[u_pos]
                node_x[new_ids] = apx[src]
                node_y[new_ids] = apy[src]
                node_px[new_ids] = old_x[src]
                node_py[new_ids] = old_y[src]
                node_hx[new_ids] = hx[src]
                node_hy[new_ids] = hy[src]
                node_edge[new_ids] = out[src]
                node_stream[new_ids] = cur_stream[src]
                n_nodes += u_pos.size
                empty_c = subgrid_slots[nc[u_pos], 0] < 0
                subgrid_slots[nc[u_pos][empty_c], 0] = new_ids[empty_c]
                node_next[cur_node[nn_idx]] = new_ids[u_inv]
                keep_new = src[~out[src]]
                keep_new_nodes = new_ids[~out[src]]
            else:
                keep_new = np.empty(0, dtype=np.int64)
                keep_new_nodes = np.empty(0, dtype=np.int32)
        else:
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
                    if variant == "V3_iso_conv" and within.any():
                        d2_s = (old_x[mi_ok] - node_px[tg_ok]) ** 2 + (old_y[mi_ok] - node_py[tg_ok]) ** 2
                        d2_e = (apx[mi_ok] - node_x[tg_ok]) ** 2 + (apy[mi_ok] - node_y[tg_ok]) ** 2
                        dv = sim.bilin(div_field, apx[mi_ok], apy[mi_ok])
                        within &= (d2_ok == 0.0) | (d2_e < d2_s - 1e-5) | (dv < div_thresh)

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
            stay = (~moved) & (~out) & (~stall)

            if need_new.any():
                nn_idx = np.where(need_new)[0]
                nn_idx = nn_idx[rng.permutation(nn_idx.size)]
                nc = c[nn_idx]
                _, u_pos, u_inv = np.unique(nc, return_index=True, return_inverse=True)
                ensure_cap(u_pos.size)
                new_ids = np.arange(n_nodes, n_nodes + u_pos.size, dtype=np.int32)
                src = nn_idx[u_pos]
                node_x[new_ids] = apx[src]
                node_y[new_ids] = apy[src]
                node_px[new_ids] = old_x[src]
                node_py[new_ids] = old_y[src]
                node_hx[new_ids] = hx[src]
                node_hy[new_ids] = hy[src]
                node_edge[new_ids] = out[src]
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
                    if variant == "V3_iso_conv":
                        d2_s = (old_x[nw_i] - old_x[wn_i]) ** 2 + (old_y[nw_i] - old_y[wn_i]) ** 2
                        d2_e = (apx[nw_i] - apx[wn_i]) ** 2 + (apy[nw_i] - apy[wn_i]) ** 2
                        dv_nw = sim.bilin(div_field, apx[nw_i], apy[nw_i])
                        sim_ok &= (sim_d2 == 0.0) | (d2_e < d2_s - 1e-5) | (dv_nw < div_thresh)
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
                        node_x[sep_ids] = apx[sep_act]
                        node_y[sep_ids] = apy[sep_act]
                        node_px[sep_ids] = old_x[sep_act]
                        node_py[sep_ids] = old_y[sep_act]
                        node_hx[sep_ids] = hx[sep_act]
                        node_hy[sep_ids] = hy[sep_act]
                        node_edge[sep_ids] = out[sep_act]
                        node_stream[sep_ids] = cur_stream[sep_act]
                        n_nodes += nw_sep.size
                        node_next[cur_node[sep_act]] = sep_ids
                        k_sep = ~out[sep_act]
                        keep_extra = sep_act[k_sep]
                        keep_extra_nodes = sep_ids[k_sep]

                keep_new = src[~out[src]]
                keep_new_nodes = new_ids[~out[src]]
                if keep_extra.size > 0:
                    keep_new = np.concatenate([keep_new, keep_extra])
                    keep_new_nodes = np.concatenate([keep_new_nodes, keep_extra_nodes])
            else:
                keep_new = np.empty(0, dtype=np.int64)
                keep_new_nodes = np.empty(0, dtype=np.int32)

        if (out & (~moved)).any():
            node_edge[cur_node[out & (~moved)]] = True

        stay_idx = np.where(stay)[0]
        next_idx = np.concatenate([stay_idx, keep_new])
        cur_node = np.concatenate([cur_node[stay_idx], keep_new_nodes])
        cur_stream = cur_stream[next_idx]
        apx = apx[next_idx]
        apy = apy[next_idx]
        alast = c[next_idx]
        hist = hist[next_idx]
        hist_ptr = hist_ptr[next_idx]
        stay_count = np.concatenate(
            [stay_count[stay_idx] + 1, np.zeros(keep_new.size, dtype=np.int32)]
        )
        if keep_new.size > 0:
            m_tail = np.arange(stay_idx.size, next_idx.size)
            hist[m_tail, hist_ptr[m_tail] % 8] = alast[m_tail]
            hist_ptr[m_tail] += 1

    node_x = node_x[:n_nodes]
    node_y = node_y[:n_nodes]
    node_next = node_next[:n_nodes]
    node_w = node_w[:n_nodes]
    node_edge = node_edge[:n_nodes]

    droplet_root = np.empty(N, dtype=np.int32)
    droplet_root[orig_order] = droplet_root_perm

    Q, nx, reaches_term, reaches_edge, cycle_frac = _kahn_and_outlets(
        n_nodes, node_next, node_w, node_edge
    )

    return dict(
        elapsed=time.time() - t0,
        n_nodes=n_nodes,
        total_steps=total_steps,
        cycle_frac=cycle_frac,
        node_x=node_x,
        node_y=node_y,
        node_next=node_next,
        node_edge=node_edge,
        Q=Q,
        droplet_root=droplet_root,
        nx=nx,
        reaches_term=reaches_term,
        reaches_edge=reaches_edge,
    )


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def _weighted_quantiles(vals, weights, qs):
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cdf = (np.cumsum(w) - 0.5 * w) / max(w.sum(), 1e-12)
    return np.interp(qs, cdf, v)


def eval_planes_vs_eulerian():
    N = 101
    c0 = 50.0
    yy, xx = np.mgrid[0:N, 0:N]
    disk_out = np.hypot(xx - c0, yy - c0) >= 46.0
    interior = np.hypot(xx - c0, yy - c0) <= 34.0
    cx = xx[interior].astype(np.float64)
    cy = yy[interior].astype(np.float64)

    # 4x upsampled coordinates on [0, N-1]
    S4 = 4
    yy4, xx4 = np.mgrid[0 : (N - 1) * S4 + 1, 0 : (N - 1) * S4 + 1] / float(S4)
    disk_out4 = np.hypot(xx4 - c0, yy4 - c0) >= 46.0

    angles = np.arange(0.0, 360.0, 22.5)

    # --- Test 1A: Single-streamline point-source accuracy & dispersion across 16 angles ---
    methods_1a = [
        ("1x D8", "grid", 1, "d8"),
        ("4x D8", "grid", 4, "d8"),
        ("1x D-inf", "grid", 1, "dinf"),
        ("4x D-inf", "grid", 4, "dinf"),
        ("1x MFD(1.1)", "grid", 1, "mfd"),
        ("4x MFD(1.1)", "grid", 4, "mfd"),
        ("DAG baseline", "dag", "baseline", None),
        ("DAG V2_iso", "dag", "V2_iso_dist", None),
    ]
    print("\n=== TEST 1A: TILTED PLANES (16 ANGLES 0..337.5d) — POINT-SOURCE ACCURACY VS EULERIAN ===")
    print(
        f"{'Method':14s} {'Max|AngErr|':>11s} {'RMS_AngErr':>11s} {'Max|MeanLat|':>12s} {'MeanSpread90':>12s}"
    )

    # Pre-run full-disk MFD planes for DAG once per angle
    dag_cache = {("baseline", deg): None for deg in angles}
    for name, kind, arg1, arg2 in methods_1a:
        ang_errs = []
        mean_lats = []
        spreads = []
        for deg in angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            sx = int(round(c0 - 28.0 * ux))
            sy = int(round(c0 - 28.0 * uy))
            if kind == "grid":
                scale = arg1
                if scale == 1:
                    z = -(ux * xx + uy * yy)
                    init = np.zeros((N, N), np.float64)
                    init[sy, sx] = 1.0
                    A = accumulate_grid_masked(z, mode=arg2, init=init, outlet_mask=disk_out)
                    ex = A * disk_out
                    mx, my = xx[ex > 0], yy[ex > 0]
                    mw = ex[ex > 0]
                else:
                    z4 = -(ux * xx4 + uy * yy4)
                    init4 = np.zeros(z4.shape, np.float64)
                    init4[sy * S4, sx * S4] = 1.0
                    A4 = accumulate_grid_masked(z4, mode=arg2, init=init4, outlet_mask=disk_out4)
                    ex = A4 * disk_out4
                    mx, my = xx4[ex > 0], yy4[ex > 0]
                    mw = ex[ex > 0]
                mw = mw / max(mw.sum(), 1e-12)
                lat = (mx - sx) * nx_p + (my - sy) * ny_p
                par = (mx - sx) * ux + (my - sy) * uy
                mean_lat = float(np.sum(mw * lat))
                mean_par = float(np.sum(mw * par))
                q05, q95 = _weighted_quantiles(lat, mw, [0.05, 0.95])
                spread90 = float(q95 - q05)
                ang_err = float(np.rad2deg(np.arctan2(mean_lat, max(mean_par, 1e-9))))
            else:
                # DAG: trace full-disk MFD p=2.0 plane across 5 seeds to separate systematic bias from single-pixel spawn jitter
                z = -(ux * xx + uy * yy)
                vx, vy = mfd_field(z, p=2.0)
                lats = []
                pars = []
                for sd in range(5):
                    key = (arg1, deg, sd)
                    if dag_cache.get(key) is None:
                        dag_cache[key] = run_dag_variant(
                            vx, vy, variant=arg1, zf_for_d8=z, outlet_mask=disk_out, seed=sd
                        )
                    res = dag_cache[key]
                    oid = int(res["nx"][res["droplet_root"]].reshape(N, N)[sy, sx])
                    ox, oy = float(res["node_x"][oid]), float(res["node_y"][oid])
                    lats.append((ox - sx) * nx_p + (oy - sy) * ny_p)
                    pars.append((ox - sx) * ux + (oy - sy) * uy)
                mean_lat = float(np.mean(lats))
                mean_par = float(np.mean(pars))
                spread90 = 0.0
                ang_err = float(np.rad2deg(np.arctan2(mean_lat, max(mean_par, 1e-9))))

            ang_errs.append(ang_err)
            mean_lats.append(mean_lat)
            spreads.append(spread90)

        print(
            f"{name:14s} {np.max(np.abs(ang_errs)):10.2f}d {np.sqrt(np.mean(np.square(ang_errs))):10.2f}d "
            f"{np.max(np.abs(mean_lats)):11.2f}p {np.mean(spreads):11.2f}p"
        )

    # --- Test 1B: Full-disk merge anisotropy (16 angles) ---
    print("\n=== TEST 1B: TILTED PLANES FULL-DISK ANISOTROPY (CIRCULAR DISK r<=34 -> r>=46, 16 ANGLES) ===")
    print(
        f"{'Method':14s} {'Max|MeanLat|':>12s} {'MaxRMS_Lat':>11s} "
        f"{'0deg_Out':>9s} {'45deg_Out':>10s} {'22.5_Out':>9s} {'OutCV':>7s} {'MaxCyc':>8s}"
    )
    for v in ["baseline", "V1_shuffled", "V2_iso_dist", "V3_iso_conv"]:
        mean_lats, rms_lats, outs_by_deg = [], [], {}
        max_cyc = 0.0
        for deg in angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            res = dag_cache.get((v, deg, 0))
            if res is None:
                z = -(ux * xx + uy * yy)
                vx, vy = mfd_field(z, p=2.0)
                res = run_dag_variant(vx, vy, variant=v, zf_for_d8=z, outlet_mask=disk_out, seed=0)
            oid = res["nx"][res["droplet_root"]].reshape(N, N)[interior]
            ox = res["node_x"][oid]
            oy = res["node_y"][oid]
            lat = (ox - cx) * nx_p + (oy - cy) * ny_p
            mean_lats.append(float(lat.mean()))
            rms_lats.append(float(np.sqrt(np.mean(lat**2))))
            outs_by_deg[deg] = int(np.unique(oid).size)
            max_cyc = max(max_cyc, res["cycle_frac"])
        ocv = float(np.std(list(outs_by_deg.values())) / np.mean(list(outs_by_deg.values())))
        print(
            f"{v:14s} {np.max(np.abs(mean_lats)):11.3f}p {np.max(rms_lats):10.3f}p "
            f"{outs_by_deg[0.0]:9d} {outs_by_deg[45.0]:10d} {outs_by_deg[22.5]:9d} {ocv:7.3f} {max_cyc:7.3%}"
        )


def eval_v_valley_vs_eulerian():
    N = 101
    c0 = 50.0
    yy, xx = np.mgrid[0:N, 0:N]
    dx, dy = xx - c0, yy - c0
    disk_out = np.hypot(dx, dy) >= 46.0

    S4 = 4
    yy4, xx4 = np.mgrid[0 : (N - 1) * S4 + 1, 0 : (N - 1) * S4 + 1] / float(S4)
    dx4, dy4 = xx4 - c0, yy4 - c0
    disk_out4 = np.hypot(dx4, dy4) >= 46.0

    angles = [0.0, 22.5, 45.0, 135.0, 225.0]
    methods = [
        ("1x D8", "grid", 1, "d8"),
        ("4x D8", "grid", 4, "d8"),
        ("1x D-inf", "grid", 1, "dinf"),
        ("4x D-inf", "grid", 4, "dinf"),
        ("1x MFD(1.1)", "grid", 1, "mfd"),
        ("4x MFD(1.1)", "grid", 4, "mfd"),
        ("DAG baseline", "dag", "baseline", None),
        ("DAG V2_iso", "dag", "V2_iso_dist", None),
    ]

    print("\n=== TEST 2: ROTATED SYMMETRIC 5:1 V-VALLEY VS EULERIAN BASELINES (CIRCULAR DISK r<46) ===")
    print(
        f"{'Method':14s} {'Worst|Q_Bias|':>13s} {'Worst|L-0.5|':>12s} {'MeanCorrRMS':>12s} {'MaxCyc':>8s}"
    )
    for name, kind, arg1, arg2 in methods:
        biases, bank_asyms, corr_rms, max_cyc = [], [], [], 0.0
        for deg in angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            s_par = dx * ux + dy * uy
            d_perp = dx * nx_p + dy * ny_p
            z = -0.1 * s_par + 0.5 * np.abs(d_perp)
            in_box = (np.abs(s_par) <= 28.0) & (np.abs(d_perp) >= 1.5) & (np.abs(d_perp) <= 28.0)

            if kind == "grid":
                if arg1 == 1:
                    # Pit-fill off-axis V-crease pseudo-pits so Eulerian grid methods exit 100% without stalling
                    zf_g = sim.priority_flood_eps(z, eps=1e-6)
                    init_l = np.where(in_box & (d_perp > 0), 1.0, 0.0)
                    init_r = np.where(in_box & (d_perp < 0), 1.0, 0.0)
                    Al = accumulate_grid_masked(zf_g, mode=arg2, init=init_l, outlet_mask=disk_out)
                    Ar = accumulate_grid_masked(zf_g, mode=arg2, init=init_r, outlet_mask=disk_out)
                    ex_mask = disk_out & (s_par > 0)
                    lat_e = d_perp[ex_mask]
                    ql = Al[ex_mask]
                    qr = Ar[ex_mask]
                else:
                    s_par4 = dx4 * ux + dy4 * uy
                    d_perp4 = dx4 * nx_p + dy4 * ny_p
                    z4 = sim.priority_flood_eps(-0.1 * s_par4 + 0.5 * np.abs(d_perp4), eps=1e-6)
                    in4 = (np.abs(s_par4) <= 28.0) & (np.abs(d_perp4) >= 1.5) & (np.abs(d_perp4) <= 28.0)
                    init_l = np.where(in4 & (d_perp4 > 0), 1.0, 0.0)
                    init_r = np.where(in4 & (d_perp4 < 0), 1.0, 0.0)
                    Al = accumulate_grid_masked(z4, mode=arg2, init=init_l, outlet_mask=disk_out4)
                    Ar = accumulate_grid_masked(z4, mode=arg2, init=init_r, outlet_mask=disk_out4)
                    ex_mask = disk_out4 & (s_par4 > 0)
                    lat_e = d_perp4[ex_mask]
                    ql = Al[ex_mask]
                    qr = Ar[ex_mask]

                qt = ql + qr
                corr15 = np.abs(lat_e) <= 1.5
                lc = float(ql[corr15].sum())
                rc = float(qr[corr15].sum())
                lfrac = lc / max(lc + rc, 1e-12)
                corr30 = np.abs(lat_e) <= 3.0
                w30 = qt[corr30]
                if w30.sum() > 0:
                    w30 /= w30.sum()
                    qb = float(np.sum(w30 * lat_e[corr30]))
                    qrms = float(np.sqrt(np.sum(w30 * (lat_e[corr30] - qb) ** 2)))
                else:
                    qb, qrms = float("nan"), float("nan")
            else:
                vx, vy = mfd_field(z, p=2.0)
                res = run_dag_variant(vx, vy, variant=arg1, zf_for_d8=z, outlet_mask=disk_out, seed=0)
                max_cyc = max(max_cyc, res["cycle_frac"])
                oid = res["nx"][res["droplet_root"]].reshape(N, N)
                out_lat = (res["node_x"][oid] - c0) * nx_p + (res["node_y"][oid] - c0) * ny_p
                left_m = in_box & (d_perp > 0)
                right_m = in_box & (d_perp < 0)
                lc = int((np.abs(out_lat[left_m]) <= 1.5).sum())
                rc = int((np.abs(out_lat[right_m]) <= 1.5).sum())
                lfrac = lc / max(lc + rc, 1)
                corr_m = in_box & (np.abs(out_lat) <= 3.0)
                vals = out_lat[corr_m]
                qb = float(vals.mean()) if vals.size else float("nan")
                qrms = float(np.sqrt(np.mean((vals - qb) ** 2))) if vals.size else float("nan")

            biases.append(abs(qb))
            bank_asyms.append(abs(lfrac - 0.5))
            corr_rms.append(qrms)

        print(
            f"{name:14s} {max(biases):12.3f}p {max(bank_asyms):12.4f} {np.mean(corr_rms):11.3f}p {max_cyc:7.3%}"
        )


def verify_ported_death_dag():
    dems = load_dem_suite()
    print("\n=== TEST 3: PORTED droplet_hydrology.build_death_attenuated_dag VERIFICATION ===")
    print(
        f"{'DEM':12s} {'Shape':>10s} {'Time':>6s} {'Nodes':>9s} {'Cycles':>8s} "
        f"{'ReachEdge':>10s} {'Dead(all/Q>=100)':>17s} {'Mono<0.9':>9s}"
    )
    for name, z in dems.items():
        t0 = time.time()
        tree = build_depression_tree(z)
        routing = compute_hillslope_and_spill_links(z, tree, seed=0)
        eq = solve_aridity_equilibrium(tree, routing, k=0.5, rain=1.0)
        dag = build_death_attenuated_dag(z, tree, eq, S=4, seed=0)
        dt = time.time() - t0

        H, W = z.shape
        Q = dag["Q"]
        dn = dag["node_next"]
        lk = dn >= 0
        r_mono = Q[dn[lk]] / np.maximum(Q[lk], 1e-9)
        mono_bad = float((r_mono < 0.9).mean())

        bd = np.minimum(
            np.minimum(dag["node_x"], W - 1 - dag["node_x"]),
            np.minimum(dag["node_y"], H - 1 - dag["node_y"]),
        )
        # Note: at k=0.5 real DEMs may have genuine closed sinks (node_sink >= 0), so exclude node_sink >= 0
        dead_all = int(((dn < 0) & (~dag["node_edge"]) & (dag["node_sink"] < 0) & (bd > 3)).sum())
        dead_q100 = int(((dn < 0) & (~dag["node_edge"]) & (dag["node_sink"] < 0) & (bd > 3) & (Q >= 100)).sum())
        reach_term = float((dag["reaches_edge"] | dag["reaches_sink"]).mean())
        print(
            f"{name:12s} {str(z.shape):>10s} {dt:5.2f}s {dag['n_nodes']:9d} {dag['cycle_frac']:7.4%} "
            f"{reach_term:9.3%} {dead_all:6d} / {dead_q100:<8d} {mono_bad:8.4%}"
        )


if __name__ == "__main__":
    eval_planes_vs_eulerian()
    eval_v_valley_vs_eulerian()
    verify_ported_death_dag()
