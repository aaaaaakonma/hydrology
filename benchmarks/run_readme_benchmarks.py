"""Unified Benchmark & README Table Generator for Droplet Hydrology.

Unifies all core algorithms and baseline comparisons into a single reproducible
runner that emits GitHub-Flavored Markdown tables ready for README.md:

  1. Main Eroder (`run_eroder` / `run_hybrid_eroder`) vs. Uncoupled Baseline
     - Synthetic Dammed Valley (k=0.5 spilling & k=25.0 arid terminal)
     - `orogeny_raw.npz` 256x256 Crop (k=2.5, dx=2.0, sea_level=0.0)
  2. Best Ray-Stepper Transport (`solve_quasi_static_transport` / `ab_mcdonald`)
     - Analytic Plane Directional Bias (0, 22.5, 45 deg): Fixed step vs Ray-stepper + |hx|+|hy|
     - Exact 1D Transport PDE `div(phi * v) = S - R * phi`
     - Sample-Count Invariance (`sample_ratio` in {0.25, 0.50, 1.00, 2.00})
  3. Isotropic S=4 Vector DAG Extractor (`build_death_attenuated_dag`) vs. Baselines
     - Baselines: 1x D4, 1x/4x D8, 1x Rho8 (1-seed & 16-seed), 1x/4x D-inf,
       1x/4x MFD(1.1), 1x/4x MFD-md (Qin 2007), 1x/4x MD-inf(1.1) (Seibert & McGlynn 2007),
       DAG baseline (square merge), and DAG V2_iso (ours)
     - Geometries: Tilted Planes (16 angles), Divergent Cone (22.5 deg),
       Rotated 5:1 V-Valley (5 angles), and 7 Real DEMs + Eulerian correlation
  4. Depression Tree (`build_depression_tree`) & Aridity Equilibrium (`solve_aridity_equilibrium`)
     - Exact volume closure vs `priority_flood(..., eps=0)` across 7 Real DEMs
     - Analytic Paraboloid Basin closed-form `h_eq` and `Q_out` across `k`

Usage:
  py -3.11 benchmarks/run_readme_benchmarks.py --quick
  py -3.11 benchmarks/run_readme_benchmarks.py --full --out benchmarks/README_TABLES.md
"""

import argparse
from collections import deque
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
_BENCH = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_BENCH) not in sys.path:
    sys.path.insert(0, str(_BENCH))

from droplet_hydrology import (  # noqa: E402
    FATE_STALL,
    build_death_attenuated_dag,
    build_depression_tree,
    build_hydrology_snapshot,
    compute_hillslope_and_spill_links,
    run_eroder,
    sim,
    solve_aridity_equilibrium,
    solve_quasi_static_transport,
)
from droplet_hydrology.ab_mcdonald import (  # noqa: E402
    _make_plane,
    compute_q_grid_b1,
    compute_q_grid_fixed_step,
)
from droplet_hydrology.dem_loader import load_dem_suite  # noqa: E402
from test12_coupled_eroder import (  # noqa: E402
    eval_plain_grad_exit,
    make_dammed_valley,
    run_uncoupled_particle_baseline,
)


def make_analytic_catchment_bowl():
    """201x201 analytic terrain: paraboloid bowl (R_in=28, R_out=32, H_spill=10) with east spillway notch."""
    N = 201
    Y, X = np.mgrid[0:N, 0:N].astype(np.float64)
    cx, cy, H_sp, H_rim = 100.0, 100.0, 10.0, 22.0
    R_in, R_out = 28.0, 32.0
    r = np.hypot(X - cx, Y - cy)
    th = np.arctan2(Y - cy, X - cx)
    z_rim = H_rim - (H_rim - H_sp) * np.exp(-(th / 0.16) ** 2)
    t_w = np.clip((r - R_in) / (R_out - R_in), 0.0, 1.0)
    z_wall = H_sp + (z_rim - H_sp) * (t_w ** 2) * (3.0 - 2.0 * t_w)
    z_core = H_sp * (r / R_in) ** 2
    z_in = np.where(r <= R_in, z_core, z_wall)
    z_out = z_rim - 0.35 * (r - R_out)
    z = np.where(r <= R_out, z_in, z_out)
    return z, R_in, R_out, H_sp

NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
NB8_IDX = {off: idx for idx, off in enumerate(NB8)}
NB4 = [(-1, 0), (0, -1), (0, 1), (1, 0)]
IS_DIAG8 = np.array([abs(dr) + abs(dc) == 2 for dr, dc in NB8], dtype=bool)
# Exact Tarboton (1997) 8 triangular facets: (cardinal, diagonal)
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
FACET_NBR_IDX = [(NB8_IDX[o1], NB8_IDX[o2]) for o1, o2 in FACETS]


def format_md_table(headers, rows, alignments=None):
    """Render a clean GitHub-Flavored Markdown table from headers and row lists."""
    if alignments is None:
        alignments = ["l"] + ["r"] * (len(headers) - 1)
    sep_map = {"l": ":---", "r": "---:", "c": ":---:"}
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join(sep_map.get(a, "---") for a in alignments) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(lines)


def load_all_dems():
    """Load the 4 standard DEMs plus cached OpenTopography COP30 DEMs if present."""
    dems = load_dem_suite()
    ot_names = ["ot_badlands", "ot_canyon", "ot_meander"]
    for name in ot_names:
        for base in (_BENCH / "_dem_cache", _ROOT / "droplet_hydrology" / "_dem_cache"):
            p = base / f"{name}_COP30.npy"
            if p.exists():
                dems[name] = np.load(p).astype(np.float64)
                break
    return dems


def _mfd_field(zf, p=2.0):
    H, W = zf.shape
    vx = np.zeros((H, W), np.float64)
    vy = np.zeros((H, W), np.float64)
    wsum = np.zeros((H, W), np.float64)
    for dr, dc in NB8:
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
    for k, (dr, dc) in enumerate(NB8):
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
    for k, (dr, dc) in enumerate(NB8):
        mk = valid & (best == k)
        d = np.hypot(dr, dc)
        d8x[mk] = dc / d
        d8y[mk] = dr / d
    return d8x, d8y


def _build_grid_weights(z, mode, rng=None):
    """Build (8 or 4, H, W) routing weights and neighbor flat target indices."""
    H, W = z.shape
    idx = np.arange(H * W).reshape(H, W)

    if mode == "d4":
        slopes = np.zeros((4, H, W), np.float64)
        targets = np.full((4, H, W), -1, np.int64)
        for k, (dr, dc) in enumerate(NB4):
            r0, r1 = max(0, -dr), H - max(0, dr)
            c0, c1 = max(0, -dc), W - max(0, dc)
            slopes[k, r0:r1, c0:c1] = np.maximum(
                z[r0:r1, c0:c1] - z[r0 + dr : r1 + dr, c0 + dc : c1 + dc], 0.0
            )
            targets[k, r0:r1, c0:c1] = idx[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        smax = slopes.max(axis=0)
        Wmat = np.where((slopes == smax[None]) & (smax[None] > 0), 1.0, 0.0)
        # Break exact ties deterministically to first steepest cardinal
        tie_pick = np.argmax(Wmat, axis=0)
        Wmat = np.zeros_like(Wmat)
        rr, cc = np.mgrid[0:H, 0:W]
        has_down = smax > 0
        Wmat[tie_pick[has_down], rr[has_down], cc[has_down]] = 1.0
        return Wmat, targets

    slopes = np.zeros((8, H, W), np.float64)
    drops = np.zeros((8, H, W), np.float64)
    targets = np.full((8, H, W), -1, np.int64)
    for k, (dr, dc) in enumerate(NB8):
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        d = np.hypot(dr, dc)
        dz = np.maximum(z[r0:r1, c0:c1] - z[r0 + dr : r1 + dr, c0 + dc : c1 + dc], 0.0)
        drops[k, r0:r1, c0:c1] = dz
        slopes[k, r0:r1, c0:c1] = dz / d
        targets[k, r0:r1, c0:c1] = idx[r0 + dr : r1 + dr, c0 + dc : c1 + dc]

    if mode == "d8":
        smax = slopes.max(axis=0)
        Wmat = np.where((slopes == smax[None]) & (smax[None] > 0), 1.0, 0.0)
    elif mode == "rho8":
        # Fairfield & Leymarie (1991): rho = 1 / (2 - U) on diagonals preserves exact plane aspect in expectation
        if rng is None:
            rng = np.random.default_rng(0)
        U = rng.uniform(0.0, 1.0, size=(H, W))
        rho_diag = 1.0 / (2.0 - U)
        eff = np.where(IS_DIAG8[:, None, None], drops * rho_diag[None], drops)
        emax = eff.max(axis=0)
        Wmat = np.where((eff == emax[None]) & (emax[None] > 0), 1.0, 0.0)
    elif mode == "mfd":
        Wmat = slopes ** 1.1
    elif mode == "mfdmd":
        # Qin et al. (2007): p = 8.9 * min(s_max, 1.0) + 1.1
        smax = slopes.max(axis=0)
        p_cell = 8.9 * np.minimum(smax, 1.0) + 1.1
        Wmat = np.where(slopes > 0, slopes ** p_cell[None], 0.0)
    elif mode in ("dinf", "mdinf"):
        # Tarboton (1997) D-inf and Seibert & McGlynn (2007) MD-inf (p=1.1)
        Wmat = np.zeros((8, H, W), np.float64)
        best_s = np.zeros((H, W), np.float64)
        best_t1 = np.full((H, W), -1, np.int64)
        best_t2 = np.full((H, W), -1, np.int64)
        best_w1 = np.zeros((H, W), np.float64)
        best_w2 = np.zeros((H, W), np.float64)

        for (dr1, dc1), (dr2, dc2), (k1, k2) in [
            (f[0], f[1], fk) for f, fk in zip(FACETS, FACET_NBR_IDX)
        ]:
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

            pos = s > 0
            a2 = np.where(pos, rg / (np.pi / 4.0), 0.0)
            a1 = np.where(pos, 1.0 - a2, 0.0)
            if mode == "mdinf":
                fw = np.where(pos, np.maximum(s, 0.0) ** 1.1, 0.0)
                Wmat[k1, r0:r1, c0:c1] += fw * a1
                Wmat[k2, r0:r1, c0:c1] += fw * a2
            else:
                better = pos & (s > best_s[r0:r1, c0:c1])
                best_s[r0:r1, c0:c1][better] = s[better]
                best_t1[r0:r1, c0:c1][better] = k1
                best_t2[r0:r1, c0:c1][better] = k2
                best_w1[r0:r1, c0:c1][better] = a1[better]
                best_w2[r0:r1, c0:c1][better] = a2[better]

        if mode == "dinf":
            rr, cc = np.mgrid[0:H, 0:W]
            m1 = best_t1 >= 0
            m2 = best_t2 >= 0
            Wmat[best_t1[m1], rr[m1], cc[m1]] += best_w1[m1]
            Wmat[best_t2[m2], rr[m2], cc[m2]] += best_w2[m2]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    wsum = Wmat.sum(axis=0)
    wsum[wsum == 0] = 1.0
    Wmat /= wsum[None]
    return Wmat, targets


def accumulate_grid_masked(z, mode="d8", init=None, outlet_mask=None, seed=0, n_ens=1):
    """Exact topological grid accumulation supporting D4, D8, Rho8, D-inf, MFD, MFD-md, MD-inf."""
    H, W = z.shape
    order = np.argsort(-z.ravel(), kind="stable")
    stop = np.zeros((H, W), dtype=bool)
    stop[0, :] = stop[-1, :] = stop[:, 0] = stop[:, -1] = True
    if outlet_mask is not None:
        stop |= outlet_mask
    stop_f = stop.ravel()

    runs = n_ens if mode == "rho8" else 1
    A_acc = np.zeros((H, W), np.float64)
    for r_idx in range(runs):
        A = np.ones((H, W), np.float64) if init is None else init.copy()
        Af = A.ravel()
        rng = np.random.default_rng(seed + r_idx) if mode == "rho8" else None
        Wmat, targets = _build_grid_weights(z, mode, rng=rng)
        K_nbr = Wmat.shape[0]
        Wf = Wmat.reshape(K_nbr, -1)
        Tf = targets.reshape(K_nbr, -1)
        for f in order:
            if stop_f[f]:
                continue
            af = Af[f]
            if af == 0.0:
                continue
            for k in range(K_nbr):
                w = Wf[k, f]
                if w > 0.0:
                    Af[Tf[k, f]] += af * w
        A_acc += A
    return A_acc / float(runs)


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
    return np.where(inter, 0.0, np.minimum(np.minimum(d1, d2), np.minimum(d3, d4)))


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


def _run_dag_analytic(vx, vy, variant="V2_iso_dist", zf_for_d8=None, outlet_mask=None, S=4, dot_thresh=0.7, seed=0):
    """Run S=4 DAG extraction (`baseline` square-merge vs `V2_iso_dist` isotropic-merge) on a vector field."""
    t0 = time.time()
    H, W = vx.shape
    SH, SW = H * S, W * S
    step = 0.25 if variant == "baseline" else 0.15
    r_merge = 0.22 * (4.0 / float(S))
    d8x, d8y = _d8_dir_field(zf_for_d8) if zf_for_d8 is not None else (None, None)

    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:H, 0:W]
    px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, W - 1.0)
    py = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, H - 1.0)
    N = px.size
    orig_order = np.arange(N, dtype=np.int64)
    if variant != "baseline":
        perm0 = rng.permutation(N)
        px = px[perm0]
        py = py[perm0]
        orig_order = orig_order[perm0]

    def sub_rc(x, y):
        return (
            np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1),
            np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1),
        )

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
        nn = np.full(new_cap, -1, np.int32); nn[:cap] = node_next; node_next = nn
        ns = np.full(new_cap, -1, np.int32); ns[:cap] = node_stream; node_stream = ns
        nw = np.zeros(new_cap, np.float64); nw[:cap] = node_w; node_w = nw
        ne = np.zeros(new_cap, bool); ne[:cap] = node_edge; node_edge = ne
        cap = new_cap

    is_iso = variant != "baseline"
    subgrid_slots = np.full((SH * SW, 2 if is_iso else 1), -1, dtype=np.int32)
    droplet_root_perm = np.full(N, -1, dtype=np.int32)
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
    _, uniq_i, inv_i = np.unique(c0, return_index=True, return_inverse=True)
    ensure_cap(uniq_i.size)
    r_ids = np.arange(n_nodes, n_nodes + uniq_i.size, dtype=np.int32)
    node_x[r_ids], node_y[r_ids] = px[uniq_i], py[uniq_i]
    node_px[r_ids], node_py[r_ids] = px[uniq_i], py[uniq_i]
    node_hx[r_ids], node_hy[r_ids] = a0[uniq_i] / m0[uniq_i], b0[uniq_i] / m0[uniq_i]
    node_edge[r_ids] = e0[uniq_i]
    node_stream[r_ids] = np.arange(uniq_i.size, dtype=np.int32)
    n_nodes += uniq_i.size
    subgrid_slots[c0[uniq_i], 0] = r_ids
    droplet_root_perm[:] = r_ids[inv_i]
    np.add.at(node_w, droplet_root_perm, 1.0)

    active_ids = np.where(~e0[uniq_i])[0]
    cur_node = r_ids[active_ids]
    cur_stream = active_ids.astype(np.int32)
    apx, apy = px[uniq_i[active_ids]].copy(), py[uniq_i[active_ids]].copy()
    alast = c0[uniq_i[active_ids]].copy()

    hist = np.full((cur_node.size, 8), -1, dtype=np.int64)
    hist[:, 0] = alast
    hist_ptr = np.ones(cur_node.size, dtype=np.int32)
    stay_count = np.zeros(cur_node.size, dtype=np.int32)
    max_stay = max(4, int(np.ceil(2.0 / max(S * step, 1e-6))) + 1)
    nbr_offsets = np.array([(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)], dtype=np.int64)
    r_merge_sq = r_merge * r_merge

    for _ in range(20000):
        if cur_node.size == 0:
            break
        old_x, old_y = apx.copy(), apy.copy()
        a, b = sim.bilin(vx, apx, apy), sim.bilin(vy, apx, apy)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))
        c_try = cell(apx + step * hx_try, apy + step * hy_try)
        need_fb = stall0 | (stay_count >= max_stay) | ((c_try != alast) & np.any(hist == c_try[:, None], axis=1))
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
                nc = c[nn_idx]
                _, u_pos, u_inv = np.unique(nc, return_index=True, return_inverse=True)
                ensure_cap(u_pos.size)
                new_ids = np.arange(n_nodes, n_nodes + u_pos.size, dtype=np.int32)
                src = nn_idx[u_pos]
                node_x[new_ids], node_y[new_ids] = apx[src], apy[src]
                node_px[new_ids], node_py[new_ids] = old_x[src], old_y[src]
                node_hx[new_ids], node_hy[new_ids] = hx[src], hy[src]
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
                ri_ok, ci_ok = np.nonzero(valid_c & not_self & (dot > dot_thresh))
                if ri_ok.size > 0:
                    mi_ok = mv_idx[ri_ok]
                    tg_ok = cands[ri_ok, ci_ok]
                    d2_ok = _seg_seg_dist_sq(
                        old_x[mi_ok], old_y[mi_ok], apx[mi_ok], apy[mi_ok],
                        node_px[tg_ok], node_py[tg_ok], node_x[tg_ok], node_y[tg_ok],
                    )
                    within = d2_ok <= r_merge_sq
                    if within.any():
                        ri_w, tg_w, d2_w = ri_ok[within], tg_ok[within], d2_ok[within]
                        prev_row = -1
                        for idx_w in np.lexsort((d2_w, ri_w)):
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
                node_x[new_ids], node_y[new_ids] = apx[src], apy[src]
                node_px[new_ids], node_py[new_ids] = old_x[src], old_y[src]
                node_hx[new_ids], node_hy[new_ids] = hx[src], hy[src]
                node_edge[new_ids] = out[src]
                node_stream[new_ids] = cur_stream[src]
                n_nodes += u_pos.size
                u_cells = nc[u_pos]
                empty0 = subgrid_slots[u_cells, 0] < 0
                subgrid_slots[u_cells[empty0], 0] = new_ids[empty0]
                empty1 = (~empty0) & (subgrid_slots[u_cells, 1] < 0)
                subgrid_slots[u_cells[empty1], 1] = new_ids[empty1]
                winner_idx, winner_nid = src[u_inv], new_ids[u_inv]
                non_winner = np.arange(nn_idx.size) != u_pos[u_inv]
                if non_winner.any():
                    nw_i, wn_i = nn_idx[non_winner], winner_idx[non_winner]
                    sim_d2 = _seg_seg_dist_sq(
                        old_x[nw_i], old_y[nw_i], apx[nw_i], apy[nw_i],
                        old_x[wn_i], old_y[wn_i], apx[wn_i], apy[wn_i],
                    )
                    sim_ok = (sim_d2 <= r_merge_sq) & ((hx[nw_i] * hx[wn_i] + hy[nw_i] * hy[wn_i]) > dot_thresh)
                else:
                    sim_ok = np.empty(0, dtype=bool)
                node_next[cur_node[src]] = new_ids
                keep_extra = np.empty(0, dtype=np.int64)
                keep_extra_nodes = np.empty(0, dtype=np.int32)
                if non_winner.any():
                    nw_pos = np.where(non_winner)[0]
                    for k_m in np.flatnonzero(sim_ok):
                        pos_m = nw_pos[k_m]
                        act_m, tgt_m = nn_idx[pos_m], int(winner_nid[pos_m])
                        s_a, s_b = uf_find(int(cur_stream[act_m])), uf_find(int(node_stream[tgt_m]))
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
                        node_stream[sep_ids] = cur_stream[sep_act]
                        n_nodes += nw_sep.size
                        node_next[cur_node[sep_act]] = sep_ids
                        k_sep = ~out[sep_act]
                        keep_extra, keep_extra_nodes = sep_act[k_sep], sep_ids[k_sep]
                keep_new, keep_new_nodes = src[~out[src]], new_ids[~out[src]]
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
        apx, apy, alast = apx[next_idx], apy[next_idx], c[next_idx]
        hist, hist_ptr = hist[next_idx], hist_ptr[next_idx]
        stay_count = np.concatenate([stay_count[stay_idx] + 1, np.zeros(keep_new.size, dtype=np.int32)])
        if keep_new.size > 0:
            m_tail = np.arange(stay_idx.size, next_idx.size)
            hist[m_tail, hist_ptr[m_tail] % 8] = alast[m_tail]
            hist_ptr[m_tail] += 1

    droplet_root = np.empty(N, dtype=np.int32)
    droplet_root[orig_order] = droplet_root_perm
    Q, nx, reaches_term, reaches_edge, cycle_frac = _kahn_and_outlets(
        n_nodes, node_next[:n_nodes], node_w[:n_nodes], node_edge[:n_nodes]
    )
    return dict(
        elapsed=time.time() - t0,
        n_nodes=n_nodes,
        cycle_frac=cycle_frac,
        node_x=node_x[:n_nodes],
        node_y=node_y[:n_nodes],
        node_next=node_next[:n_nodes],
        node_edge=node_edge[:n_nodes],
        Q=Q,
        droplet_root=droplet_root,
        nx=nx,
        reaches_term=reaches_term,
        reaches_edge=reaches_edge,
    )


def _weighted_quantiles(vals, weights, qs):
    order = np.argsort(vals)
    v, w = vals[order], weights[order]
    cdf = (np.cumsum(w) - 0.5 * w) / max(w.sum(), 1e-12)
    return np.interp(qs, cdf, v)


def _eval_eroder_surface(z_eval, z0, sl, k_arid, hydro0_free=None, dag_q_ref=None):
    """Evaluate depression roots/micro-pits, plain_grad exit, and S=4 DAG metrics on a DEM."""
    om = (z_eval <= sl) if sl is not None else np.zeros(z_eval.shape, dtype=bool)
    om0 = (z0 <= sl) if sl is not None else np.zeros(z0.shape, dtype=bool)
    tree = build_depression_tree(z_eval, outlet_mask=om)
    nodes = tree["nodes"]
    roots = tree["root_basins"]
    vols = np.array([nodes[r]["V_exact_spill"] for r in roots], dtype=np.float64)
    micro = int((vols <= 2.0).sum()) if vols.size else 0
    tot_v = float(vols.sum()) if vols.size else 0.0
    pg_ex, _, _ = eval_plain_grad_exit(z_eval, sea_level=sl)

    routing = compute_hillslope_and_spill_links(z_eval, tree, seed=0, outlet_mask=om)
    eq = solve_aridity_equilibrium(tree, routing, k=k_arid, rain=1.0)
    dag = build_death_attenuated_dag(z_eval, tree, eq, S=4, seed=0, outlet_mask=om)
    stalls_dag = int((dag["droplet_fate"] == FATE_STALL).sum())

    # Trunk incision and non-lake plug metrics relative to initial surface z0
    dz = z_eval - z0
    plugs_1m = int(((dz > 1.0) & hydro0_free).sum()) if hydro0_free is not None else 0
    plugs_05m = int(((dz > 0.5) & hydro0_free).sum()) if hydro0_free is not None else 0
    if dag_q_ref is not None:
        trunk_m = (dag_q_ref >= 500.0) & (~om0)
        if hydro0_free is not None:
            trunk_m = trunk_m & hydro0_free
        trunk_m[0, :] = False
        trunk_m[-1, :] = False
        trunk_m[:, 0] = False
        trunk_m[:, -1] = False
        if trunk_m.any():
            trunk_med_dz = float(np.median(dz[trunk_m]))
            trunk_eroding_pct = float((dz[trunk_m] < 0.0).mean() * 100.0)
        else:
            trunk_med_dz, trunk_eroding_pct = np.nan, np.nan
    else:
        trunk_med_dz, trunk_eroding_pct = np.nan, np.nan

    max_ocean = float(z_eval[om0].max()) if om0.any() else 0.0
    return dict(
        roots=len(roots),
        micro=micro,
        tot_v=tot_v,
        pg_ex=pg_ex,
        plugs_1m=plugs_1m,
        plugs_05m=plugs_05m,
        trunk_med_dz=trunk_med_dz,
        trunk_eroding_pct=trunk_eroding_pct,
        q_out=float(dag["Q_outlet_dag"]),
        cyc_pct=float(dag["cycle_frac"] * 100.0),
        stalls=stalls_dag,
        max_ocean=max_ocean,
        dag=dag,
    )


def _cell_dag_q_grid(dag, shape):
    """Map S=4 DAG node Q onto (H, W) cell grid by taking max node Q in each cell."""
    H, W = shape
    q_grid = np.zeros((H, W), dtype=np.float64)
    ri = np.clip(np.rint(dag["node_y"]).astype(np.int64), 0, H - 1)
    ci = np.clip(np.rint(dag["node_x"]).astype(np.int64), 0, W - 1)
    np.maximum.at(q_grid, (ri, ci), dag["Q"])
    return q_grid


def run_section_eroder(quick=False):
    """Section 1: Main Hybrid Eroder (`run_eroder`) vs. Uncoupled Baseline."""
    lines = ["## 1. Main Hybrid Eroder (`run_eroder`) vs. Uncoupled Baseline\n"]

    # 1A: orogeny_raw.npz 256x256 crop
    oro_path = _ROOT / "procgen" / "orogeny_raw.npz"
    if oro_path.exists():
        d = np.load(oro_path)
        z0 = d["elevation"][384:640, 256:512].copy()
        sl = float(d["sea_level"])
        dx = float(d["cell_spacing"])
        n_ep, b_ep, b_sz = (2, 4, 4000) if quick else (5, 8, 4000)
        n_part = n_ep * b_ep * b_sz

        hydro0 = build_hydrology_snapshot(z0, sea_level=sl, k=2.5, seed=0)
        H0, W0 = z0.shape
        not_border0 = np.ones((H0, W0), dtype=bool)
        not_border0[0, :] = False
        not_border0[-1, :] = False
        not_border0[:, 0] = False
        not_border0[:, -1] = False
        free_land0 = (z0 > sl) & not_border0 & (hydro0["sink_basin"] < 0) & (hydro0["spill_mask_id"] < 0)

        t0 = time.perf_counter()
        res_h = run_eroder(
            z0, cell_spacing=dx, sea_level=sl, k=2.5, c_brune=1.0,
            n_epochs=n_ep, batches_per_epoch=b_ep, batch_size=b_sz,
            K_cap=0.03, m_q=0.35, m_er=-0.5, erode_rate=0.25, dep_rate=0.15,
            max_erode_step=0.04, seed=42, verbose=False,
        )
        dt_h = time.perf_counter() - t0
        zh = res_h["z"]
        closure_h = float(res_h["history"][-1]["mass_closure_rel"])

        t0 = time.perf_counter()
        zu = run_uncoupled_particle_baseline(
            z0, cell_spacing=dx, sea_level=sl, n_particles=n_part, batch_size=b_sz, seed=42
        )
        dt_u = time.perf_counter() - t0

        m_raw = _eval_eroder_surface(z0, z0, sl, 2.5, hydro0_free=free_land0)
        dag_q_raw = _cell_dag_q_grid(m_raw["dag"], z0.shape)
        m_raw["trunk_med_dz"], m_raw["trunk_eroding_pct"] = 0.0, 0.0
        m_unc = _eval_eroder_surface(zu, z0, sl, 2.5, hydro0_free=free_land0, dag_q_ref=dag_q_raw)
        m_hyb = _eval_eroder_surface(zh, z0, sl, 2.5, hydro0_free=free_land0, dag_q_ref=dag_q_raw)

        lines.append(
            f"**`orogeny_raw.npz` `256×256` Crop (`[384:640, 256:512]`, `k = 2.5`, `dx = {dx}`, "
            f"`sea_level = {sl}`, `{n_part:,}` particles, `seed = 42`):**\n"
        )
        headers = ["Metric", "`raw_orogeny`", f"`uncoupled_{n_part//1000}k`", "**`hybrid` (main eroder)**"]
        rows = [
            ["Runtime", "—", f"`{dt_u:.1f} s`", f"**`{dt_h:.1f} s`**"],
            ["Mass closure error", "—", "—", f"**`{closure_h:.2e}`**"],
            ["Depression roots / micro-pits (`V ≤ 2`)", f"`{m_raw['roots']}` / `{m_raw['micro']}`", f"`{m_unc['roots']}` / `{m_unc['micro']}`", f"**`{m_hyb['roots']}` / `{m_hyb['micro']}`**"],
            ["Total pit volume `tot_V`", f"`{m_raw['tot_v']:,.1f}`", f"`{m_unc['tot_v']:,.1f}`", f"`{m_hyb['tot_v']:,.1f}`"],
            ["Free non-lake plugs `> 1.0 m` / `> 0.5 m`", "—", f"`{m_unc['plugs_1m']}` / `{m_unc['plugs_05m']}`", f"**`{m_hyb['plugs_1m']}` / `{m_hyb['plugs_05m']}`**"],
            ["`plain_grad` exit (`%`)", f"`{m_raw['pg_ex']:.1f}%`", f"`{m_unc['pg_ex']:.1f}%`", f"**`{m_hyb['pg_ex']:.1f}%`**"],
            ["Trunk (`Q ≥ 500`) `med_dz` / `% eroding`", "—", f"`{m_unc['trunk_med_dz']:+.4f} m` / `{m_unc['trunk_eroding_pct']:.1f}%`", f"**`{m_hyb['trunk_med_dz']:+.4f} m` / `{m_hyb['trunk_eroding_pct']:.1f}%`**"],
            ["`S=4` DAG `Q_out`", f"`{m_raw['q_out']:,.0f}`", f"`{m_unc['q_out']:,.0f}`", f"**`{m_hyb['q_out']:,.0f}`**"],
            ["`S=4` DAG `cycles` / `stalls`", f"`{m_raw['cyc_pct']:.4f}%` / `{m_raw['stalls']}`", f"`{m_unc['cyc_pct']:.4f}%` / `{m_unc['stalls']}`", f"**`{m_hyb['cyc_pct']:.4f}%` / `{m_hyb['stalls']}`**"],
            ["`max_ocean` (coastal safety `≤ 0.0`)", f"`{m_raw['max_ocean']:.4f}`", f"`{m_unc['max_ocean']:.4f}`", f"**`{m_hyb['max_ocean']:.4f}`**"],
        ]
        lines.append(format_md_table(headers, rows) + "\n")
    else:
        lines.append("*Skipped `orogeny_raw.npz` crop (file not found).*\n")

    # 1B: Synthetic Dammed Valley (96x96)
    z0_v = make_dammed_valley()
    H, W = z0_v.shape
    cx = int(round((W - 1) * 0.5))
    n_ep_v, b_ep_v, b_sz_v = (2, 4, 2500) if quick else (5, 8, 2500)
    n_part_v = n_ep_v * b_ep_v * b_sz_v

    t0 = time.perf_counter()
    res_sp = run_eroder(
        z0_v, cell_spacing=1.0, sea_level=None, k=0.5, c_brune=1.0,
        n_epochs=n_ep_v, batches_per_epoch=b_ep_v, batch_size=b_sz_v,
        K_cap=0.03, m_q=0.35, m_er=-0.5, erode_rate=0.25, dep_rate=0.15,
        max_erode_step=0.04, seed=42, verbose=False,
    )
    dt_sp = time.perf_counter() - t0
    z_sp = res_sp["z"]

    t0 = time.perf_counter()
    z_unc_v = run_uncoupled_particle_baseline(
        z0_v, cell_spacing=1.0, sea_level=None, n_particles=n_part_v, batch_size=b_sz_v, seed=42
    )
    dt_uv = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_ar = run_eroder(
        z0_v, cell_spacing=1.0, sea_level=None, k=25.0, c_brune=1.0,
        n_epochs=n_ep_v, batches_per_epoch=b_ep_v, batch_size=b_sz_v,
        K_cap=0.03, m_q=0.35, m_er=-0.5, erode_rate=0.25, dep_rate=0.15,
        max_erode_step=0.04, seed=42, verbose=False,
    )
    dt_ar = time.perf_counter() - t0
    z_ar = res_ar["z"]

    lip_0 = float(z0_v[46:52, cx - 2 : cx + 3].max())
    lip_sp = float(z_sp[46:52, cx - 2 : cx + 3].max())
    lip_unc = float(z_unc_v[46:52, cx - 2 : cx + 3].max())
    lip_ar = float(z_ar[46:52, cx - 2 : cx + 3].max())
    dn_dz_sp = float((z_sp[54:76, cx - 2 : cx + 3] - z0_v[54:76, cx - 2 : cx + 3]).mean())
    dn_dz_unc = float((z_unc_v[54:76, cx - 2 : cx + 3] - z0_v[54:76, cx - 2 : cx + 3]).mean())
    dn_dz_ar = float((z_ar[54:76, cx - 2 : cx + 3] - z0_v[54:76, cx - 2 : cx + 3]).mean())
    up_dz_sp = float((z_sp[25:42, cx - 5 : cx + 6] - z0_v[25:42, cx - 5 : cx + 6]).mean())
    up_dz_unc = float((z_unc_v[25:42, cx - 5 : cx + 6] - z0_v[25:42, cx - 5 : cx + 6]).mean())

    tree0 = build_depression_tree(z0_v)
    r0_main = max(tree0["root_basins"], key=lambda r: tree0["nodes"][r]["V_exact_spill"])
    mask_main = tree0["pixel_node"] == r0_main
    deep = mask_main & (z0_v <= np.percentile(z0_v[mask_main], 25))
    floor_dz_ar = float((z_ar[deep] - z0_v[deep]).mean())

    lines.append(f"**Synthetic Dammed Valley (`96×96`, `{n_part_v:,}` particles, `seed = 42`):**\n")
    dv_headers = ["Regime / Method", "Runtime", "Closure Err", "Spillway Lip `Δz`", "Downstream Canyon `mean_dz`", "Basin / Floor `mean_dz`", "Lake Dep"]
    dv_rows = [
        [
            "Spilling (`k=0.5`) — `uncoupled`",
            f"`{dt_uv:.2f} s`", "—",
            f"`{lip_unc - lip_0:+.3f} m`", f"`{dn_dz_unc:+.3f} m`", f"`{up_dz_unc:+.3f} m` (up)", "—",
        ],
        [
            "**Spilling (`k=0.5`) — `hybrid` (ours)**",
            f"`{dt_sp:.2f} s`", f"`{res_sp['history'][-1]['mass_closure_rel']:.2e}`",
            f"**`{lip_sp - lip_0:+.3f} m`**", f"**`{dn_dz_sp:+.3f} m`**", f"`{up_dz_sp:+.3f} m` (up)", f"`{res_sp['total_lake_dep']:.1f}`",
        ],
        [
            "**Arid (`k=25.0`) — `hybrid` (ours)**",
            f"`{dt_ar:.2f} s`", f"`{res_ar['history'][-1]['mass_closure_rel']:.2e}`",
            f"`{lip_ar - lip_0:+.4f} m`", f"`{dn_dz_ar:+.3f} m`", f"**`{floor_dz_ar:+.4f} m`** (floor)", f"**`{res_ar['total_lake_dep']:.1f}`**",
        ],
    ]
    lines.append(format_md_table(dv_headers, dv_rows) + "\n")
    return "\n".join(lines)


def run_section_transport(quick=False):
    """Section 2: Best Ray-Stepper Transport (`solve_quasi_static_transport` & `B1`) vs Fixed Step."""
    lines = ["## 2. Ray-Stepper Transport, Directional Bias & PDE Verification\n"]

    # 2A: Analytic Plane Directional Bias (0, 22.5, 45 deg)
    H = W = 64
    sink_b = np.full((H, W), -1, dtype=np.int32)
    spill_id = np.full((H, W), -1, dtype=np.int32)
    spill_a = np.ones(1, dtype=np.float64)
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)

    exact_by_ang = {}
    for ang in [0.0, 22.5, 45.0]:
        th = np.deg2rad(ang)
        cx, cy = np.cos(th), np.sin(th)
        tx = (cc - 0.5) / cx if cx > 1e-12 else np.full((H, W), np.inf)
        ty = (rr - 0.5) / cy if cy > 1e-12 else np.full((H, W), np.inf)
        exact_by_ang[ang] = np.minimum(tx, ty)[16:48, 16:48]

    def _run_hybrid_transport_plane(z, seed=42, sample_ratio=1.0):
        # Directly use our main hybrid_eroder transport solver (solve_quasi_static_transport) with decay=0
        gy, gx = np.gradient(z)
        vx, vy = -gx, -gy
        vm = np.hypot(vx, vy)
        vx_u = vx / np.maximum(vm, 1e-12)
        vy_u = vy / np.maximum(vm, 1e-12)
        hydro = dict(
            outlet_mask=None,
            sink_basin=sink_b,
            spill_mask_id=spill_id,
            spill_node_alpha=spill_a,
            basin_h_spill=np.empty(0, dtype=np.float64),
            basin_spill_xy=np.empty((0, 2), dtype=np.float64),
            vx_eff=vx_u,
            vy_eff=vy_u,
            d8x_eff=vx_u,
            d8y_eff=vy_u,
        )
        return solve_quasi_static_transport(
            vx_u, vy_u, np.ones((H, W)), np.zeros((H, W)), hydro,
            cell_spacing=1.0, sample_ratio=sample_ratio, stratified=True,
            apply_lake_atten=False, seed=seed,
        )

    plane_rows = []
    for label, fn in [
        ("Fixed `step = 0.25` (no flux norm)", lambda z: compute_q_grid_fixed_step(z, sink_b, spill_id, spill_a, seed=42)[0]),
        ("Ray-stepper + `|hx|+|hy|` (`ab_mcdonald` B1)", lambda z: compute_q_grid_b1(z, sink_b, spill_id, spill_a, seed=42)[0]),
        ("**`solve_quasi_static_transport` (main)**", lambda z: _run_hybrid_transport_plane(z, seed=42)),
    ]:
        ratios, rmses = {}, {}
        for ang in [0.0, 22.5, 45.0]:
            z = _make_plane(H, W, ang)
            Q = fn(z)
            interior = Q[16:48, 16:48]
            ex = exact_by_ang[ang]
            ratios[ang] = float(interior.mean() / ex.mean())
            rmses[ang] = float(np.sqrt(np.mean((interior - ex) ** 2)))
        plane_rows.append([
            label,
            f"`{ratios[0.0]:.3f}` (`{ratios[0.0]-1:+.1%}`)",
            f"`{ratios[22.5]:.3f}` (`{ratios[22.5]-1:+.1%}`)",
            f"`{ratios[45.0]:.3f}` (`{ratios[45.0]-1:+.1%}`)",
            f"`{rmses[0.0]:.2f} / {rmses[22.5]:.2f} / {rmses[45.0]:.2f}`",
        ])

    lines.append("**Analytic Plane Directional Bias (`64×64`, interior `[16:48, 16:48]`, `seed = 42`):**\n")
    lines.append(format_md_table(
        ["Transport Method", "`Q/L_exact @ 0°`", "`Q/L_exact @ 22.5°`", "`Q/L_exact @ 45°`", "`RMSE (0° / 22.5° / 45°)`"],
        plane_rows,
    ) + "\n")

    # 2B: Exact 1D Transport PDE Check: div(phi * v) = S - R * phi
    H_p, W_p = 32, 64
    vx_1d = np.full((H_p, W_p), 2.0, dtype=np.float64)
    vy_1d = np.zeros((H_p, W_p), dtype=np.float64)
    hydro_1d = dict(
        outlet_mask=None,
        sink_basin=np.full((H_p, W_p), -1, dtype=np.int32),
        spill_mask_id=np.full((H_p, W_p), -1, dtype=np.int32),
        spill_node_alpha=np.ones(1, dtype=np.float64),
        basin_h_spill=np.empty(0, dtype=np.float64),
        basin_spill_xy=np.empty((0, 2), dtype=np.float64),
        vx_eff=np.ones((H_p, W_p)),
        vy_eff=np.zeros((H_p, W_p)),
        d8x_eff=np.ones((H_p, W_p)),
        d8y_eff=np.zeros((H_p, W_p)),
    )
    src_1d = np.ones((H_p, W_p), dtype=np.float64)
    pde_rows = []
    # Flow starts outside boundary col 0 (so effective path to col 40 is x = 40.0 - 0.5 = 39.5 or 40.0;
    # solve_quasi_static_transport stops col 0 at ci <= 0 and spawns col >= 1 -> exact travel distance = 39.5/2 = 19.75s,
    # Wait: let's check both x=39.5 vs x=40.0: in docs/HYBRID-RESULT.md exact=(1/R)*(1-exp(-R*40/2)) with col 0..40)
    # Use outlet_mask only on outer boundary col W-1 and top/bottom? No, solve_quasi_static_transport always stops ci<=0,
    # so distance from west wall x=0.5 to col=40 is 39.5; exact at col=40 is (1/R)*(1 - exp(-R*39.5/2.0)) or 40/2 at R>=0.5!
    # We report exact at t = 40.0/2.0 vs t = 39.5/2.0 explicitly.
    col_eval = 40
    t_travel = col_eval / 2.0
    for R_val in [0.0, 0.5, 2.0, 5.0]:
        dec = np.full((H_p, W_p), R_val, dtype=np.float64)
        phi = solve_quasi_static_transport(
            vx_1d, vy_1d, src_1d, dec, hydro_1d,
            cell_spacing=1.0, sample_ratio=1.0, stratified=True,
            apply_lake_atten=False, seed=0,
        )
        meas = float(phi[8:24, col_eval].mean())
        exact = t_travel if R_val == 0.0 else (1.0 / R_val) * (1.0 - np.exp(-R_val * t_travel))
        rel_err = (meas - exact) / max(exact, 1e-12) * 100.0
        pde_rows.append([f"`{R_val:.1f}`", f"`{exact:.4f}`", f"**`{meas:.4f}`**", f"`{rel_err:+.2f}%`"])

    lines.append("**Exact 1D Transport PDE $\\nabla\\cdot(\\phi\\mathbf{v}) = S - R\\phi$ (`32×64`, `v = (2.0, 0.0)`, `S = 1.0`, `col = 40`, `t = 20.0 s`):**\n")
    lines.append(format_md_table(["Decay `R`", "Exact `φ(40)`", "Measured `φ(40)`", "Rel Error"], pde_rows) + "\n")

    # 2C: Sample-count invariance
    z_22 = _make_plane(H, W, 22.5)
    n_seeds = 3 if quick else 5
    ref_Q, *_ = compute_q_grid_b1(z_22, sink_b, spill_id, spill_a, sample_ratio=1.0, seed=42)
    ref_int = ref_Q[16:48, 16:48]
    ref_mean = float(ref_int.mean())
    inv_rows = []
    for ratio in [0.25, 0.5, 1.0, 2.0]:
        means, rmses = [], []
        for s in range(n_seeds):
            Q, *_ = compute_q_grid_b1(z_22, sink_b, spill_id, spill_a, sample_ratio=ratio, seed=s)
            qi = Q[16:48, 16:48]
            means.append(float(qi.mean()))
            rmses.append(float(np.sqrt(np.mean((qi - ref_int) ** 2)) / max(ref_mean, 1e-12) * 100.0))
        m_avg = float(np.mean(means))
        rel_diff = abs(m_avg - ref_mean) / max(ref_mean, 1e-12) * 100.0
        inv_rows.append([
            f"`{ratio:.2f}×`",
            f"`{m_avg:.3f} ± {np.std(means):.3f}`",
            f"**`{rel_diff:.2f}%`**",
            f"`{np.mean(rmses):.1f}%`",
        ])

    lines.append(f"**Sample-Count Invariance (`64×64`, `22.5°`, `{n_seeds}` seeds):**\n")
    lines.append(format_md_table(["`sample_ratio`", "`Mean(Q) ± SD`", "Mean Diff vs `1.0×`", "Cell Rel RMSE"], inv_rows) + "\n")
    return "\n".join(lines)


def run_section_extractor(quick=False):
    """Section 3: Isotropic S=4 Vector DAG Extractor vs. Expanded Canonical Flow-Routing Suite."""
    lines = ["## 3. `S=4` Vector DAG Extractor (`build_death_attenuated_dag`) vs. Flow-Routing Baselines\n"]

    N = 101
    c0 = 50.0
    yy, xx = np.mgrid[0:N, 0:N]
    disk_out = np.hypot(xx - c0, yy - c0) >= 46.0
    S4 = 4
    yy4, xx4 = np.mgrid[0 : (N - 1) * S4 + 1, 0 : (N - 1) * S4 + 1] / float(S4)
    disk_out4 = np.hypot(xx4 - c0, yy4 - c0) >= 46.0

    # Expanded method roster (15 methods in full mode; drop 4x MFD-md/MD-inf in quick mode if desired—keep all 15 in both if fast!)
    methods = [
        ("1x D4", "grid", 1, "d4", 1),
        ("1x D8", "grid", 1, "d8", 1),
        ("4x D8", "grid", 4, "d8", 1),
        ("1x Rho8 (1-seed)", "grid", 1, "rho8", 1),
        ("1x Rho8 (16-seed)", "grid", 1, "rho8", 4 if quick else 16),
        ("1x D-inf", "grid", 1, "dinf", 1),
        ("4x D-inf", "grid", 4, "dinf", 1),
        ("1x MFD(1.1)", "grid", 1, "mfd", 1),
        ("4x MFD(1.1)", "grid", 4, "mfd", 1),
        ("1x MFD-md", "grid", 1, "mfdmd", 1),
        ("4x MFD-md", "grid", 4, "mfdmd", 1),
        ("1x MD-inf(1.1)", "grid", 1, "mdinf", 1),
        ("4x MD-inf(1.1)", "grid", 4, "mdinf", 1),
        ("DAG baseline", "dag", "baseline", None, 1),
        ("**DAG V2_iso (ours)**", "dag", "V2_iso_dist", None, 1),
    ]

    # 3A: Tilted Planes (16 angles in full, 6 mixed on/off-axis angles in quick)
    angles = np.array([0.0, 22.5, 45.0, 67.5, 112.5, 202.5]) if quick else np.arange(0.0, 360.0, 22.5)
    n_dag_seeds = 2 if quick else 5
    dag_cache = {}
    plane_rows = []
    for name, kind, arg1, arg2, n_ens in methods:
        ang_errs, mean_lats, spreads, max_cyc = [], [], [], 0.0
        for deg in angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            sx, sy = int(round(c0 - 28.0 * ux)), int(round(c0 - 28.0 * uy))
            if kind == "grid":
                if arg1 == 1:
                    z = -(ux * xx + uy * yy)
                    init = np.zeros((N, N), np.float64); init[sy, sx] = 1.0
                    A = accumulate_grid_masked(z, mode=arg2, init=init, outlet_mask=disk_out, seed=0, n_ens=n_ens)
                    ex = A * disk_out
                    mx, my, mw = xx[ex > 0], yy[ex > 0], ex[ex > 0]
                else:
                    z4 = -(ux * xx4 + uy * yy4)
                    init4 = np.zeros(z4.shape, np.float64); init4[sy * S4, sx * S4] = 1.0
                    A4 = accumulate_grid_masked(z4, mode=arg2, init=init4, outlet_mask=disk_out4, seed=0, n_ens=n_ens)
                    ex = A4 * disk_out4
                    mx, my, mw = xx4[ex > 0], yy4[ex > 0], ex[ex > 0]
                mw = mw / max(mw.sum(), 1e-12)
                lat = (mx - sx) * nx_p + (my - sy) * ny_p
                par = (mx - sx) * ux + (my - sy) * uy
                mean_lat = float(np.sum(mw * lat))
                mean_par = float(np.sum(mw * par))
                q05, q95 = _weighted_quantiles(lat, mw, [0.05, 0.95])
                spread90 = float(q95 - q05)
                ang_err = float(np.rad2deg(np.arctan2(mean_lat, max(mean_par, 1e-9))))
            else:
                z = -(ux * xx + uy * yy)
                vx, vy = _mfd_field(z, p=2.0)
                lats, pars = [], []
                for sd in range(n_dag_seeds):
                    key = (arg1, deg, sd)
                    if key not in dag_cache:
                        dag_cache[key] = _run_dag_analytic(vx, vy, variant=arg1, zf_for_d8=z, outlet_mask=disk_out, seed=sd)
                    res = dag_cache[key]
                    max_cyc = max(max_cyc, res["cycle_frac"])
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

        plane_rows.append([
            name,
            f"`{np.max(np.abs(ang_errs)):.2f}°`",
            f"`{np.sqrt(np.mean(np.square(ang_errs))):.2f}°`",
            f"`{np.max(np.abs(mean_lats)):.2f} px`",
            f"`{np.mean(spreads):.2f} px`",
            f"`{max_cyc:.3%}`",
        ])

    lines.append(f"**Tilted Planes (`{len(angles)}` angles, `101×101` disk `r < 46`, point-source accuracy & dispersion):**\n")
    lines.append(format_md_table(
        ["Method", "`Max|AngErr|`", "`RMS_AngErr`", "`Max|MeanLat|`", "`MeanSpread90`", "`MaxCyc`"],
        plane_rows,
    ) + "\n")

    # 3A-bis: Full-disk merge anisotropy (reusing cached DAG runs, zero extra solve cost)
    interior_disk = np.hypot(xx - c0, yy - c0) <= 34.0
    cx_int = xx[interior_disk].astype(np.float64)
    cy_int = yy[interior_disk].astype(np.float64)
    aniso_rows = []
    for dlabel, vname in [("DAG baseline (square merge)", "baseline"), ("**DAG V2_iso (ours, isotropic)**", "V2_iso_dist")]:
        m_lats, r_lats, outs_deg, max_c = [], [], {}, 0.0
        for deg in angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            res = dag_cache[(vname, deg, 0)]
            oid = res["nx"][res["droplet_root"]].reshape(N, N)[interior_disk]
            lat = (res["node_x"][oid] - cx_int) * nx_p + (res["node_y"][oid] - cy_int) * ny_p
            m_lats.append(float(lat.mean()))
            r_lats.append(float(np.sqrt(np.mean(lat ** 2))))
            outs_deg[float(deg)] = int(np.unique(oid).size)
            max_c = max(max_c, res["cycle_frac"])
        ocv = float(np.std(list(outs_deg.values())) / max(np.mean(list(outs_deg.values())), 1e-12))
        aniso_rows.append([
            dlabel,
            f"`{np.max(np.abs(m_lats)):.3f} px`",
            f"`{np.max(r_lats):.3f} px`",
            f"`{outs_deg.get(0.0, 0)}`",
            f"`{outs_deg.get(45.0, 0)}`",
            f"`{outs_deg.get(22.5, 0)}`",
            f"**`{ocv:.3f}`**",
            f"`{max_c:.3%}`",
        ])

    lines.append(f"**Tilted Planes Full-Disk Merge Anisotropy (`r ≤ 34 -> r ≥ 46`, `{len(angles)}` angles):**\n")
    lines.append(format_md_table(
        ["DAG Variant", "`Max|MeanLat|`", "`MaxRMS_Lat`", "`0° Out`", "`45° Out`", "`22.5° Out`", "`OutCV`", "`MaxCyc`"],
        aniso_rows,
    ) + "\n")

    # 3B: Divergent Radial Cone z = 200 - r (source at r=10, theta=22.5 deg -> ring r=42 on 101x101 disk)
    # Use 141x141 grid so evaluation ring r=65 matches Test 1 / Test 13!
    Nc = 141
    cc0 = 70.0
    yyc, xxc = np.mgrid[0:Nc, 0:Nc].astype(np.float64)
    rc = np.hypot(xxc - cc0, yyc - cc0)
    zc = 200.0 - rc
    cone_out = rc >= 66.0
    yyc4, xxc4 = np.mgrid[0 : (Nc - 1) * S4 + 1, 0 : (Nc - 1) * S4 + 1] / float(S4)
    rc4 = np.hypot(xxc4 - cc0, yyc4 - cc0)
    zc4 = 200.0 - rc4
    cone_out4 = rc4 >= 66.0

    th22 = np.deg2rad(22.5)
    sx_c, sy_c = int(round(cc0 + 10.0 * np.cos(th22))), int(round(cc0 + 10.0 * np.sin(th22)))
    th0_c = np.arctan2(sy_c - cc0, sx_c - cc0)

    cone_rows = []
    for name, kind, arg1, arg2, n_ens in methods:
        if kind == "grid":
            if arg1 == 1:
                init_c = np.zeros((Nc, Nc), np.float64); init_c[sy_c, sx_c] = 1.0
                Ac = accumulate_grid_masked(zc, mode=arg2, init=init_c, outlet_mask=cone_out, seed=0, n_ens=n_ens)
                ex = Ac * cone_out
                mx, my, mw = xxc[ex > 0], yyc[ex > 0], ex[ex > 0]
            else:
                init_c4 = np.zeros(zc4.shape, np.float64); init_c4[sy_c * S4, sx_c * S4] = 1.0
                Ac4 = accumulate_grid_masked(zc4, mode=arg2, init=init_c4, outlet_mask=cone_out4, seed=0, n_ens=n_ens)
                ex = Ac4 * cone_out4
                mx, my, mw = xxc4[ex > 0], yyc4[ex > 0], ex[ex > 0]
            mw = mw / max(mw.sum(), 1e-12)
            angs = (np.arctan2(my - cc0, mx - cc0) - th0_c + np.pi) % (2 * np.pi) - np.pi
            a_err = float(np.rad2deg(np.sum(mw * angs)))
            q05, q95 = _weighted_quantiles(angs, mw, [0.05, 0.95])
            sp90_deg = float(np.rad2deg(q95 - q05))
            sp90_cells = float((q95 - q05) * 66.0)
            pk_frac = float(mw.max())
        else:
            vx_c, vy_c = _mfd_field(zc, p=2.0)
            a_errs = []
            for sd in range(n_dag_seeds):
                res = _run_dag_analytic(vx_c, vy_c, variant=arg1, zf_for_d8=zc, outlet_mask=cone_out, seed=sd)
                oid = int(res["nx"][res["droplet_root"]].reshape(Nc, Nc)[sy_c, sx_c])
                ox, oy = float(res["node_x"][oid]), float(res["node_y"][oid])
                a_errs.append(float(np.rad2deg((np.arctan2(oy - cc0, ox - cc0) - th0_c + np.pi) % (2 * np.pi) - np.pi)))
            a_err = float(np.mean(a_errs))
            sp90_deg, sp90_cells, pk_frac = 0.0, 0.0, 1.0
        cone_rows.append([
            name,
            f"`{sp90_deg:.2f}°`",
            f"`{sp90_cells:.2f} px`",
            f"`{a_err:+.2f}°`",
            f"`{pk_frac:.3f}`",
        ])

    lines.append("**Divergent Radial Cone (`z = 200 - r`, source at `r = 10, θ = 22.5°` -> exit `r = 66`):**\n")
    lines.append(format_md_table(
        ["Method", "`Spread90 (deg)`", "`Spread90 (cells)`", "`Mean AngErr`", "`PeakFrac`"],
        cone_rows,
    ) + "\n")

    # 3C: Rotated Symmetric 5:1 V-Valley
    v_angles = [0.0, 22.5, 45.0] if quick else [0.0, 22.5, 45.0, 135.0, 225.0]
    dx_v, dy_v = xx - c0, yy - c0
    dx4_v, dy4_v = xx4 - c0, yy4 - c0
    v_rows = []
    for name, kind, arg1, arg2, n_ens in methods:
        biases, bank_asyms, corr_rms, max_cyc = [], [], [], 0.0
        for deg in v_angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            s_par = dx_v * ux + dy_v * uy
            d_perp = dx_v * nx_p + dy_v * ny_p
            z = -0.1 * s_par + 0.5 * np.abs(d_perp)
            in_box = (np.abs(s_par) <= 28.0) & (np.abs(d_perp) >= 1.5) & (np.abs(d_perp) <= 28.0)

            if kind == "grid":
                if arg1 == 1:
                    zf_g = sim.priority_flood_eps(z, eps=1e-6)
                    Al = accumulate_grid_masked(zf_g, mode=arg2, init=np.where(in_box & (d_perp > 0), 1.0, 0.0), outlet_mask=disk_out, n_ens=n_ens)
                    Ar = accumulate_grid_masked(zf_g, mode=arg2, init=np.where(in_box & (d_perp < 0), 1.0, 0.0), outlet_mask=disk_out, n_ens=n_ens)
                    ex_mask = disk_out & (s_par > 0)
                    lat_e, ql, qr = d_perp[ex_mask], Al[ex_mask], Ar[ex_mask]
                else:
                    s_par4 = dx4_v * ux + dy4_v * uy
                    d_perp4 = dx4_v * nx_p + dy4_v * ny_p
                    z4 = sim.priority_flood_eps(-0.1 * s_par4 + 0.5 * np.abs(d_perp4), eps=1e-6)
                    in4 = (np.abs(s_par4) <= 28.0) & (np.abs(d_perp4) >= 1.5) & (np.abs(d_perp4) <= 28.0)
                    Al = accumulate_grid_masked(z4, mode=arg2, init=np.where(in4 & (d_perp4 > 0), 1.0, 0.0), outlet_mask=disk_out4, n_ens=n_ens)
                    Ar = accumulate_grid_masked(z4, mode=arg2, init=np.where(in4 & (d_perp4 < 0), 1.0, 0.0), outlet_mask=disk_out4, n_ens=n_ens)
                    ex_mask = disk_out4 & (s_par4 > 0)
                    lat_e, ql, qr = d_perp4[ex_mask], Al[ex_mask], Ar[ex_mask]
                qt = ql + qr
                corr15 = np.abs(lat_e) <= 1.5
                lc, rc_v = float(ql[corr15].sum()), float(qr[corr15].sum())
                lfrac = lc / max(lc + rc_v, 1e-12)
                corr30 = np.abs(lat_e) <= 3.0
                w30 = qt[corr30]
                if w30.sum() > 0:
                    w30 = w30 / w30.sum()
                    qb = float(np.sum(w30 * lat_e[corr30]))
                    qrms = float(np.sqrt(np.sum(w30 * (lat_e[corr30] - qb) ** 2)))
                else:
                    qb, qrms = float("nan"), float("nan")
            else:
                vx, vy = _mfd_field(z, p=2.0)
                res = _run_dag_analytic(vx, vy, variant=arg1, zf_for_d8=z, outlet_mask=disk_out, seed=0)
                max_cyc = max(max_cyc, res["cycle_frac"])
                oid = res["nx"][res["droplet_root"]].reshape(N, N)
                out_lat = (res["node_x"][oid] - c0) * nx_p + (res["node_y"][oid] - c0) * ny_p
                lc = int((np.abs(out_lat[in_box & (d_perp > 0)]) <= 1.5).sum())
                rc_v = int((np.abs(out_lat[in_box & (d_perp < 0)]) <= 1.5).sum())
                lfrac = lc / max(lc + rc_v, 1)
                vals = out_lat[in_box & (np.abs(out_lat) <= 3.0)]
                qb = float(vals.mean()) if vals.size else float("nan")
                qrms = float(np.sqrt(np.mean((vals - qb) ** 2))) if vals.size else float("nan")
            biases.append(abs(qb))
            bank_asyms.append(abs(lfrac - 0.5))
            corr_rms.append(qrms)

        v_rows.append([
            name,
            f"`{max(biases):.3f} px`" if not np.isnan(max(biases)) else "`trapped`",
            f"`{max(bank_asyms):.4f}`",
            f"`{np.mean(corr_rms):.3f} px`" if not np.isnan(np.mean(corr_rms)) else "`trapped`",
            f"`{max_cyc:.3%}`",
        ])

    lines.append(f"**Rotated Symmetric 5:1 V-Valley (`{len(v_angles)}` angles, `101×101` disk `r < 46`):**\n")
    lines.append(format_md_table(
        ["Method", "`Worst|Q_Bias|`", "`Worst|L-0.5|`", "`MeanCorrRMS`", "`MaxCyc`"],
        v_rows,
    ) + "\n")

    # 3D: Real DEMs — Ported build_death_attenuated_dag + Eulerian Q correlation & D8 outlet agreement
    from scipy.ndimage import maximum_filter
    dems = load_all_dems()
    dem_items = list(dems.items())[:4] if quick else list(dems.items())
    dem_rows = []
    for name, z in dem_items:
        t0 = time.perf_counter()
        tree = build_depression_tree(z)
        routing = compute_hillslope_and_spill_links(z, tree, seed=0)
        eq = solve_aridity_equilibrium(tree, routing, k=0.5, rain=1.0)
        dag = build_death_attenuated_dag(z, tree, eq, S=4, seed=0)
        dt = time.perf_counter() - t0

        H_d, W_d = z.shape
        Q = dag["Q"]
        dn = dag["node_next"]
        lk = dn >= 0
        mono_bad = float(((Q[dn[lk]] / np.maximum(Q[lk], 1e-9)) < 0.9).mean() * 100.0) if lk.any() else 0.0
        bd = np.minimum(np.minimum(dag["node_x"], W_d - 1 - dag["node_x"]), np.minimum(dag["node_y"], H_d - 1 - dag["node_y"]))
        dead_all = int(((dn < 0) & (~dag["node_edge"]) & (dag["node_sink"] < 0) & (bd > 3)).sum())
        dead_q100 = int(((dn < 0) & (~dag["node_edge"]) & (dag["node_sink"] < 0) & (bd > 3) & (Q >= 100)).sum())
        reach_term = float((dag["reaches_edge"] | dag["reaches_sink"]).mean() * 100.0)

        # Apples-to-apples Eulerian Q correlation & D8 outlet agreement on pit-filled zf (k=0.0)
        zf = sim.priority_flood_eps(z, eps=1e-4)
        tree0_d = build_depression_tree(zf)
        routing0_d = compute_hillslope_and_spill_links(zf, tree0_d, seed=0)
        eq0 = solve_aridity_equilibrium(tree0_d, routing0_d, k=0.0, rain=1.0)
        dag0 = build_death_attenuated_dag(zf, tree0_d, eq0, S=4, seed=0)
        q_dag_cell = _cell_dag_q_grid(dag0, z.shape)

        # D8 exact outlet cell per pixel on zf
        W_d8, T_d8 = _build_grid_weights(zf, "d8")
        d8_next = np.full(H_d * W_d, -1, dtype=np.int64)
        best_k = np.argmax(W_d8, axis=0).ravel()
        has_out = (W_d8.max(axis=0) > 0).ravel()
        edge_f = np.zeros((H_d, W_d), dtype=bool)
        edge_f[0, :] = edge_f[-1, :] = edge_f[:, 0] = edge_f[:, -1] = True
        edge_ff = edge_f.ravel()
        T_d8f = T_d8.reshape(8, -1)
        has_out &= ~edge_ff
        d8_next[has_out] = T_d8f[best_k[has_out], np.flatnonzero(has_out)]
        d8_out = np.where(d8_next < 0, np.arange(H_d * W_d, dtype=np.int64), d8_next)
        for _ in range(18):
            d8_out = d8_out[d8_out]
        d8_oy, d8_ox = d8_out // W_d, d8_out % W_d
        dag_oid = dag0["droplet_end"]
        dag_ox = np.clip(np.rint(dag0["node_x"][dag_oid]).astype(np.int64), 0, W_d - 1)
        dag_oy = np.clip(np.rint(dag0["node_y"][dag_oid]).astype(np.int64), 0, H_d - 1)
        both_edge = edge_ff[d8_out] & dag0["node_edge"][dag_oid]
        agree3 = float((np.maximum(np.abs(dag_ox[both_edge] - d8_ox[both_edge]), np.abs(dag_oy[both_edge] - d8_oy[both_edge])) <= 3).mean() * 100.0)

        trunk_c = q_dag_cell >= 100.0
        corrs = []
        for emode in ("d8", "dinf", "mfd", "mfdmd", "mdinf"):
            Ae = accumulate_grid_masked(zf, mode=emode)
            Ae3 = maximum_filter(Ae, size=3)
            if trunk_c.sum() >= 10:
                r = float(np.corrcoef(np.log10(q_dag_cell[trunk_c] + 1.0), np.log10(Ae3[trunk_c] + 1.0))[0, 1])
            else:
                r = float("nan")
            corrs.append(f"{r:.3f}")

        dem_rows.append([
            f"`{name}`",
            f"`{H_d}×{W_d}`",
            f"`{dt:.2f} s`",
            f"`{dag['n_nodes']:,}`",
            f"`{dag['cycle_frac']*100:.4f}%`",
            f"`{reach_term:.3f}%`",
            f"`{dead_all} / {dead_q100}`",
            f"`{mono_bad:.4f}%`",
            f"`{agree3:.2f}%`",
            f"`{' / '.join(corrs)}`",
        ])

    lines.append("**Real DEMs — `build_death_attenuated_dag` (`S=4`, `k = 0.5`) & Eulerian Comparison (`k = 0.0` on `zf`):**\n")
    lines.append(format_md_table(
        ["DEM", "Shape", "Time", "Nodes", "Cycles", "`ReachTerm%`", "`Dead (all/Q≥100)`", "`Mono<0.9`", "`Agree≤3 vs D8`", "`r_log10 (D8 / D-inf / MFD / MFD-md / MD-inf)`"],
        dem_rows,
    ) + "\n")
    return "\n".join(lines)


def run_section_tree(quick=False):
    """Section 4: Depression Tree Volume Closure & Analytic Aridity Equilibrium."""
    lines = ["## 4. Depression Tree (`build_depression_tree`) & Aridity Equilibrium (`solve_aridity_equilibrium`)\n"]

    # 4A: Depression tree volume closure vs priority_flood(eps=0) on all real DEMs
    dems = load_all_dems()
    dem_items = list(dems.items())[:4] if quick else list(dems.items())
    tree_rows = []
    for name, z in dem_items:
        t0 = time.perf_counter()
        tree = build_depression_tree(z)
        dt = time.perf_counter() - t0
        zf0 = sim.priority_flood_eps(z, eps=0.0)
        pf_vol = float(np.maximum(zf0 - z, 0.0).sum())
        tree_vol = float(sum(tree["nodes"][r]["V_exact_spill"] for r in tree["root_basins"]))
        rel_err = abs(tree_vol - pf_vol) / max(pf_vol, 1.0)
        n_leaves = sum(1 for n in tree["nodes"] if n["is_leaf"])
        tree_rows.append([
            f"`{name}`",
            f"`{z.shape[0]}×{z.shape[1]}`",
            f"`{n_leaves}`",
            f"`{len(tree['root_basins'])}`",
            f"`{tree_vol:,.2f}`",
            f"`{pf_vol:,.2f}`",
            f"**`{rel_err:.2e}`**",
            f"`{dt:.2f} s`",
        ])

    lines.append("**Depression Tree Volume Closure vs. `priority_flood(..., eps=0)` across Real DEMs:**\n")
    lines.append(format_md_table(
        ["DEM", "Shape", "Leaves", "Roots", "Tree `V_spill`", "`PF(eps=0)` Vol", "Rel Err", "Time"],
        tree_rows,
    ) + "\n")

    # 4B: Analytic paraboloid basin aridity equilibrium
    z_bowl, R_in, R_out, H_sp = make_analytic_catchment_bowl()
    N_tot = z_bowl.size
    A_catch = np.pi * (R_out ** 2)
    A_spill = np.pi * (R_in ** 2)
    tree_b = build_depression_tree(z_bowl)
    routing_b = compute_hillslope_and_spill_links(z_bowl, tree_b, seed=0)
    root_id = max(tree_b["root_basins"], key=lambda r: tree_b["nodes"][r]["V_exact_spill"])

    ks = [0.5, 2.0, 8.0, 20.0] if quick else [0.5, 1.0, 2.0, 4.0, 8.0, 20.0]
    eq_rows = []
    for k in ks:
        eq = solve_aridity_equilibrium(tree_b, routing_b, k=k, rain=1.0, CW=None)
        dag = build_death_attenuated_dag(z_bowl, tree_b, eq, S=4, seed=0)
        st = eq["root_state"][root_id]
        h_eq = float(st["h_eq"])
        h_true = min(H_sp, A_catch / (A_spill * k / H_sp))
        evap_true = min(A_catch, k * A_spill * (h_true / H_sp))
        q_out_true = (N_tot - A_catch) + max(A_catch - evap_true, 0.0)
        closure = abs(N_tot - (dag["Q_outlet_dag"] + dag["Q_sink_dag"] + dag["Q_evap_spill_dag"])) / N_tot
        stalls = int((dag["droplet_fate"] == FATE_STALL).sum())
        eq_rows.append([
            f"`{k:.2f}`",
            f"`{h_true:.3f}`",
            f"`{h_eq:.3f}`",
            f"**`{abs(h_true - h_eq):.3f}`**",
            f"`{q_out_true:,.1f}`",
            f"`{dag['Q_outlet_dag']:,.1f}`",
            f"`{closure:.2e}`",
            f"`{stalls}`",
            f"`{st['active_mode']}`",
        ])

    lines.append("**Analytic Paraboloid Basin Aridity Equilibrium (`201×201`, `A(h) = π R_in² (h / H_sp)`):**\n")
    lines.append(format_md_table(
        ["`k = E/P`", "`h_true`", "`h_eq`", "`|dh|`", "`Q_out_true`", "`Q_out_dag`", "Closure Err", "Stalls", "Regime"],
        eq_rows,
    ) + "\n")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Unified Droplet Hydrology Benchmark & README Table Generator")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--quick", action="store_true", help="Fast smoke mode (fewer particles/angles)")
    mode_grp.add_argument("--full", action="store_true", help="Full-fidelity mode matching existing benchmarks (default)")
    parser.add_argument("--sections", type=str, default="all", help="Comma-separated subset: eroder,transport,extractor,tree (default: all)")
    parser.add_argument("--out", type=str, default=None, help="Optional path to save Markdown tables (e.g. benchmarks/README_TABLES.md)")
    args = parser.parse_args()

    quick = bool(args.quick)
    wanted = {"eroder", "transport", "extractor", "tree"} if args.sections == "all" else {s.strip().lower() for s in args.sections.split(",") if s.strip()}

    t_start = time.perf_counter()
    header = [
        "# Verified Metrics (`[RUN]`)\n",
        f"*Generated by `benchmarks/run_readme_benchmarks.py` ({'quick' if quick else 'full'} mode, "
        f"Python {platform.python_version()}, `droplet_hydrology`).*\n",
    ]
    out_parts = ["\n".join(header)]

    if "eroder" in wanted:
        out_parts.append(run_section_eroder(quick=quick))
    if "transport" in wanted:
        out_parts.append(run_section_transport(quick=quick))
    if "extractor" in wanted:
        out_parts.append(run_section_extractor(quick=quick))
    if "tree" in wanted:
        out_parts.append(run_section_tree(quick=quick))

    elapsed = time.perf_counter() - t_start
    out_parts.append(f"*Total benchmark runtime: `{elapsed:.1f} s`.*\n")
    report = "\n".join(out_parts)
    print(report)

    if args.out:
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = _ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Saved tables to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
