"""Verification audit script addressing all methodological critiques in EXPERIMENTS.md.

Pre-registered checks:
A. Unconfounded 2x2 comparison: {bilin(grad), Horn 3x3, mfd_field p=1, mfd_field p=2} x {unfilled, pit-filled}
   under identical protocol (maxsteps=4000, edge-cell exit, 20k stratified cells, seed=0).
B. Test 1A plane theta-sweep (0..45 deg) confirming mirror-symmetry cancellation at 22.5 deg for mfd_field p=2.
C. ot_meander DAG rerun comparing baseline vs Sec 4 fallback (stagnation/sub-cell repeat) vs elevation-progress D8 fallback,
   reporting dead_int for both all Q and Q>=100, plus per-droplet control.
D. test2 merge-sensitivity sweep across S in {2, 4, 8} and dot_thresh in {0.5, 0.7, 0.85} across multiple DEMs.
E. Test 4 well-posed cascade attenuation check: B3 outflow peak with vs without upstream M12 cascade,
   true B3 attenuation ratio Q3_max / max(Q12 + q_in3_local), and test of the "B3 filled first" mechanism.
F. Test 7 trajectory-trace diagnostic on ot_meander hybrid(gate2) capped droplets to observe limit cycles and age resets.
"""
import os
import sys
import time
from collections import deque
import numpy as np

_BENCH = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BENCH)
_EXT = os.path.join(_ROOT, "droplet_extraction_code__1_")
for _p in (_ROOT, _BENCH, _EXT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from droplet_hydrology import sim  # noqa: E402
sys.modules.setdefault("sim", sim)
from diag4 import mfd_field  # noqa: E402
from droplet_hydrology.dem_loader import load_dem_suite  # noqa: E402
from test1_analytic_shootout import accumulate_grid, upsample_bilinear, trace_streamlines  # noqa: E402
from test2_dag_extractor import d8_and_mfd, run_dag_extraction  # noqa: E402
from test3_eroded_terrain import make_droplet_eroded_terrain  # noqa: E402
from test4_bowl_cascade import make_cascade_terrain, extract_basins_and_curves, compute_droplet_catchments, predict_steady, simulate_cascade  # noqa: E402
from test5_horn_decoupled import horn_grad  # noqa: E402
from test7_hybrid_horn_mfd import hybrid_field, d8_step_dir  # noqa: E402


def check_a_unconfounded_2x2():
    print("=== CHECK A: UNCONFOUNDED 2x2 (STEPPER x PIT-FILL, maxsteps=4000, edge-cell exit) ===")
    z_er = make_droplet_eroded_terrain(N=128, n_droplets=150000, seed=42)
    dems = {
        "eroded_128": z_er,
        "jacksboro": load_dem_suite()["jacksboro"],
        "ot_badlands": np.load(os.path.join(_BENCH, "_dem_cache", "ot_badlands_COP30.npy")),
        "ot_meander": np.load(os.path.join(_BENCH, "_dem_cache", "ot_meander_COP30.npy")),
    }

    for dname, z in dems.items():
        zf = sim.priority_flood_eps(z, eps=1e-3)
        H, W = z.shape
        rng = np.random.default_rng(0)
        rr, cc = np.mgrid[0:H, 0:W]
        sx0 = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
        sy0 = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
        sub = np.arange(0, sx0.size, max(1, sx0.size // 20000))

        for fill_label, z_cur in [("unfilled", z), ("filled  ", zf)]:
            gy, gx = np.gradient(z_cur)
            fields = [
                ("bilin(grad)", (-gx, -gy)),
                ("Horn 3x3   ", horn_grad(z_cur)),
                ("mfd_fld p=1", mfd_field(z_cur, 1.0)),
                ("mfd_fld p=2", mfd_field(z_cur, 2.0)),
            ]
            for fname, (vx, vy) in fields:
                px, py = sx0[sub].copy(), sy0[sub].copy()
                n = px.size
                outcome = np.zeros(n, np.int8)  # 1=exit, 2=cap, 3=stall
                alive = np.ones(n, dtype=bool)
                for _ in range(4000):
                    ri = np.rint(py[alive])
                    ci = np.rint(px[alive])
                    e = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
                    idx = np.where(alive)[0]
                    if e.any():
                        outcome[idx[e]] = 1
                        alive[idx[e]] = False
                        idx = idx[~e]
                    if idx.size == 0:
                        break
                    a = sim.bilin(vx, px[idx], py[idx])
                    b = sim.bilin(vy, px[idx], py[idx])
                    m = np.hypot(a, b)
                    st = m < 1e-9
                    if st.any():
                        outcome[idx[st]] = 3
                        alive[idx[st]] = False
                        idx, a, b, m = idx[~st], a[~st], b[~st], m[~st]
                    if idx.size == 0:
                        break
                    px[idx] += 0.25 * a / m
                    py[idx] += 0.25 * b / m
                outcome[alive] = 2
                print(
                    f"  [{dname:11s} | {fill_label}] {fname}: "
                    f"exit={(outcome==1).mean()*100:5.1f}% | cap={(outcome==2).mean()*100:5.1f}% | stall={(outcome==3).mean()*100:5.1f}%",
                    flush=True,
                )


def check_b_plane_theta_sweep():
    print("\n=== CHECK B: TEST 1A PLANE THETA-SWEEP (L=100, symmetry cancellation at 22.5 deg) ===")
    H = W = 161
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    x0, y0, L = 20.0, 20.0, 100.0
    angles = [0.0, 7.5, 11.25, 15.0, 22.5, 30.0, 33.75, 37.5, 45.0]

    for th_deg in angles:
        th = np.deg2rad(th_deg)
        ux, uy = np.cos(th), np.sin(th)
        zp = -(ux * xx + uy * yy)
        init1 = np.zeros((H, W))
        init1[int(y0), int(x0)] = 1.0

        def grid_err(A, xxg, yyg, scale):
            sg = (xxg - x0) * ux + (yyg - y0) * uy
            ng = -(xxg - x0) * uy + (yyg - y0) * ux
            band = np.abs(sg - L) <= (0.5 / scale)
            vals = A[band]
            tot = vals.sum()
            mean_n = (ng[band] * vals).sum() / tot
            return float(np.rad2deg(np.arctan2(mean_n, L)))

        e_d8_1 = grid_err(accumulate_grid(zp, "d8", init1), xx, yy, 1.0)
        e_mfd_1 = grid_err(accumulate_grid(zp, "mfd", init1), xx, yy, 1.0)
        e_dinf_1 = grid_err(accumulate_grid(zp, "dinf", init1), xx, yy, 1.0)

        gy, gx = np.gradient(zp)
        d_errs = {}
        for label, (vx, vy) in [
            ("grad", (-gx, -gy)),
            ("mfd1", mfd_field(zp, 1.0)),
            ("mfd2", mfd_field(zp, 2.0)),
        ]:
            px, py = trace_streamlines(vx, vy, np.array([x0]), np.array([y0]), step=0.25, maxsteps=800)
            s = (px[:, 0] - x0) * ux + (py[:, 0] - y0) * uy
            n = -(px[:, 0] - x0) * uy + (py[:, 0] - y0) * ux
            k = np.argmin(np.abs(s - L))
            d_errs[label] = float(np.rad2deg(np.arctan2(n[k], s[k])))

        print(
            f"  theta={th_deg:5.2f} deg | 1x D8={e_d8_1:+6.2f} | 1x MFD={e_mfd_1:+6.2f} | 1x Dinf={e_dinf_1:+6.2f} | "
            f"grad={d_errs['grad']:+6.3f} | mfd_p1={d_errs['mfd1']:+6.3f} | mfd_p2={d_errs['mfd2']:+6.3f}"
        )


def run_ot_meander_dag_variant(zf, mode="baseline", S=4, dot_thresh=0.7, maxsteps=20000, seed=0):
    """Run DAG extraction on ot_meander with configurable D8 fallback mode."""
    t0 = time.time()
    H, W = zf.shape
    SH, SW = H * S, W * S
    vx, vy = mfd_field(zf, 2.0)
    d8x, d8y = d8_step_dir(zf)
    _, _, d8_out = d8_and_mfd(zf)

    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:H, 0:W]
    px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    py = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
    N = px.size

    def cell(x, y):
        return np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)

    def at_edge(x, y):
        r, c = np.rint(y), np.rint(x)
        return (r <= 0) | (r >= H - 1) | (c <= 0) | (c >= W - 1)

    cap = N * 2
    node_x = np.empty(cap, np.float32)
    node_y = np.empty(cap, np.float32)
    node_hx = np.empty(cap, np.float32)
    node_hy = np.empty(cap, np.float32)
    node_next = np.full(cap, -1, np.int32)
    node_w = np.zeros(cap, np.float64)
    node_edge = np.zeros(cap, bool)
    n_nodes = 0

    def ensure_cap(need):
        nonlocal cap, node_x, node_y, node_hx, node_hy, node_next, node_w, node_edge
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
        cap = new_cap

    subgrid_node = np.full(SH * SW, -1, np.int32)
    droplet_root = np.full(N, -1, np.int32)
    a0, b0 = sim.bilin(vx, px, py), sim.bilin(vy, px, py)
    m0 = np.hypot(a0, b0); m0[m0 < 1e-9] = 1.0
    c0, e0 = cell(px, py), at_edge(px, py)
    _, uniq_i, inv_i = np.unique(c0, return_index=True, return_inverse=True)
    ensure_cap(uniq_i.size)
    r_ids = np.arange(n_nodes, n_nodes + uniq_i.size, dtype=np.int32)
    node_x[r_ids], node_y[r_ids] = px[uniq_i], py[uniq_i]
    node_hx[r_ids], node_hy[r_ids] = a0[uniq_i] / m0[uniq_i], b0[uniq_i] / m0[uniq_i]
    node_edge[r_ids] = e0[uniq_i]
    n_nodes += uniq_i.size
    subgrid_node[c0[uniq_i]] = r_ids
    droplet_root[:] = r_ids[inv_i]
    np.add.at(node_w, droplet_root, 1.0)

    active_ids = np.where(~e0[uniq_i])[0]
    cur_node = r_ids[active_ids]
    apx, apy = px[uniq_i[active_ids]].copy(), py[uniq_i[active_ids]].copy()
    alast = c0[uniq_i[active_ids]].copy()
    # Keep a ring buffer of last 8 sub-cells per active trace for sub-cell repeat detection
    hist = np.full((cur_node.size, 8), -1, np.int64)
    hist[:, 0] = alast
    hist_ptr = np.ones(cur_node.size, np.int32)
    fb_steps = 0

    for _ in range(maxsteps):
        if cur_node.size == 0:
            break
        a, b = sim.bilin(vx, apx, apy), sim.bilin(vy, apx, apy)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))

        if mode == "sec4_repeat":
            npx_try = apx + 0.25 * hx_try
            npy_try = apy + 0.25 * hy_try
            nc_try = cell(npx_try, npy_try)
            # Trigger D8 fallback on hypot(vx,vy) < 1e-9 or sub-cell repeat (staying in same sub-cell or revisiting recent 8)
            in_hist = np.any(hist == nc_try[:, None], axis=1)
            need_fb = stall0 | in_hist
        elif mode == "elev_progress":
            npx_try = apx + 0.25 * hx_try
            npy_try = apy + 0.25 * hy_try
            z_cur = sim.bilin(zf, apx, apy)
            z_nxt = sim.bilin(zf, np.clip(npx_try, 0, W - 1), np.clip(npy_try, 0, H - 1))
            # Trigger D8 fallback if velocity vanishes or step fails to strictly descend on zf
            need_fb = stall0 | (z_nxt >= z_cur - 1e-12)
        else:
            need_fb = np.zeros(cur_node.size, dtype=bool)

        if need_fb.any():
            fb_steps += int(need_fb.sum())
            rf = np.clip(np.rint(apy[need_fb]).astype(int), 0, H - 1)
            cf = np.clip(np.rint(apx[need_fb]).astype(int), 0, W - 1)
            a[need_fb], b[need_fb] = d8x[rf, cf], d8y[rf, cf]
            m = np.hypot(a, b)

        stall = m < 1e-9
        m[stall] = 1.0
        hx, hy = a / m, b / m
        apx = np.where(stall, apx, apx + 0.25 * hx)
        apy = np.where(stall, apy, apy + 0.25 * hy)
        out = at_edge(apx, apy)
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
        stay = (~moved) & (~out) & (~stall)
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
            n_nodes += u_pos.size
            empty_c = subgrid_node[nc[u_pos]] < 0
            subgrid_node[nc[u_pos][empty_c]] = new_ids[empty_c]
            node_next[cur_node[nn_idx]] = new_ids[u_inv]
            keep_new = src[~out[src]]
            keep_new_nodes = new_ids[~out[src]]
        else:
            keep_new = np.empty(0, dtype=np.int64)
            keep_new_nodes = np.empty(0, dtype=np.int32)

        if (out & (~moved)).any():
            node_edge[cur_node[out & (~moved)]] = True

        # Update history for continuing traces
        stay_idx = np.where(stay)[0]
        next_idx = np.concatenate([stay_idx, keep_new])
        cur_node = np.concatenate([cur_node[stay_idx], keep_new_nodes])
        apx, apy, alast = apx[next_idx], apy[next_idx], c[next_idx]
        hist = hist[next_idx]
        hist_ptr = hist_ptr[next_idx]
        if keep_new.size > 0:
            # Record new sub-cell into ring buffer for traces that entered new sub-cell
            m_tail = np.arange(stay_idx.size, next_idx.size)
            hist[m_tail, hist_ptr[m_tail] % 8] = alast[m_tail]
            hist_ptr[m_tail] += 1

    node_x, node_y = node_x[:n_nodes], node_y[:n_nodes]
    node_next, node_w, node_edge = node_next[:n_nodes], node_w[:n_nodes], node_edge[:n_nodes]
    indeg = np.zeros(n_nodes, np.int32)
    ve = node_next >= 0
    np.add.at(indeg, node_next[ve], 1)
    q = deque(np.where(indeg == 0)[0].tolist())
    Q = node_w.copy()
    vis = 0
    while q:
        u = q.popleft(); vis += 1
        v = int(node_next[u])
        if v >= 0:
            Q[v] += Q[u]; indeg[v] -= 1
            if indeg[v] == 0: q.append(v)

    term = node_next < 0
    nx = np.where(term, np.arange(n_nodes, dtype=np.int32), node_next)
    for _ in range(20):
        nx = nx[nx]
    reaches_term = term[nx]
    reaches_edge = reaches_term & node_edge[nx]

    bd_all = np.minimum.reduce([node_y, H - 1 - node_y, node_x, W - 1 - node_x])
    dead_all_mask = term & (~node_edge) & (bd_all > 3)
    dead_all_cnt = int(dead_all_mask.sum())
    dead_q100_cnt = int((dead_all_mask & (Q >= 100)).sum())
    dead_qs = sorted(Q[dead_all_mask].tolist())

    P = 2 * (W - 1) + 2 * (H - 1)
    def perim(r, c):
        return np.where(r <= 0, c, np.where(c >= W - 1, (W - 1) + r, np.where(r >= H - 1, (W - 1) + (H - 1) + ((W - 1) - c), 2 * (W - 1) + (H - 1) + ((H - 1) - r))))
    ok_d = reaches_edge[droplet_root]
    end_nodes = nx[droplet_root[ok_d]]
    ex_x = np.clip(np.rint(node_x[end_nodes]), 0, W - 1)
    ex_y = np.clip(np.rint(node_y[end_nodes]), 0, H - 1)
    o8 = d8_out.ravel()[ok_d]
    pd = np.abs(perim(ex_y, ex_x) - perim(o8 // W, o8 % W))
    pd = np.minimum(pd, P - pd)
    d8_agree3 = float((pd <= 3).mean() * 100)

    lk = node_next >= 0
    r_mono = Q[node_next[lk]] / np.maximum(Q[lk], 1e-9)

    print(
        f"  [{mode:13s}] {time.time()-t0:4.2f}s | nodes={n_nodes:6d} | fb_steps={fb_steps:6d} | "
        f"cycles={(1-vis/n_nodes)*100:.4f}% | reaches_edge={reaches_edge.mean()*100:.3f}% | "
        f"dead_int(all)={dead_all_cnt} (Q={dead_qs[:6]}) | dead_int(Q>=100)={dead_q100_cnt} | "
        f"mono<0.9={(r_mono<0.9).mean()*100:.4f}% | D8_agree<=3={d8_agree3:.2f}%",
        flush=True,
    )


def check_c_ot_meander_dag_fallbacks():
    print("\n=== CHECK C: ot_meander DAG FALLBACKS & PER-DROPLET CONTROL ===")
    z = np.load(os.path.join(_BENCH, "_dem_cache", "ot_meander_COP30.npy"))
    zf = sim.priority_flood_eps(z, eps=1e-3)
    H, W = zf.shape

    for mode in ("baseline", "sec4_repeat", "elev_progress"):
        run_ot_meander_dag_variant(zf, mode=mode)

    # Also verify per-droplet control (pure mfd_field p=2 + elevation-progress D8 fallback, 20k stratified, maxsteps=4000)
    vx, vy = mfd_field(zf, 2.0)
    d8x, d8y = d8_step_dir(zf)
    rng = np.random.default_rng(0)
    rr, cc = np.mgrid[0:H, 0:W]
    sx0 = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    sy0 = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
    sub = np.arange(0, sx0.size, max(1, sx0.size // 20000))
    px, py = sx0[sub].copy(), sy0[sub].copy()
    alive = np.ones(px.size, dtype=bool)
    outcome = np.zeros(px.size, np.int8)
    fb_cnt = 0
    for _ in range(4000):
        ri, ci = np.rint(py[alive]), np.rint(px[alive])
        e = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
        idx = np.where(alive)[0]
        if e.any():
            outcome[idx[e]] = 1
            alive[idx[e]] = False
            idx = idx[~e]
        if idx.size == 0:
            break
        a, b = sim.bilin(vx, px[idx], py[idx]), sim.bilin(vy, px[idx], py[idx])
        m = np.hypot(a, b)
        stall = m < 1e-9
        hx_try = np.where(stall, 0.0, a / np.where(stall, 1.0, m))
        hy_try = np.where(stall, 0.0, b / np.where(stall, 1.0, m))
        zc = sim.bilin(zf, px[idx], py[idx])
        zn = sim.bilin(zf, np.clip(px[idx] + 0.25 * hx_try, 0, W - 1), np.clip(py[idx] + 0.25 * hy_try, 0, H - 1))
        fb = stall | (zn >= zc - 1e-12)
        if fb.any():
            fb_cnt += int(fb.sum())
            rf = np.clip(np.rint(py[idx[fb]]).astype(int), 0, H - 1)
            cf = np.clip(np.rint(px[idx[fb]]).astype(int), 0, W - 1)
            a[fb], b[fb] = d8x[rf, cf], d8y[rf, cf]
            m = np.hypot(a, b)
        st2 = m < 1e-9
        if st2.any():
            outcome[idx[st2]] = 3
            alive[idx[st2]] = False
            idx, a, b, m = idx[~st2], a[~st2], b[~st2], m[~st2]
        px[idx] += 0.25 * a / m
        py[idx] += 0.25 * b / m
    outcome[alive] = 2
    print(f"  [per-droplet control] mfd_field p=2 + elev_progress D8fb: exit={(outcome==1).mean()*100:.2f}% | cap={(outcome==2).mean()*100:.2f}% | fb_steps={fb_cnt}")


def check_d_dag_sensitivity():
    print("\n=== CHECK D: DAG MERGE SENSITIVITY (S and dot_thresh ACROSS DEMS) ===")
    dems = load_dem_suite()
    dems["ot_badlands"] = np.load(os.path.join(_BENCH, "_dem_cache", "ot_badlands_COP30.npy"))
    dems["ot_canyon"] = np.load(os.path.join(_BENCH, "_dem_cache", "ot_canyon_COP30.npy"))

    for name in ("jacksboro", "canyon_az", "meander_ms", "fan_nv", "ot_badlands", "ot_canyon"):
        zf = sim.priority_flood_eps(dems[name], eps=1e-3)
        H, W = zf.shape
        _, _, d8_out = d8_and_mfd(zf)
        P = 2 * (W - 1) + 2 * (H - 1)
        def perim(r, c):
            return np.where(r <= 0, c, np.where(c >= W - 1, (W - 1) + r, np.where(r >= H - 1, (W - 1) + (H - 1) + ((W - 1) - c), 2 * (W - 1) + (H - 1) + ((H - 1) - r))))

        for S, dot in [(2, 0.7), (4, 0.5), (4, 0.7), (4, 0.85), (8, 0.7)]:
            res = run_dag_extraction(zf, S=S, dot_thresh=dot)
            Q = res["Q"]
            dn = res["node_next"]
            lk = dn >= 0
            r_mono = Q[dn[lk]] / np.maximum(Q[lk], 1e-9)
            term = dn < 0
            bd_all = np.minimum.reduce([res["node_y"], H - 1 - res["node_y"], res["node_x"], W - 1 - res["node_x"]])
            dead_mask = term & (~res["node_edge"]) & (bd_all > 3)
            dead_all = int(dead_mask.sum())
            dead_q100 = int((dead_mask & (Q >= 100)).sum())

            ok_d = res["reaches_edge"][res["droplet_root"]]
            end_nodes = res["nx"][res["droplet_root"][ok_d]]
            ex_x = np.clip(np.rint(res["node_x"][end_nodes]), 0, W - 1)
            ex_y = np.clip(np.rint(res["node_y"][end_nodes]), 0, H - 1)
            o8 = d8_out.ravel()[ok_d]
            pd = np.abs(perim(ex_y, ex_x) - perim(o8 // W, o8 % W))
            pd = np.minimum(pd, P - pd)
            d8_ag3 = float((pd <= 3).mean() * 100)
            print(
                f"  [{name:11s}] S={S} dot={dot:.2f} | {res['elapsed']:4.2f}s | nodes={res['n_nodes']:6d} | "
                f"cyc={res['cycle_frac']*100:.3f}% | edge={res['reaches_edge'].mean()*100:.2f}% | "
                f"dead(all/Q>=100)={dead_all}/{dead_q100} | mono<0.9={(r_mono<0.9).mean()*100:.3f}% | D8<=3={d8_ag3:.2f}%",
                flush=True,
            )


def check_e_test4_attenuation():
    print("\n=== CHECK E: TEST 4 WELL-POSED CASCADE ATTENUATION ===")
    z, _, _ = make_cascade_terrain()
    info = extract_basins_and_curves(z)
    drop_c, _, _ = compute_droplet_catchments(z, info)
    K_STORM, T0, T1, MULT, T_END, DT = 8.0, 10.0, 35.0, 5.5, 160.0, 0.005
    h1_0, h2_0, h3_0, _ = predict_steady(info, drop_c, K_STORM)
    V0_eq = (
        float(np.interp(h1_0, info["hs1"], info["V1"])),
        float(np.interp(h2_0, info["hs2"], info["V2"])),
        float(np.interp(h3_0, info["hs3"], info["V3"])),
    )
    rain_fn = lambda t: MULT if T0 <= t < T1 else 1.0

    # 1. Standard cascade (from eq V0_eq)
    sim_casc = simulate_cascade(info, drop_c, k=K_STORM, T=T_END, dt=DT, rain_fn=rain_fn, V0=V0_eq)
    q_in3_local = np.array([rain_fn(t) * drop_c[2] for t in sim_casc["ts"]])
    b3_in_tot = sim_casc["Q12"] + q_in3_local
    b3_ratio_same_denom = sim_casc["Q3"].max() / b3_in_tot.max()

    # 2. Isolated B3 without upstream M12 spill (pass A_catch = (0, 0, drop_c[2]) so Q12 == 0)
    sim_no_m12 = simulate_cascade(info, (0, 0, drop_c[2]), k=K_STORM, T=T_END, dt=DT, rain_fn=rain_fn, V0=(0.0, 0.0, V0_eq[2]))

    # 3. Same cascade but starting empty B3 (V3(0) = 0, testing "B3 filled first" timing)
    sim_empty_b3 = simulate_cascade(info, drop_c, k=K_STORM, T=T_END, dt=DT, rain_fn=rain_fn, V0=(V0_eq[0], V0_eq[1], 0.0))
    sp12_on = np.where(sim_empty_b3["Q12"] > 1.0)[0]
    sp3_on = np.where(sim_empty_b3["Q3"] > 1.0)[0]
    b3_in_empty = sim_empty_b3["Q12"] + np.array([rain_fn(t) * drop_c[2] for t in sim_empty_b3["ts"]])

    # 4. Short storm D=4.0 (t in [10, 14)) from empty B3 where B3 hasn't filled before M12 spills
    rain_short = lambda t: MULT if 10.0 <= t < 14.0 else 1.0
    sim_short = simulate_cascade(info, drop_c, k=K_STORM, T=60.0, dt=DT, rain_fn=rain_short, V0=(V0_eq[0], V0_eq[1], 0.0))
    b3_in_short = sim_short["Q12"] + np.array([rain_short(t) * drop_c[2] for t in sim_short["ts"]])

    print(f"  Standard cascade (eq): Q12_max={sim_casc['Q12'].max():.1f}, q_in3_local_max={q_in3_local.max():.1f}, "
          f"B3_total_in_max={b3_in_tot.max():.1f}, Q3_max={sim_casc['Q3'].max():.1f}, B3_out/B3_total_in={b3_ratio_same_denom:.3f}")
    print(f"  Isolated B3 (no M12) : Q3_max={sim_no_m12['Q3'].max():.1f}, B3_out/B3_local_in={sim_no_m12['Q3'].max()/q_in3_local.max():.3f} "
          f"(upstream cascade adds +{sim_casc['Q3'].max()-sim_no_m12['Q3'].max():.1f} to B3 peak)")
    print(f"  Empty B3 (V3=0, D=25): M12_spill t={sim_empty_b3['ts'][sp12_on[0]]:.2f}, B3_spill t={sim_empty_b3['ts'][sp3_on[0]]:.2f} | "
          f"Q3_max={sim_empty_b3['Q3'].max():.1f}, B3_out/B3_total_in={sim_empty_b3['Q3'].max()/b3_in_empty.max():.3f}")
    print(f"  Empty B3 (V3=0, D=4) : Q12_max={sim_short['Q12'].max():.1f}, B3_total_in_max={b3_in_short.max():.1f}, "
          f"Q3_max={sim_short['Q3'].max():.1f}, B3_out/B3_total_in={sim_short['Q3'].max()/b3_in_short.max():.3f}")


def check_f_test7_limit_cycles():
    print("\n=== CHECK F: TEST 7 ot_meander HYBRID(gate2) TRAJECTORY TRACE DIAGNOSTIC ===")
    z = np.load(os.path.join(_BENCH, "_dem_cache", "ot_meander_COP30.npy"))
    zf = sim.priority_flood_eps(z, eps=1e-3)
    H, W = zf.shape
    vx, vy, _ = hybrid_field(zf, gate="gate2")

    rng = np.random.default_rng(0)
    rr, cc = np.mgrid[0:H, 0:W]
    sx0 = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    sy0 = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
    sub = np.arange(0, sx0.size, max(1, sx0.size // 20000))
    px, py = sx0[sub].copy(), sy0[sub].copy()
    alive = np.ones(px.size, dtype=bool)
    S = 4
    SH, SW = H * S, W * S
    def cell(x, y):
        return np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)

    alast = cell(px, py)
    age = np.zeros(px.size, np.int32)
    max_age_seen = np.zeros(px.size, np.int32)
    c_changes = np.zeros(px.size, np.int32)

    for _ in range(4000):
        ri, ci = np.rint(py[alive]), np.rint(px[alive])
        e = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
        idx = np.where(alive)[0]
        if e.any():
            alive[idx[e]] = False
            idx = idx[~e]
        if idx.size == 0:
            break
        a, b = sim.bilin(vx, px[idx], py[idx]), sim.bilin(vy, px[idx], py[idx])
        m = np.hypot(a, b)
        st = m < 1e-9
        if st.any():
            alive[idx[st]] = False
            idx, a, b, m = idx[~st], a[~st], b[~st], m[~st]
        if idx.size == 0:
            break
        px[idx] += 0.25 * a / m
        py[idx] += 0.25 * b / m
        c = cell(px[idx], py[idx])
        moved = c != alast[idx]
        c_changes[idx[moved]] += 1
        age[idx] = np.where(moved, 0, age[idx] + 1)
        max_age_seen[idx] = np.maximum(max_age_seen[idx], age[idx])
        alast[idx] = c

    capped = np.where(alive)[0]
    print(f"  Capped droplets: {capped.size}/{px.size} ({capped.size/px.size*100:.1f}%)")
    if capped.size > 0:
        print(f"  Among capped: max_age_seen median={np.median(max_age_seen[capped]):.0f}, p95={np.percentile(max_age_seen[capped],95):.0f}, max={max_age_seen[capped].max()}")
        print(f"  Among capped: sub-cell transitions (c != alast) median={np.median(c_changes[capped]):.0f}, min={c_changes[capped].min()}")
        never_aged_12 = (max_age_seen[capped] <= 12).mean() * 100
        print(f"  Share of capped droplets that NEVER hit age > 12 (due to c != alast resets): {never_aged_12:.1f}%")

        # Trace 3 sample capped droplets over 32 steps from step 4000 to inspect exact loop geometry
        for k in range(min(3, capped.size)):
            i0 = capped[k]
            tx, ty = float(px[i0]), float(py[i0])
            pts, cells = [], []
            for _ in range(24):
                a = float(sim.bilin(vx, np.array([tx]), np.array([ty]))[0])
                b = float(sim.bilin(vy, np.array([tx]), np.array([ty]))[0])
                m = np.hypot(a, b)
                tx += 0.25 * a / m
                ty += 0.25 * b / m
                pts.append((round(tx, 3), round(ty, 3)))
                cells.append(int(cell(np.array([tx]), np.array([ty]))[0]))
            uniq_c = len(set(cells))
            print(f"  Sample trace {k}: 24 steps visit {uniq_c} distinct sub-cells; first 10 coords = {pts[:10]}")


if __name__ == "__main__":
    t0 = time.time()
    check_a_unconfounded_2x2()
    check_b_plane_theta_sweep()
    check_c_ot_meander_dag_fallbacks()
    check_d_dag_sensitivity()
    check_e_test4_attenuation()
    check_f_test7_limit_cycles()
    print(f"\nTotal audit runtime: {time.time()-t0:.1f}s")
