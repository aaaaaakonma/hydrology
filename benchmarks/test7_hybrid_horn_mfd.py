"""Test 7: Hybrid Option (b) -- Horn 3x3 on clean downhill slopes, mfd_field (p=2) fallback in channels/pits.

Pre-registered hypotheses:
1. Plane (0..45 deg) and Cone (r in [10, 50]): both Gate 1 and Gate 2 select Horn 3x3 on 100%
   of cells, giving 0.000000 deg plane error and 0.0303 deg max / 0.0050 deg rms cone error.
2. Unfilled V-crease (5:1): Gate 1 exits 100% with rmse < 0.12 cells (beating mfd_field's 32.1%).
3. Pit-filled real DEMs (jacksboro, ot_badlands, ot_meander):
   - Gate 1 alone (downhill check only) may still oscillate across narrow channels (< 95% exit).
   - Gate 2 (downhill check + dot(Horn, MFD) > 0.5) reaches >= 99.5% exit and >= 98.5% D8 agreement.
4. Adding 1-step D8 fallback on bilinear zero/cycle traps fixes ot_meander DAG exit from 95.43% to >= 99.9%.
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
from droplet_hydrology.dem_loader import load_jacksboro  # noqa: E402
from test2_dag_extractor import d8_and_mfd  # noqa: E402
from test5_horn_decoupled import horn_grad  # noqa: E402

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def hybrid_field(zf, p_mfd=2.0, gate="gate2"):
    """Select unit Horn 3x3 vector where cleanly downhill (and aligned with MFD in gate2), else mfd_field."""
    H, W = zf.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    hx, hy = horn_grad(zf)
    hm = np.hypot(hx, hy)
    h_ok = hm > 1e-12
    hux = np.where(h_ok, hx / np.where(h_ok, hm, 1.0), 0.0)
    huy = np.where(h_ok, hy / np.where(h_ok, hm, 1.0), 0.0)

    mx, my = mfd_field(zf, p=p_mfd)
    mm = np.hypot(mx, my)
    m_ok = mm > 1e-12
    mux = np.where(m_ok, mx / np.where(m_ok, mm, 1.0), 0.0)
    muy = np.where(m_ok, my / np.where(m_ok, mm, 1.0), 0.0)

    # Check if 0.5 and 1.0 cell steps along Horn go strictly downhill on zf
    z_half = sim.bilin(zf, np.clip(xx + 0.5 * hux, 0, W - 1), np.clip(yy + 0.5 * huy, 0, H - 1))
    z_full = sim.bilin(zf, np.clip(xx + 1.0 * hux, 0, W - 1), np.clip(yy + 1.0 * huy, 0, H - 1))
    downhill = h_ok & (z_half < zf - 1e-9) & (z_full < z_half - 1e-9)

    if gate == "gate1":
        use_horn = downhill
    elif gate == "gate2":
        # Also require Horn to stay within 60 deg of MFD hemisphere when MFD is nonzero
        dot = hux * mux + huy * muy
        use_horn = downhill & ((~m_ok) | (dot > 0.5))
    else:
        raise ValueError(gate)

    vx = np.where(use_horn, hux, mux)
    vy = np.where(use_horn, huy, muy)
    horn_frac = float(use_horn[1:-1, 1:-1].mean())
    return vx, vy, horn_frac


def test_analytic():
    print("=== 1. PLANE & CONE ===")
    N = 33
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    thetas = np.linspace(0, 45, 451)
    for gate in ("gate1", "gate2"):
        errs = []
        for th in thetas:
            r = np.deg2rad(th)
            z = -(np.cos(r) * xx + np.sin(r) * yy)
            vx, vy, _ = hybrid_field(z, gate=gate)
            errs.append(np.rad2deg(np.arctan2(vy[16, 16], vx[16, 16])) - th)
        print(f"  plane hybrid ({gate}): max|err|={np.abs(errs).max():.6f} deg")

    M = 129
    cy = cx = 64
    Y, X = np.mgrid[0:M, 0:M].astype(np.float64)
    R = np.hypot(X - cx, Y - cy)
    zc = 200.0 - R
    mask = (R >= 10) & (R <= 50)
    true_ang = np.arctan2(Y - cy, X - cx)

    for gate in ("gate1", "gate2"):
        vx, vy, hf = hybrid_field(zc, gate=gate)
        d = np.rad2deg((np.arctan2(vy, vx) - true_ang + np.pi) % (2 * np.pi) - np.pi)
        print(f"  cone  hybrid ({gate}): horn_used={hf*100:5.1f}% | max|err|={np.abs(d[mask]).max():.4f} deg | rms={np.sqrt((d[mask]**2).mean()):.4f} deg")


def test_v_crease():
    print("\n=== 2. UNFILLED OFF-AXIS V-CREASE (22.5 deg) ===")
    H = W = 161
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    th = np.deg2rad(22.5)
    ux, uy = np.cos(th), np.sin(th)
    s_g = xx * ux + yy * uy
    n_g = -xx * uy + yy * ux
    n0 = -80.0 * uy + 80.0 * ux
    nc_fn = lambda s: n0 + 10.0 * np.sin(2.0 * np.pi * s / 90.0)
    rng = np.random.default_rng(0)
    sxu = np.clip((xx + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    syu = np.clip((yy + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)

    for label, cw in [("V-crease (5:1)", 0.5), ("V-crease (20:1)", 2.0)]:
        z = -0.1 * s_g + cw * np.abs(n_g - nc_fn(s_g))
        print(f"  -- {label} --")
        for gate in ("gate1", "gate2"):
            vx, vy, hf = hybrid_field(z, gate=gate)
            s0 = 30.0
            n_st = nc_fn(s0)
            px = np.array([s0 * ux - n_st * uy])
            py = np.array([s0 * uy + n_st * ux])
            xs, ys = [px[0]], [py[0]]
            for _ in range(1200):
                a, b = sim.bilin(vx, px, py), sim.bilin(vy, px, py)
                m = np.hypot(a, b)
                if m[0] < 1e-12:
                    break
                px += 0.25 * a / m
                py += 0.25 * b / m
                xs.append(px[0])
                ys.append(py[0])
                if px[0] < 0 or px[0] > W - 1 or py[0] < 0 or py[0] > H - 1:
                    break
            xs, ys = np.array(xs), np.array(ys)
            ps = xs * ux + ys * uy
            pn = -xs * uy + ys * ux
            m_ev = (ps >= 55.0) & (ps <= 135.0)
            tr_str = f"rmse={np.sqrt(((pn[m_ev]-nc_fn(ps[m_ev]))**2).mean()):.3f} | end_s={ps[-1]:.1f}" if m_ev.any() else f"STALLED (end_s={ps[-1]:.1f})"

            pxu, pyu = sxu.copy(), syu.copy()
            alive = np.ones(pxu.size, dtype=bool)
            for _ in range(1200):
                if not alive.any():
                    break
                idx = np.where(alive)[0]
                a, b = sim.bilin(vx, pxu[idx], pyu[idx]), sim.bilin(vy, pxu[idx], pyu[idx])
                mm = np.hypot(a, b)
                ok = mm > 1e-12
                if not ok.all():
                    alive[idx[~ok]] = False
                    idx, a, b, mm = idx[ok], a[ok], b[ok], mm[ok]
                pxu[idx] += 0.25 * a / mm
                pyu[idx] += 0.25 * b / mm
                out = (pxu[idx] < 0) | (pxu[idx] > W - 1) | (pyu[idx] < 0) | (pyu[idx] > H - 1)
                alive[idx[out]] = False
            exited = (pxu < 0) | (pxu > W - 1) | (pyu < 0) | (pyu > H - 1)
            print(f"    hybrid ({gate}): horn={hf*100:4.1f}% | {tr_str:28s} | uniform_exit={exited.mean()*100:.1f}%")


def d8_step_dir(zf):
    """Per-cell steepest D8 unit vector (guaranteed downhill on priority-flooded zf)."""
    H, W = zf.shape
    best = np.full((H, W), -1)
    bs = np.zeros((H, W))
    for k, (dr, dc) in enumerate(NB):
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = zf[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        s = (zf - sh) / np.hypot(dr, dc)
        m = s > bs
        bs[m] = s[m]
        best[m] = k
    ux = np.array([dc / np.hypot(dr, dc) for dr, dc in NB] + [0.0])
    uy = np.array([dr / np.hypot(dr, dc) for dr, dc in NB] + [0.0])
    return ux[best], uy[best]


def test_real_filled_dems():
    print("\n=== 3. PIT-FILLED REAL DEMS (maxsteps=4000, edge-cell exit) ===")
    dems = {
        "jacksboro": load_jacksboro(),
        "ot_badlands": np.load(os.path.join(_BENCH, "_dem_cache", "ot_badlands_COP30.npy")),
        "ot_meander": np.load(os.path.join(_BENCH, "_dem_cache", "ot_meander_COP30.npy")),
    }
    for dname, z in dems.items():
        zf = sim.priority_flood_eps(z, eps=1e-3)
        H, W = zf.shape
        _, _, d8_out = d8_and_mfd(zf)
        d8x, d8y = d8_step_dir(zf)
        P = 2 * (W - 1) + 2 * (H - 1)

        def perim(r, c):
            return np.where(r <= 0, c, np.where(c >= W - 1, (W - 1) + r, np.where(r >= H - 1, (W - 1) + (H - 1) + ((W - 1) - c), 2 * (W - 1) + (H - 1) + ((H - 1) - r))))

        rng = np.random.default_rng(0)
        rr, cc = np.mgrid[0:H, 0:W]
        sx0 = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
        sy0 = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
        sub = np.arange(0, sx0.size, max(1, sx0.size // 20000))

        for label, (vx, vy, hf), use_d8_fb in [
            ("hybrid gate1", hybrid_field(zf, gate="gate1"), False),
            ("hybrid gate2", hybrid_field(zf, gate="gate2"), False),
            ("hybrid gate2+D8fb", hybrid_field(zf, gate="gate2"), True),
            ("mfd_field p=2", (*mfd_field(zf, 2.0), 0.0), False),
        ]:
            px, py = sx0[sub].copy(), sy0[sub].copy()
            n = px.size
            outcome = np.zeros(n, np.int8)
            alive = np.ones(n, dtype=bool)
            for t in range(4000):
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
                a, b = sim.bilin(vx, px[idx], py[idx]), sim.bilin(vy, px[idx], py[idx])
                m = np.hypot(a, b)
                st = m < 1e-9
                if st.any() and use_d8_fb:
                    # Bilinear stagnation fallback: use steepest D8 cell vector
                    r_st = np.clip(np.rint(py[idx[st]]).astype(int), 0, H - 1)
                    c_st = np.clip(np.rint(px[idx[st]]).astype(int), 0, W - 1)
                    a[st] = d8x[r_st, c_st]
                    b[st] = d8y[r_st, c_st]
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

            ok = outcome == 1
            if ok.any():
                ex_r = np.clip(np.rint(py[ok]), 0, H - 1)
                ex_c = np.clip(np.rint(px[ok]), 0, W - 1)
                o8 = d8_out.ravel()[sub[ok]]
                pd = np.abs(perim(ex_r, ex_c) - perim(o8 // W, o8 % W))
                pd = np.minimum(pd, P - pd)
                ag3 = (pd <= 3).mean() * 100
            else:
                ag3 = 0.0
            print(
                f"  [{dname:11s}] {label:18s}: horn={hf*100:4.1f}% | exit={(outcome==1).mean()*100:5.1f}% | "
                f"cap={(outcome==2).mean()*100:4.1f}% | stall={(outcome==3).mean()*100:4.1f}% | D8_agree<=3={ag3:5.1f}%"
            )


def test_ot_meander_dag_d8fb():
    """Test whether 1-step D8 fallback on bilinear stalls/loops cures ot_meander DAG 95.43% exit."""
    print("\n=== 4. FULL DAG ON ot_meander WITH hybrid(gate2) + D8 STAGNATION/LOOP FALLBACK ===")
    z = np.load(os.path.join(_BENCH, "_dem_cache", "ot_meander_COP30.npy"))
    zf = sim.priority_flood_eps(z, eps=1e-3)
    H, W = zf.shape
    S = 4
    SH, SW = H * S, W * S
    vx, vy, hf = hybrid_field(zf, gate="gate2")
    d8x, d8y = d8_step_dir(zf)
    _, _, d8_out = d8_and_mfd(zf)

    t0 = time.time()
    rng = np.random.default_rng(0)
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
    age = np.zeros(cur_node.size, np.int32)
    fb_steps = 0

    for t in range(20000):
        if cur_node.size == 0:
            break
        a, b = sim.bilin(vx, apx, apy), sim.bilin(vy, apx, apy)
        m = np.hypot(a, b)
        # Use D8 cell fallback if bilinear velocity vanishes OR droplet has stayed >10 steps in same/oscillating area
        need_fb = (m < 1e-6) | (age > 12)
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
        age = np.where(moved, 0, age + 1)

        ex_node = np.where(moved, subgrid_node[c], -1)
        has_ex = ex_node >= 0
        aligned = np.zeros(cur_node.size, dtype=bool)
        if has_ex.any():
            en = ex_node[has_ex]
            aligned[has_ex] = (hx[has_ex] * node_hx[en] + hy[has_ex] * node_hy[en]) > 0.7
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
        stay_idx = np.where(stay)[0]
        next_idx = np.concatenate([stay_idx, keep_new])
        cur_node = np.concatenate([cur_node[stay_idx], keep_new_nodes])
        apx, apy, alast, age = apx[next_idx], apy[next_idx], c[next_idx], age[next_idx]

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
    reaches_edge = term[nx] & node_edge[nx]
    bd = np.minimum.reduce([node_y[Q >= 100], H - 1 - node_y[Q >= 100], node_x[Q >= 100], W - 1 - node_x[Q >= 100]])
    dead_int = int(((node_next[Q >= 100] < 0) & (bd > 3)).sum())
    print(f"  [ot_meander] hybrid(gate2)+D8fb: {time.time()-t0:.2f}s | horn={hf*100:.1f}% | fb_steps={fb_steps} | "
          f"cycles={(1-vis/n_nodes)*100:.3f}% | reaches_edge={reaches_edge.mean()*100:.2f}% | dead_int(Q>=100)={dead_int}")


if __name__ == "__main__":
    t0 = time.time()
    test_analytic()
    test_v_crease()
    test_real_filled_dems()
    test_ot_meander_dag_d8fb()
    print(f"\nDone in {time.time()-t0:.1f}s")
