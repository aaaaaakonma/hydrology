"""Hydrology-Coupled Particle Eroder (No Thermal Relaxation).

Couples continuous particle erosion/deposition with death-informed hydrology:
1. Sea-level & border baselevel sinks (z <= sea_level -> ocean outlet).
2. Depression-tree + aridity equilibrium (k = E/P) every epoch:
   - Dry / closed equilibrium lakes (h_eq < h_spill): 100% sediment trapping,
     shoreline-delta + bed aggradation toward h_spill, no fake cross-rim spill.
   - Spilling lakes (h_eq == h_spill): Brune residence-time trap efficiency eta_trap
     deposits sediment inside the lake, attenuates water by alpha = Q_out / Q_in,
     and releases sediment-starved 'hungry water' at spill_out_rc to incise spillways.
3. Coupled stream-power capacity C_cap = K_c * Q_coupled^m_q * S^n_s using the
   death-attenuated discharge field Q_grid(r, c), bilinear 2x2 mass-conserving splatting,
   and mfd_field(z_eff) micro-pit/stall rescue (zero thermal relaxation).
"""
import time
import numpy as np
from scipy.ndimage import maximum_filter

import sim
from depression_tree import build_depression_tree
from death_infill_solver import (
    build_raw_unfilled_field,
    _d8_open_dir,
    compute_hillslope_and_spill_links,
    solve_aridity_equilibrium,
    build_death_informed_surface,
    build_death_attenuated_dag,
)
from sediment_infill import deposit_sediment_step


def bilin(F, x, y):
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


def _splat_bilinear(arr, x, y, val, mask=None):
    """Add `val` to 2D `arr` using exact bilinear 2x2 weights; returns (total_applied, per_particle_applied)."""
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

    # Apply only on valid mask cells and return exact sum applied per particle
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


def compute_coupled_q_grid(z_eff, sink_basin, spill_mask_id, spill_node_alpha, outlet_mask=None, step=0.25, maxsteps=6000, seed=0):
    """Compute 1x1 death-attenuated discharge Q_grid(H, W) by tracing 1 jittered droplet per land cell."""
    H, W = z_eff.shape
    empty_tie = np.zeros((H, W), dtype=np.int32)
    tree_eff = dict(open_terrace_dist=empty_tie)
    vx, vy = build_raw_unfilled_field(z_eff, tree_eff, p=2.0)
    d8x, d8y = _d8_open_dir(z_eff, tree_eff)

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
    w = np.ones(N, dtype=np.float64)
    Q_flat = np.zeros(H * W, dtype=np.float64)
    if N == 0:
        return Q_flat.reshape(H, W), vx, vy, d8x, d8y

    def cell_idx(x, y):
        r = np.clip(np.rint(y).astype(np.int64), 0, H - 1)
        c = np.clip(np.rint(x).astype(np.int64), 0, W - 1)
        return r * W + c, r, c

    c_cur, r0, c0 = cell_idx(px, py)
    np.add.at(Q_flat, c_cur, w)

    # Track last spilling lake ID to apply evaporative attenuation alpha once per lake exit
    last_sp = spill_mask_id[r0, c0].copy()
    last_cell = c_cur.copy()

    # Sub-cell loop history for sec4_repeat D8 fallback
    S = 4
    SH, SW = H * S, W * S
    def subcell(x, y):
        return (
            np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW
            + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)
        )

    hist = np.full((N, 8), -1, dtype=np.int64)
    hist[:, 0] = subcell(px, py)
    hist_ptr = np.ones(N, dtype=np.int32)
    ids = np.arange(N, dtype=np.int64)

    for _ in range(maxsteps):
        if ids.size == 0:
            break
        ri = np.clip(np.rint(py).astype(int), 0, H - 1)
        ci = np.clip(np.rint(px).astype(int), 0, W - 1)
        out = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
        if outlet_mask is not None:
            out |= outlet_mask[ri, ci]
        snk = sink_basin[ri, ci] >= 0
        done = out | snk | (w <= 1e-12)
        if done.any():
            k = ~done
            ids, px, py, w, last_cell, last_sp, hist, hist_ptr = (
                ids[k], px[k], py[k], w[k], last_cell[k], last_sp[k], hist[k], hist_ptr[k]
            )
        if ids.size == 0:
            break

        a = sim.bilin(vx, px, py)
        b = sim.bilin(vy, px, py)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx_try = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy_try = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))
        sc_try = subcell(px + step * hx_try, py + step * hy_try)
        need_fb = stall0 | np.any(hist == sc_try[:, None], axis=1)
        if need_fb.any():
            rf = np.clip(np.rint(py[need_fb]).astype(int), 0, H - 1)
            cf = np.clip(np.rint(px[need_fb]).astype(int), 0, W - 1)
            a[need_fb] = d8x[rf, cf]
            b[need_fb] = d8y[rf, cf]
            m = np.hypot(a, b)

        stall = m < 1e-9
        if stall.any():
            k2 = ~stall
            ids, px, py, w, last_cell, last_sp, hist, hist_ptr, a, b, m = (
                ids[k2], px[k2], py[k2], w[k2], last_cell[k2], last_sp[k2], hist[k2], hist_ptr[k2], a[k2], b[k2], m[k2]
            )
        if ids.size == 0:
            break

        px += step * a / m
        py += step * b / m
        c_new, rn, cn = cell_idx(px, py)
        sc_new = subcell(px, py)
        sc_moved = sc_new != hist[np.arange(ids.size), (hist_ptr - 1) % 8]
        if sc_moved.any():
            mi = np.flatnonzero(sc_moved)
            hist[mi, hist_ptr[mi] % 8] = sc_new[mi]
            hist_ptr[mi] += 1

        # Apply evaporative attenuation when exiting a spilling lake
        cur_sp = spill_mask_id[rn, cn]
        exited_sp = (last_sp >= 0) & (cur_sp != last_sp)
        if exited_sp.any():
            w[exited_sp] *= spill_node_alpha[last_sp[exited_sp]]
        last_sp = cur_sp

        moved_cell = c_new != last_cell
        if moved_cell.any():
            np.add.at(Q_flat, c_new[moved_cell], w[moved_cell])
            last_cell = c_new

    return Q_flat.reshape(H, W), vx, vy, d8x, d8y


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
        if mode in ("dry", "eq_lake", "merged_closed"):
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


def _deposit_lake_pool(z, hydro, basin_sed_pool, delta_deposits):
    """Deposit trapped lake sediment horizontally from basin floor up (capped at h_spill).

    Avoids localized 3x3 inlet mounds that fragment shallow/complex lakes into artificial micro-basins.
    Returns total sediment volume actually deposited on terrain and any overflow if a basin hit h_spill.
    """
    z_flat = z.ravel()
    total_deposited = 0.0
    total_overflow = 0.0

    pool = dict(basin_sed_pool)
    for (nid, _r_e, _c_e), amt in delta_deposits.items():
        if amt > 1e-12:
            pool[nid] = pool.get(nid, 0.0) + amt

    for nid, vol in pool.items():
        if vol <= 1e-12:
            continue
        pxs = hydro["basin_pixels"][nid]
        if pxs is None or pxs.size == 0:
            total_overflow += vol
            continue
        h_sp = hydro["basin_h_spill"][nid]
        vals = z_flat[pxs]
        cap = float(np.maximum(h_sp - vals, 0.0).sum())
        if cap <= 1e-12:
            total_overflow += vol
            continue
        dep = min(vol, cap)
        if dep >= cap - 1e-12:
            z_flat[pxs] = np.maximum(vals, h_sp)
        else:
            # Exact horizontal bed infill up to z_bed
            svals = np.sort(vals)
            uz, counts = np.unique(svals, return_counts=True)
            cum = np.cumsum(counts).astype(np.float64)
            keep = uz <= h_sp + 1e-12
            hs = uz[keep]
            A = cum[keep]
            if hs.size == 0:
                total_overflow += vol
                continue
            if hs[-1] < h_sp - 1e-12:
                hs = np.append(hs, h_sp)
                A = np.append(A, A[-1])
            V_tab = np.concatenate([[0.0], np.cumsum(A[:-1] * np.diff(hs))])
            z_bed = float(np.interp(dep, V_tab, hs))
            z_flat[pxs] = np.maximum(vals, np.minimum(z_bed, h_sp))
        total_deposited += dep
        total_overflow += max(vol - dep, 0.0)

    return total_deposited, total_overflow


def run_coupled_eroder(
    z0,
    cell_spacing=1.0,
    sea_level=None,
    k=2.5,
    c_brune=1.0,
    n_epochs=5,
    batches_per_epoch=8,
    batch_size=2500,
    max_particle_steps=160,
    step_cells=0.5,
    inertia=0.15,
    K_cap=0.03,
    m_q=0.35,
    m_er=-0.5,
    n_s=1.0,
    min_slope=0.005,
    erode_rate=0.25,
    dep_rate=0.15,
    max_erode_step=0.04,
    seed=42,
    verbose=True,
):
    """Run hydrology-coupled particle eroder (pure hydraulic, zero thermal relaxation).

    Separates transport capacity scaling (Q^m_q with m_q > 0 so trunk rivers carry
    hillslope sediment) from per-particle detachment rate scaling (Q^m_er with
    m_er = -0.5 so ~Q particle visits * Q^-0.5 yields ~Q^0.5 stream-power incision).
    """
    t_start = time.time()
    z = np.array(z0, dtype=np.float64, copy=True)
    H, W = z.shape
    rng = np.random.default_rng(seed)
    baselevel = (
        float(sea_level)
        if sea_level is not None
        else float(np.min(np.r_[z[0, :], z[-1, :], z[:, 0], z[:, -1]]))
    )

    # Mass conservation ledger: sum(z - z0) + sed_exited == 0
    total_eroded_volume = 0.0
    total_hillslope_dep = 0.0
    total_lake_dep = 0.0
    total_coastal_dep = 0.0
    total_sed_exited = 0.0
    history = []

    ds_phys = step_cells * cell_spacing
    hydro = None

    for epoch in range(n_epochs):
        t_ep = time.time()
        hydro = build_hydrology_snapshot(z, sea_level=sea_level, k=k, c_brune=c_brune, seed=seed + epoch)
        Q_grid = hydro["Q_grid"]
        outlet_mask = hydro["outlet_mask"]
        # Widen 1-px DAG Q_grid across a 3x3 land footprint so particles stepping slightly off-centerline
        # do not collapse onto Q=1.0 (which causes adjacent sediment plugs and Q_er^-0.5 pinholes).
        Q_eff = maximum_filter(Q_grid, size=3)
        if outlet_mask is not None:
            Q_eff[outlet_mask] = Q_grid[outlet_mask]
        sink_basin = hydro["sink_basin"]
        spill_mask_id = hydro["spill_mask_id"]
        vx_eff, vy_eff = hydro["vx_eff"], hydro["vy_eff"]
        land_mask = ~outlet_mask if outlet_mask is not None else np.ones((H, W), dtype=bool)
        # Never erode outer 1-cell border
        erodible_mask = land_mask.copy()
        erodible_mask[0, :] = erodible_mask[-1, :] = False
        erodible_mask[:, 0] = erodible_mask[:, -1] = False

        land_rc = np.argwhere(erodible_mask)
        if land_rc.shape[0] == 0:
            break

        # Capacity scale (Q^m_q, m_q > 0) and detachment/deposition rate compensation (Q^m_er, m_er <= 0)
        Q_pos = np.maximum(Q_eff, 1.0)
        Q_pow = np.power(Q_pos, m_q)
        Q_er = np.power(Q_pos, m_er)

        ep_erode = 0.0
        ep_dep_hill = 0.0
        ep_dep_lake = 0.0
        ep_dep_coast = 0.0
        ep_exit_sed = 0.0

        for _ in range(batches_per_epoch):
            gy, gx = np.gradient(z, cell_spacing)
            pick = rng.integers(0, land_rc.shape[0], size=batch_size)
            py = np.clip(land_rc[pick, 0].astype(np.float64) + rng.uniform(-0.45, 0.45, batch_size), 0.5, H - 1.5)
            px = np.clip(land_rc[pick, 1].astype(np.float64) + rng.uniform(-0.45, 0.45, batch_size), 0.5, W - 1.5)
            dx = np.zeros(batch_size, dtype=np.float64)
            dy = np.zeros(batch_size, dtype=np.float64)
            sed = np.zeros(batch_size, dtype=np.float64)
            alive = np.ones(batch_size, dtype=bool)
            # Track spilling lake already traversed so particle exits cleanly past spill_out_rc
            last_sp_nid = np.full(batch_size, -1, dtype=np.int32)

            basin_sed_pool = {}
            delta_deposits = {}

            for _step in range(max_particle_steps):
                if not alive.any():
                    break
                idx = np.flatnonzero(alive)
                px_i = px[idx]
                py_i = py[idx]
                ri = np.clip(np.rint(py_i).astype(int), 0, H - 1)
                ci = np.clip(np.rint(px_i).astype(int), 0, W - 1)

                # 1. Check ocean/border exit
                is_out = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
                if outlet_mask is not None:
                    is_out |= outlet_mask[ri, ci]
                if is_out.any():
                    oi = idx[is_out]
                    if sea_level is not None and outlet_mask is not None:
                        # Deposit coastal delta up to sea_level at entry ocean cell
                        for p_k, rr_k, cc_k in zip(oi.tolist(), ri[is_out].tolist(), ci[is_out].tolist()):
                            s_val = sed[p_k]
                            if s_val > 1e-12:
                                hr = max(sea_level - z[rr_k, cc_k], 0.0)
                                d_c = min(s_val, hr)
                                if d_c > 0.0:
                                    z[rr_k, cc_k] += d_c
                                    ep_dep_coast += d_c
                                    s_val -= d_c
                                ep_exit_sed += s_val
                                sed[p_k] = 0.0
                    else:
                        ep_exit_sed += float(sed[oi].sum())
                        sed[oi] = 0.0
                    alive[oi] = False

                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                px_i, py_i = px[idx], py[idx]
                ri = np.clip(np.rint(py_i).astype(int), 0, H - 1)
                ci = np.clip(np.rint(px_i).astype(int), 0, W - 1)

                # 2. Check terminal / equilibrium lake entry (100% trap + delta deposition)
                snk_id = sink_basin[ri, ci]
                in_term = (snk_id >= 0) & (z[ri, ci] <= hydro["basin_h_eq"][np.maximum(snk_id, 0)] + 1e-6)
                if in_term.any():
                    ti = idx[in_term]
                    for p_k, nid_k, rr_k, cc_k in zip(ti.tolist(), snk_id[in_term].tolist(), ri[in_term].tolist(), ci[in_term].tolist()):
                        s_val = sed[p_k]
                        if s_val > 1e-12:
                            key = (nid_k, rr_k, cc_k)
                            delta_deposits[key] = delta_deposits.get(key, 0.0) + s_val
                            sed[p_k] = 0.0
                    alive[ti] = False

                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                px_i, py_i = px[idx], py[idx]
                ri = np.clip(np.rint(py_i).astype(int), 0, H - 1)
                ci = np.clip(np.rint(px_i).astype(int), 0, W - 1)

                # 3. Check spilling lake entry (Brune trap + evap death + hungry-water spillway exit)
                sp_id = spill_mask_id[ri, ci]
                in_sp = (sp_id >= 0) & (sp_id != last_sp_nid[idx]) & (z[ri, ci] <= hydro["basin_h_spill"][np.maximum(sp_id, 0)] + 1e-6)
                if in_sp.any():
                    si = idx[in_sp]
                    surv_mask = np.ones(si.size, dtype=bool)
                    r_surv = rng.random(si.size)
                    for pos_s, (p_k, nid_k, rr_k, cc_k) in enumerate(zip(si.tolist(), sp_id[in_sp].tolist(), ri[in_sp].tolist(), ci[in_sp].tolist())):
                        eta = hydro["basin_eta_trap"][nid_k]
                        alpha = hydro["basin_alpha"][nid_k]
                        s_val = sed[p_k]
                        trapped = eta * s_val
                        rem_s = s_val - trapped
                        if r_surv[pos_s] > alpha:
                            # Evaporated inside spilling lake: remaining sediment also settles in lake
                            trapped += rem_s
                            rem_s = 0.0
                            alive[p_k] = False
                        else:
                            # Hungry-water survivor exits cleanly at spillway outlet
                            sx, sy = hydro["basin_spill_xy"][nid_k]
                            px[p_k] = np.clip(sx, 0.5, W - 1.5)
                            py[p_k] = np.clip(sy, 0.5, H - 1.5)
                            # Reset momentum to point down local spillway gradient
                            gxs = bilin(gx, np.array([px[p_k]]), np.array([py[p_k]]))[0]
                            gys = bilin(gy, np.array([px[p_k]]), np.array([py[p_k]]))[0]
                            gm = np.hypot(gxs, gys)
                            if gm > 1e-9:
                                dx[p_k], dy[p_k] = -gxs / gm, -gys / gm
                            else:
                                dx[p_k] = bilin(vx_eff, np.array([px[p_k]]), np.array([py[p_k]]))[0]
                                dy[p_k] = bilin(vy_eff, np.array([px[p_k]]), np.array([py[p_k]]))[0]
                            last_sp_nid[p_k] = nid_k
                        sed[p_k] = rem_s
                        if trapped > 1e-12:
                            key = (nid_k, rr_k, cc_k)
                            delta_deposits[key] = delta_deposits.get(key, 0.0) + trapped

                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                px_i, py_i = px[idx], py[idx]

                # 4. Continuous gradient steering + mfd_field(z_eff) micro-pit rescue
                g_x = bilin(gx, px_i, py_i)
                g_y = bilin(gy, px_i, py_i)
                gm = np.hypot(g_x, g_y)
                flat_or_stall = gm < 1e-7
                if flat_or_stall.any():
                    g_x = np.where(flat_or_stall, -bilin(vx_eff, px_i, py_i), g_x)
                    g_y = np.where(flat_or_stall, -bilin(vy_eff, px_i, py_i), g_y)
                    gm = np.hypot(g_x, g_y)

                valid_g = gm >= 1e-12
                ux = np.where(valid_g, -g_x / np.where(valid_g, gm, 1.0), 0.0)
                uy = np.where(valid_g, -g_y / np.where(valid_g, gm, 1.0), 0.0)

                ndx = dx[idx] * inertia + ux * (1.0 - inertia)
                ndy = dy[idx] * inertia + uy * (1.0 - inertia)
                dm = np.hypot(ndx, ndy)
                bad_d = dm < 1e-12
                if bad_d.any():
                    # Rescue stalled particles via coupled routing field
                    vx_r = bilin(vx_eff, px_i[bad_d], py_i[bad_d])
                    vy_r = bilin(vy_eff, px_i[bad_d], py_i[bad_d])
                    ndx[bad_d], ndy[bad_d] = vx_r, vy_r
                    dm = np.hypot(ndx, ndy)
                still_bad = dm < 1e-12
                if still_bad.any():
                    bi = idx[still_bad]
                    ep_exit_sed += float(sed[bi].sum())
                    sed[bi] = 0.0
                    alive[bi] = False
                    keep = ~still_bad
                    idx = idx[keep]
                    px_i, py_i, ndx, ndy, dm = px_i[keep], py_i[keep], ndx[keep], ndy[keep], dm[keep]
                    if idx.size == 0:
                        break

                ndx /= dm
                ndy /= dm
                dx[idx], dy[idx] = ndx, ndy

                nx = np.clip(px_i + step_cells * ndx, 0.0, W - 1.0)
                ny = np.clip(py_i + step_cells * ndy, 0.0, H - 1.0)

                z_old = bilin(z, px_i, py_i)
                z_new = bilin(z, nx, ny)
                dz = z_new - z_old

                # If continuous gradient climbs onto an un-resolved micro-pit lip (dz > 0 while z_eff goes down),
                # re-orient along coupled routing field (vx_eff, vy_eff)
                uphill = dz > 0.0
                if uphill.any():
                    vx_u = bilin(vx_eff, px_i[uphill], py_i[uphill])
                    vy_u = bilin(vy_eff, px_i[uphill], py_i[uphill])
                    vm = np.hypot(vx_u, vy_u)
                    ok_v = vm >= 1e-9
                    if ok_v.any():
                        u_sub = np.flatnonzero(uphill)[ok_v]
                        ndx[u_sub] = vx_u[ok_v] / vm[ok_v]
                        ndy[u_sub] = vy_u[ok_v] / vm[ok_v]
                        dx[idx[u_sub]], dy[idx[u_sub]] = ndx[u_sub], ndy[u_sub]
                        nx[u_sub] = np.clip(px_i[u_sub] + step_cells * ndx[u_sub], 0.0, W - 1.0)
                        ny[u_sub] = np.clip(py_i[u_sub] + step_cells * ndy[u_sub], 0.0, H - 1.0)
                        z_new[u_sub] = bilin(z, nx[u_sub], ny[u_sub])
                        dz[u_sub] = z_new[u_sub] - z_old[u_sub]

                # 5. Coupled transport capacity C_cap = K_cap * Q_coupled^m_q * S^n_s
                q_p = bilin(Q_pow, px_i, py_i)
                q_e = bilin(Q_er, px_i, py_i)
                s_loc = np.maximum(-dz / ds_phys, min_slope)
                cap = K_cap * q_p * (s_loc ** n_s)

                s_cur = sed[idx]
                over = s_cur > cap
                # Scale both deposition and erosion by q_e so trunk rivers do not dump ~50x faster than they incise
                dep_amt = np.minimum(np.maximum((s_cur - cap) * dep_rate * q_e, 0.0), s_cur)
                er_amt = np.minimum(np.maximum((cap - s_cur) * erode_rate * q_e, 0.0), max_erode_step)
                er_amt = np.minimum(er_amt, np.maximum(z_old - baselevel, 0.0))

                # Apply bilinearly onto erodible land cells and adjust particle sed by exact applied amount
                er_mask = (~over) & (er_amt > 1e-12)
                dep_mask = over & (dep_amt > 1e-12)
                if er_mask.any():
                    # Clamp concurrent batch requests against exact per-cell baselevel headroom before np.add.at
                    ex = px_i[er_mask]
                    ey = py_i[er_mask]
                    ev = er_amt[er_mask]
                    x0 = np.clip(np.floor(ex).astype(np.int64), 0, W - 2)
                    y0 = np.clip(np.floor(ey).astype(np.int64), 0, H - 2)
                    fx = np.clip(ex - x0, 0.0, 1.0)
                    fy = np.clip(ey - y0, 0.0, 1.0)
                    ws = [
                        (y0, x0, (1.0 - fx) * (1.0 - fy)),
                        (y0, x0 + 1, fx * (1.0 - fy)),
                        (y0 + 1, x0, (1.0 - fx) * fy),
                        (y0 + 1, x0 + 1, fx * fy),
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

            # Any particles still alive at max_particle_steps flush remaining sediment out of active flight
            if alive.any():
                ep_exit_sed += float(sed[alive].sum())
                sed[alive] = 0.0

            # Flush lake trapped sediment (deltas + horizontal bed infill)
            l_dep, l_ov = _deposit_lake_pool(z, hydro, basin_sed_pool, delta_deposits)
            ep_dep_lake += l_dep
            ep_exit_sed += l_ov

        total_eroded_volume += ep_erode
        total_hillslope_dep += ep_dep_hill
        total_lake_dep += ep_dep_lake
        total_coastal_dep += ep_dep_coast
        total_sed_exited += ep_exit_sed

        dz_net = float((z - z0).sum())
        mass_err = abs(dz_net + total_sed_exited) / max(total_eroded_volume, 1.0)
        n_sp = sum(1 for st in hydro["eq"]["node_state"] if st is not None and st.get("active_mode") in ("spilling", "merged_spilling", "saddle_spill"))
        n_cl = sum(1 for st in hydro["eq"]["node_state"] if st is not None and st.get("active_mode") in ("dry", "eq_lake", "merged_closed"))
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
                f"  [epoch {epoch+1:2d}/{n_epochs}] {rec['elapsed_s']:5.1f}s | er={ep_erode:8.1f} "
                f"dep(hill={ep_dep_hill:7.1f}, lake={ep_dep_lake:7.1f}, coast={ep_dep_coast:6.1f}) "
                f"exit={ep_exit_sed:8.1f} | lakes(sp={n_sp}, cl={n_cl}) | closure={mass_err:.2e}",
                flush=True,
            )

    # Final hydrology snapshot on the eroded terrain
    hydro_final = build_hydrology_snapshot(z, sea_level=sea_level, k=k, c_brune=c_brune, seed=seed + n_epochs)
    return dict(
        z=z,
        hydro_final=hydro_final,
        history=history,
        total_eroded=total_eroded_volume,
        total_hillslope_dep=total_hillslope_dep,
        total_lake_dep=total_lake_dep,
        total_coastal_dep=total_coastal_dep,
        total_sed_exited=total_sed_exited,
        total_time_s=time.time() - t_start,
    )
