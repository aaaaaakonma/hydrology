"""Hybrid McDonald-Grafted Hydrology & Momentum-Coupled Eroder (Main Eroder).

Primary eroder for ``droplet_hydrology`` (exported as ``run_eroder`` and
``run_hybrid_eroder``). Combines:
  1. Our topological & conservation backbone:
     - Exact depression merge/spill tree (`build_depression_tree`)
     - Aridity equilibrium k = E/P (`solve_aridity_equilibrium`)
     - Downhill Lyapunov rescue field `mfd_field(z_eff, p=2)` + D8 fallback
     - Closed-lake 100% trapping + horizontal bed infill (`_deposit_lake_pool`)
     - Spilling-lake Brune trapping + hungry-water spillway release (`spill_out_rc`)
     - Exact bilinear 2x2 mass-conserving sediment splatting + sea-level headroom clamp
  2. McDonald & Cordonnier (2026) mechanisms (with repo bugs fixed):
     - Cell-wall midpoint ray-stepper (`ray_stepsize_pixel_center`)
     - Quasi-static linear transport quadrature `nabla . (phi v) = S - R phi`
       with single-visit guard, deterministic local cell source (exact sub-grid
       attenuation factor `(1 - exp(-u))/u`), and anisotropic flux normalization
       `||v|| * (|hx * dy| + |hy * dx|)`
     - Sample-count-invariant stratified spawning (`N_land / N_samples`) + EMA (`beta=0.1`)
     - Depth-averaged momentum conservation (upwind topographic gradient + 4-neighbor
       Laplacian viscosity + linearized Darcy-Weisbach friction) driving `v_f` and `h_f`
     - Full-domain sediment flight (`2 * (H + W)`) without mid-basin truncation
"""
import time
import numpy as np
from scipy.ndimage import maximum_filter

from . import sim
from .sim import bilin
from .death_infill_solver import build_hydrology_snapshot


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
    """Per-cell steepest downhill upwind gradient (Paper §6 / erosion_map.cu __glocal)."""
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
    """Select `n_samples` land indices with spatial stratification when requested."""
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
    """Solve steady-state `nabla . (phi v) = S - R phi` via ray-stepped Monte Carlo.

    Handles both scalar (`source` shape `(H, W)`) and vector (`(H, W, K)`) fields,
    with exact cell-averaged attenuation `(1 - exp(-u))/u`, single-visit cell guard,
    anisotropic flux normalization `||v|| * (|hx| + |hy|) * dx`, and lake coupling.
    """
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

    # Exact cell-averaged survival factor (1 - exp(-u)) / u recovers exact S / R limit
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

    # Deterministic local cell source contribution (geotransport/path.cu L168)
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

    # Sample-count-invariant source packet S_i (spawn cell local term handled deterministically above)
    sample_weight = (A * float(n_land) / float(n_samples))
    S_vec = src[r0, c0] * sample_weight
    att = np.ones(n_samples, dtype=np.float64)

    # Drop zero-source particles early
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

    def subcell(x, y):
        return (
            np.clip(((y + 0.5) * S_sub).astype(np.int64), 0, SH - 1) * SW
            + np.clip(((x + 0.5) * S_sub).astype(np.int64), 0, SW - 1)
        )

    hist = np.full((n_act, 8), -1, dtype=np.int64)
    hist[:, 0] = subcell(px, py)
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

        # Spilling-lake wet-pool routing: attenuate by alpha and teleport to spillway outlet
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
                hist[si, 0] = subcell(px[si], py[si])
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
        sc_try = subcell(px + dt_try * hx, py + dt_try * hy)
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

        # Physical step length and exact cell-averaged decay through current cell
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

        sc_new = subcell(px, py)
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
            # Exact cell-averaged accumulation into `last_cell` (only if freshly entered)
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
    """Advance quasi-static momentum `v_f` and water depth `h_f` by one McDonald step."""
    H, W = z.shape
    dx_m = float(cell_spacing)
    nu = float(viscosity) / float(rho_w)
    # Use death-informed z_eff so momentum does not trap inside unfilled micro-pits or lake basins
    gx, gy = upwind_downhill_grad(hydro["z_eff"], dx_m, outlet_mask=hydro["outlet_mask"])
    slope_mag = np.hypot(gx, gy)

    # Bootstrap velocity from local Darcy-Weisbach balance where v_f is uninitialized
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

    # 4-neighbor velocity sum for Laplacian viscosity (Paper §6 L609-613)
    v_nbr = np.zeros_like(v_f)
    v_nbr[1:, :, :] += v_f[:-1, :, :]
    v_nbr[:-1, :, :] += v_f[1:, :, :]
    v_nbr[:, 1:, :] += v_f[:, :-1, :]
    v_nbr[:, :-1, :] += v_f[:, 1:, :]
    inv_dx2 = 1.0 / (dx_m * dx_m)

    src_v = np.empty_like(v_f)
    src_v[..., 0] = -gravity * gx + nu * inv_dx2 * v_nbr[..., 0]
    src_v[..., 1] = -gravity * gy + nu * inv_dx2 * v_nbr[..., 1]

    # Linearized Darcy-Weisbach drag (includes ||v_f||) + Laplacian center decay.
    # Use harmonic/geometric guard against v_{n+1} = v_eq^2 / v_n overshoot when v_n << v_eq.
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
    # Soft-cap per-update velocity step against local Chezy/free-fall scale to guarantee contraction
    v_new_mag = np.hypot(v_new[..., 0], v_new[..., 1])
    v_cap = np.maximum(2.0 * v_eq_loc, 10.0)
    over_cap = v_new_mag > v_cap
    if over_cap.any():
        v_new[over_cap] *= (v_cap[over_cap] / np.maximum(v_new_mag[over_cap], 1e-12))[..., None]
    v_f_next = ema_beta * v_new + (1.0 - ema_beta) * v_f

    # Water depth transport along updated velocity field
    src_w = np.full((H, W), float(rain_phys), dtype=np.float64)
    if hydro["outlet_mask"] is not None:
        src_w[hydro["outlet_mask"]] = 0.0
    decay_w = np.full((H, W), float(evap_rate), dtype=np.float64)

    # Water depth transport along updated velocity field; v_floor=0.1 prevents 1/v blowup on 1e-5 lake ramps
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
    """Run hybrid McDonald momentum-coupled + lake-coupled particle eroder (exact mass closure).

    Spilling lakes trap Brune residence-time fraction ``eta_trap`` of incoming sediment
    and release ``(1 - eta_trap)`` hungry water across the spillway outlet (consistent
    with ``sediment_infill.py``), while ``solve_quasi_static_transport`` applies water
    evaporation attenuation ``alpha = Q_out / Q_in`` to ``v_f, h_f, q_f``.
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

        # Stage A: Update momentum-conserving v_f, water depth h_f, and consistent discharge EMA q_f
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
            # Rebuild hydrology mid-epoch if a multi-cell lake filled, and refresh hydrodynamics every 4 batches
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

            # Stratified batch spawning across erodible cells
            pick = _stratified_spawn_indices(land_rc.shape[0], batch_size, True, rng)
            py = np.clip(land_rc[pick, 0].astype(np.float64) + rng.uniform(-0.45, 0.45, batch_size), 0.5, H - 1.5)
            px = np.clip(land_rc[pick, 1].astype(np.float64) + rng.uniform(-0.45, 0.45, batch_size), 0.5, W - 1.5)
            sed = np.zeros(batch_size, dtype=np.float64)
            alive = np.ones(batch_size, dtype=bool)
            last_sp_nid = np.full(batch_size, -1, dtype=np.int32)

            S_sub = 4
            SH, SW = H * S_sub, W * S_sub

            def subcell(x, y):
                return (
                    np.clip(((y + 0.5) * S_sub).astype(np.int64), 0, SH - 1) * SW
                    + np.clip(((x + 0.5) * S_sub).astype(np.int64), 0, SW - 1)
                )

            hist = np.full((batch_size, 8), -1, dtype=np.int64)
            hist[:, 0] = subcell(px, py)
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
                """Distribute local sediment horizontally from lowest erodible cells up (prevents 2x2 spikes)."""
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
                    # Fill up to local rim, then spread excess uniformly across the neighborhood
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

            for _step in range(max_particle_steps):
                if not alive.any():
                    break
                idx = np.flatnonzero(alive)
                px_i = px[idx]
                py_i = py[idx]
                ri = np.clip(np.floor(py_i + 0.5).astype(np.int64), 0, H - 1)
                ci = np.clip(np.floor(px_i + 0.5).astype(np.int64), 0, W - 1)

                # 1. Ocean / border exit
                is_out = _is_domain_exit_cell(ri, ci)
                if is_out.any():
                    _exit_domain_particles(idx[is_out], ri[is_out], ci[is_out])

                idx = np.flatnonzero(alive)
                if idx.size == 0:
                    break
                px_i, py_i = px[idx], py[idx]
                ri = np.clip(np.floor(py_i + 0.5).astype(np.int64), 0, H - 1)
                ci = np.clip(np.floor(px_i + 0.5).astype(np.int64), 0, W - 1)

                # 2. Terminal / closed lake entry (trap up to h_spill; fallback to spill outlet if filled)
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
                                hist[p_k, 0] = subcell(px[p_k], py[p_k])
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

                # 3. Spilling lake entry (Brune trap + hungry-water spillway exit)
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
                                hist[p_k, 0] = subcell(px[p_k], py[p_k])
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

                # 4. Steer along momentum-conserving v_f with mfd_field(z_eff) + D8 rescue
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
                sc_try = subcell(px_i + dt_try * hx, py_i + dt_try * hy)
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

                # Micro-pit lip rescue: if momentum climbs onto an un-resolved bump (dz > 0),
                # consult mfd_field(z_eff) so droplets never stall on sub-pixel noise.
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

                sc_new = subcell(nx, ny)
                sc_moved = sc_new != hist[idx, (hist_ptr[idx] - 1) % 8]
                if sc_moved.any():
                    mi = idx[sc_moved]
                    hist[mi, hist_ptr[mi] % 8] = sc_new[sc_moved]
                    hist_ptr[mi] += 1

                # 5. Capacity & shear-driven erosion/deposition (ray-step length scaled)
                ds_phys = np.maximum(dt_step * dx_m, 1e-6)
                q_p = bilin(Q_pow, px_i, py_i)
                q_e = bilin(Q_er, px_i, py_i)
                tau_loc = bilin(tau_scale, px_i, py_i)
                s_loc = np.maximum(-dz / ds_phys, min_slope)
                cap = K_cap * q_p * ((1.0 - shear_weight) * s_loc + shear_weight * s_loc * tau_loc)

                s_cur = sed[idx]
                over = s_cur > cap
                step_scale = dt_step  # Residence weight proportional to ray step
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
                nodes = hydro["tree"]["nodes"]
                parent_pool = {}
                for nid_o, ov_amt in ov_by_nid.items():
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
