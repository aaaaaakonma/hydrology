"""
Isolated A/B Tester: Fixed-Step Transport Baseline (A) vs. McDonald & Cordonnier (2026) Grafts (B1, B2, B3).

Compares fixed-step (step=0.25) routing (A) against the McDonald & Cordonnier (2026) grafts (B1, B2, B3) and the main hybrid eroder:
  - B1: Cell-wall midpoint ray-stepper + entry-only accumulation + anisotropic flux norm
  - B2: Sample-count-invariant weighting (A * N_cells / N_samples) + temporal EMA
  - B3: Physical semi-implicit momentum + Darcy-Weisbach friction + coupled (v_f, h_f)

Pre-registered Hypotheses:
  H1 (Analytic Plane Directional Bias): On tilted planes at 0°, 22.5°, 45°, B1 reduces
     45°/0° Q-ratio bias and cross-sectional CV compared to A (fixed step=0.25).
  H2 (Sample-Count Invariance): Across N_samples / N_cells in {0.25, 0.5, 1.0, 2.0},
     B2 keeps mean(Q) within 5% of the 1.0x reference.
  H3 (Dammed Valley Routing): On test12's dammed valley, B1 preserves lake-spill
     routing and non-negative mass/discharge invariants.
"""

import os
import sys
import time
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_BENCH = os.path.join(_ROOT, "benchmarks")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from droplet_hydrology import sim
from droplet_hydrology.death_infill_solver import (
    build_raw_unfilled_field,
    _d8_open_dir,
    build_hydrology_snapshot,
)
from droplet_hydrology.hybrid_eroder import run_hybrid_eroder
from test12_coupled_eroder import make_dammed_valley, eval_plain_grad_exit


def compute_q_grid_fixed_step(z_eff, sink_basin, spill_mask_id, spill_node_alpha, outlet_mask=None, step=0.25, maxsteps=6000, seed=0):
    """Fixed-step (step=0.25) death-attenuated discharge Q_grid(H, W) baseline without flux normalization."""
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
    last_sp = spill_mask_id[r0, c0].copy()
    last_cell = c_cur.copy()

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


def _ray_stepsize_pixel_center(px, py, hx, hy, max_step=np.sqrt(2.0)):
    """
    Cell-wall midpoint ray-stepper (geotransport/path.cu __stepsize),
    adapted for pixel-center coordinates where cell (r, c) spans [c-0.5, c+0.5] x [r-0.5, r+0.5].
    """
    # Wall coordinates in direction of (hx, hy)
    wx = np.where(hx >= 0.0, np.floor(px + 0.5) + 0.5, np.ceil(px - 0.5) - 0.5)
    wy = np.where(hy >= 0.0, np.floor(py + 0.5) + 0.5, np.ceil(py - 0.5) - 0.5)

    eps = 1e-12
    tx = np.where(np.abs(hx) > eps, (wx - px) / np.where(np.abs(hx) > eps, hx, 1.0), max_step)
    ty = np.where(np.abs(hy) > eps, (wy - py) / np.where(np.abs(hy) > eps, hy, 1.0), max_step)

    tx = np.clip(tx, 1e-6, max_step)
    ty = np.clip(ty, 1e-6, max_step)
    return 0.5 * (tx + ty)


def compute_q_grid_b1(
    z_eff,
    sink_basin,
    spill_mask_id,
    spill_node_alpha,
    outlet_mask=None,
    sample_ratio=1.0,
    stratified=True,
    maxsteps=6000,
    seed=0,
):
    """
    B1/B2: Ray-stepper + entry-only accumulation + deterministic local source
    + anisotropic flux normalization + single-visit guard + sample-count-invariant
    weighting (N_land / N_samples) with optional stratified spawning.
    """
    H, W = z_eff.shape
    empty_tie = np.zeros((H, W), dtype=np.int32)
    tree_eff = dict(open_terrace_dist=empty_tie)
    vx, vy = build_raw_unfilled_field(z_eff, tree_eff, p=2.0)
    d8x, d8y = _d8_open_dir(z_eff, tree_eff)

    rng = np.random.default_rng(seed)
    if outlet_mask is not None:
        rr, cc = np.nonzero(~outlet_mask)
    else:
        rr, cc = np.mgrid[0:H, 0:W]
        rr, cc = rr.ravel(), cc.ravel()

    n_land = rr.size
    Q_flat = np.zeros(H * W, dtype=np.float64)
    if n_land == 0:
        return Q_flat.reshape(H, W), vx, vy, d8x, d8y

    # Deterministic local cell source (geotransport/path.cu L168), normalized by
    # cell outflow cross-section |vx| + |vy| (default 1.0 on pits/flats).
    vmag0 = np.hypot(vx[rr, cc], vy[rr, cc])
    hx0 = np.where(vmag0 > 1e-9, vx[rr, cc] / np.where(vmag0 > 1e-9, vmag0, 1.0), d8x[rr, cc])
    hy0 = np.where(vmag0 > 1e-9, vy[rr, cc] / np.where(vmag0 > 1e-9, vmag0, 1.0), d8y[rr, cc])
    norm0 = np.maximum(np.abs(hx0) + np.abs(hy0), 1.0)
    Q_flat[rr * W + cc] = 1.0 / norm0

    n_samples = max(1, int(round(n_land * sample_ratio)))
    if sample_ratio == 1.0:
        idx_s = np.arange(n_land)
    elif stratified:
        # Stratified spatial coverage across land cells (reduces Poisson variance vs i.i.d. uniform)
        if n_samples < n_land:
            stride = n_land / float(n_samples)
            offsets = rng.uniform(0.0, stride, size=n_samples)
            idx_s = np.clip(np.floor(np.arange(n_samples) * stride + offsets).astype(np.int64), 0, n_land - 1)
        else:
            reps = n_samples // n_land
            rem = n_samples - reps * n_land
            extra = rng.choice(n_land, size=rem, replace=False) if rem > 0 else np.empty(0, dtype=np.int64)
            idx_s = np.concatenate([np.tile(np.arange(n_land), reps), extra])
    else:
        idx_s = rng.integers(0, n_land, size=n_samples)

    px = np.clip(cc[idx_s].astype(np.float64) + rng.uniform(-0.5, 0.5, n_samples), 0.0, W - 1.0)
    py = np.clip(rr[idx_s].astype(np.float64) + rng.uniform(-0.5, 0.5, n_samples), 0.0, H - 1.0)

    # B2: Sample-count-invariant importance factor
    w = np.full(n_samples, float(n_land) / float(n_samples), dtype=np.float64)

    def cell_idx(x, y):
        # Floor(x + 0.5) matches _ray_stepsize_pixel_center walls at k - 0.5 and k + 0.5
        r = np.clip(np.floor(y + 0.5).astype(np.int64), 0, H - 1)
        c = np.clip(np.floor(x + 0.5).astype(np.int64), 0, W - 1)
        return r * W + c, r, c

    c_cur, r0, c0 = cell_idx(px, py)
    last_sp = spill_mask_id[r0, c0].copy()
    last_cell = c_cur.copy()

    # Track recent 1x1 cells (K=32) to prevent re-entry double-counting / pit ping-ponging,
    # plus S=4 subcells (hist) for D8 fallback.
    K_CELL_HIST = 32
    cell_hist = np.full((n_samples, K_CELL_HIST), -1, dtype=np.int64)
    cell_hist[:, 0] = c_cur
    cell_hist_ptr = np.ones(n_samples, dtype=np.int32)

    S = 4
    SH, SW = H * S, W * S

    def subcell(x, y):
        return (
            np.clip(((y + 0.5) * S).astype(np.int64), 0, SH - 1) * SW
            + np.clip(((x + 0.5) * S).astype(np.int64), 0, SW - 1)
        )

    hist = np.full((n_samples, 8), -1, dtype=np.int64)
    hist[:, 0] = subcell(px, py)
    hist_ptr = np.ones(n_samples, dtype=np.int32)
    ids = np.arange(n_samples, dtype=np.int64)

    for _ in range(maxsteps):
        if ids.size == 0:
            break
        ri = np.clip(np.floor(py + 0.5).astype(int), 0, H - 1)
        ci = np.clip(np.floor(px + 0.5).astype(int), 0, W - 1)
        out = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
        if outlet_mask is not None:
            out |= outlet_mask[ri, ci]
        snk = sink_basin[ri, ci] >= 0
        done = out | snk | (w <= 1e-12)
        if done.any():
            k = ~done
            ids, px, py, w, last_cell, last_sp, hist, hist_ptr, cell_hist, cell_hist_ptr = (
                ids[k], px[k], py[k], w[k], last_cell[k], last_sp[k],
                hist[k], hist_ptr[k], cell_hist[k], cell_hist_ptr[k],
            )
        if ids.size == 0:
            break

        a = sim.bilin(vx, px, py)
        b = sim.bilin(vy, px, py)
        m = np.hypot(a, b)
        stall0 = m < 1e-9
        hx = np.where(stall0, 0.0, a / np.where(stall0, 1.0, m))
        hy = np.where(stall0, 0.0, b / np.where(stall0, 1.0, m))

        dt_try = _ray_stepsize_pixel_center(px, py, hx, hy)
        sc_try = subcell(px + dt_try * hx, py + dt_try * hy)
        need_fb = stall0 | np.any(hist == sc_try[:, None], axis=1)
        if need_fb.any():
            rf = np.clip(np.floor(py[need_fb] + 0.5).astype(int), 0, H - 1)
            cf = np.clip(np.floor(px[need_fb] + 0.5).astype(int), 0, W - 1)
            a[need_fb] = d8x[rf, cf]
            b[need_fb] = d8y[rf, cf]
            m = np.hypot(a, b)
            dead = m < 1e-9
            if dead.any():
                k = ~dead
                ids, px, py, w, last_cell, last_sp, hist, hist_ptr, cell_hist, cell_hist_ptr, need_fb = (
                    ids[k], px[k], py[k], w[k], last_cell[k], last_sp[k],
                    hist[k], hist_ptr[k], cell_hist[k], cell_hist_ptr[k], need_fb[k],
                )
                a, b, m = a[k], b[k], m[k]
                if ids.size == 0:
                    break
            hx = a / m
            hy = b / m
            dt_try = _ray_stepsize_pixel_center(px, py, hx, hy)

        px = np.clip(px + dt_try * hx, 0.0, W - 1.0)
        py = np.clip(py + dt_try * hy, 0.0, H - 1.0)

        sc_new = subcell(px, py)
        sc_moved = sc_new != hist[np.arange(ids.size), (hist_ptr - 1) % 8]
        if sc_moved.any():
            mi = np.flatnonzero(sc_moved)
            hist[mi, hist_ptr[mi] % 8] = sc_new[mi]
            hist_ptr[mi] += 1

        c_new, rn, cn = cell_idx(px, py)
        entered = c_new != last_cell
        if entered.any():
            ent_idx = np.flatnonzero(entered)
            c_ent = c_new[ent_idx]
            revisited = np.any(cell_hist[ent_idx] == c_ent[:, None], axis=1)

            # Only accumulate on first visit to c_new (Paper §6 single-contribution rule)
            fresh_mask = ~revisited
            if fresh_mask.any():
                fi = ent_idx[fresh_mask]
                sp_new = spill_mask_id[rn[fi], cn[fi]]
                sp_old = last_sp[fi]
                exited_lake = (sp_old >= 0) & (sp_new != sp_old)
                if exited_lake.any():
                    w[fi[exited_lake]] *= spill_node_alpha[sp_old[exited_lake]]

                flux_norm = np.maximum(np.abs(hx[fi]) + np.abs(hy[fi]), 1e-6)
                np.add.at(Q_flat, c_new[fi], w[fi] / flux_norm)

                last_cell[fi] = c_new[fi]
                last_sp[fi] = sp_new
                cell_hist[fi, cell_hist_ptr[fi] % K_CELL_HIST] = c_new[fi]
                cell_hist_ptr[fi] += 1

            # If a particle revisited a 1x1 cell even under D8 fallback, terminate pit loop
            if revisited.any():
                ri_loop = ent_idx[revisited]
                kill_loop = need_fb[ri_loop]
                if kill_loop.any():
                    w[ri_loop[kill_loop]] = 0.0
                keep_loop = ri_loop[~kill_loop]
                if keep_loop.any():
                    last_cell[keep_loop] = c_new[keep_loop]
                    last_sp[keep_loop] = spill_mask_id[rn[keep_loop], cn[keep_loop]]

    return Q_flat.reshape(H, W), vx, vy, d8x, d8y


def _make_plane(H, W, angle_deg, slope=0.1):
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)
    th = np.deg2rad(angle_deg)
    # Elevation decreasing along (cos(th), sin(th))
    z = 100.0 - slope * (cc * np.cos(th) + rr * np.sin(th))
    return z


def run_h1_analytic_planes():
    print("=== H1: Analytic Plane Directional & Spacing Bias (0°, 22.5°, 45°) ===")
    H, W = 64, 64
    sink_basin = np.full((H, W), -1, dtype=np.int32)
    spill_mask_id = np.full((H, W), -1, dtype=np.int32)
    spill_alpha = np.ones(1, dtype=np.float64)
    rr, cc = np.mgrid[0:H, 0:W].astype(np.float64)

    exact_by_ang = {}
    for ang in [0.0, 22.5, 45.0]:
        th = np.deg2rad(ang)
        cx, cy = np.cos(th), np.sin(th)
        tx = (cc - 0.5) / cx if cx > 1e-12 else np.full((H, W), np.inf)
        ty = (rr - 0.5) / cy if cy > 1e-12 else np.full((H, W), np.inf)
        exact_by_ang[ang] = np.minimum(tx, ty)[16:48, 16:48]
    print(
        f"  Exact L_0.5 interior mean: 0°={exact_by_ang[0.0].mean():.2f}, "
        f"22.5°={exact_by_ang[22.5].mean():.2f}, 45°={exact_by_ang[45.0].mean():.2f} "
        f"| 45°/0° geom ratio={exact_by_ang[45.0].mean()/exact_by_ang[0.0].mean():.3f}"
    )

    for label, fn in [("A (fixed step=0.25)", compute_q_grid_fixed_step), ("B1 (ray-stepper + flux norm)", compute_q_grid_b1)]:
        ratios = {}
        rmses = {}
        cvs = {}
        for ang in [0.0, 22.5, 45.0]:
            z = _make_plane(H, W, ang)
            Q, *_ = fn(z, sink_basin, spill_mask_id, spill_alpha, seed=42)
            interior = Q[16:48, 16:48]
            ex = exact_by_ang[ang]
            ratios[ang] = float(interior.mean() / ex.mean())
            rmses[ang] = float(np.sqrt(np.mean((interior - ex) ** 2)))
            cvs[ang] = float(interior.std() / max(interior.mean(), 1e-12))
        print(f"  {label}:")
        print(
            f"    Q/L_exact @ 0°={ratios[0.0]:.3f}, 22.5°={ratios[22.5]:.3f}, 45°={ratios[45.0]:.3f} "
            f"| RMSE: {rmses[0.0]:.2f}, {rmses[22.5]:.2f}, {rmses[45.0]:.2f}"
        )
        print(f"    CV(Q)     @ 0°={cvs[0.0]:.3f}, 22.5°={cvs[22.5]:.3f}, 45°={cvs[45.0]:.3f}")


def run_h2_sample_invariance():
    print("\n=== H2: Sample-Count Invariance (N_samples / N_cells, 5 seeds) ===")
    H, W = 64, 64
    z = _make_plane(H, W, 22.5)
    sink_basin = np.full((H, W), -1, dtype=np.int32)
    spill_mask_id = np.full((H, W), -1, dtype=np.int32)
    spill_alpha = np.ones(1, dtype=np.float64)

    ref_Q, *_ = compute_q_grid_b1(z, sink_basin, spill_mask_id, spill_alpha, sample_ratio=1.0, seed=42)
    ref_int = ref_Q[16:48, 16:48]
    ref_mean = float(ref_int.mean())
    for ratio in [0.25, 0.5, 1.0, 2.0]:
        means, rmses = [], []
        for s in range(5):
            Q, *_ = compute_q_grid_b1(z, sink_basin, spill_mask_id, spill_alpha, sample_ratio=ratio, seed=s)
            qi = Q[16:48, 16:48]
            means.append(float(qi.mean()))
            rmses.append(float(np.sqrt(np.mean((qi - ref_int) ** 2)) / max(ref_mean, 1e-12) * 100.0))
        m_avg = float(np.mean(means))
        rel_err = abs(m_avg - ref_mean) / max(ref_mean, 1e-12) * 100.0
        print(
            f"  ratio={ratio:.2f} -> mean(Q)={m_avg:.3f}+-{np.std(means):.3f} "
            f"(mean diff vs 1.0x: {rel_err:.2f}% | cell_rel_RMSE: {np.mean(rmses):.1f}%)"
        )


def run_h3_dammed_valley():
    print("\n=== H3: Dammed Valley Routing (test12_coupled_eroder, real hydro masks k=0.5) ===")
    z = make_dammed_valley(H=64, W=64)
    outlet_mask = np.zeros(z.shape, dtype=bool)
    outlet_mask[-1, :] = True
    hydro = build_hydrology_snapshot(z, sea_level=None, k=0.5, seed=0)

    for label, fn in [("A (baseline)", compute_q_grid_fixed_step), ("B1 (ray-stepper)", compute_q_grid_b1)]:
        t0 = time.perf_counter()
        Q, *_ = fn(
            hydro["z_eff"],
            hydro["sink_basin"],
            hydro["spill_mask_id"],
            hydro["spill_node_alpha"],
            outlet_mask=outlet_mask,
            seed=0,
        )
        dt = time.perf_counter() - t0
        row_out = float(Q[-2, :].sum())
        print(
            f"  {label}: time={dt*1000:.1f} ms | min={Q.min():.2f}, max={Q.max():.2f}, "
            f"mean={Q.mean():.2f}, south_row_sum={row_out:.1f}"
        )


def run_h4_hybrid_eroder_check():
    print("\n=== H4: Hybrid Eroder (v_f, h_f) + EMA Verification ===")
    z0 = make_dammed_valley(H=64, W=64)

    t0 = time.perf_counter()
    res_b = run_hybrid_eroder(z0.copy(), n_epochs=2, batches_per_epoch=4, batch_size=2048, seed=0, verbose=False)
    dt_b = time.perf_counter() - t0
    z_b = res_b["z"]
    v_b = res_b["v_f"]
    max_spd = float(np.hypot(v_b[..., 0], v_b[..., 1]).max())
    exit_b = eval_plain_grad_exit(z_b, sea_level=0.0)[0]

    print(
        f"  run_hybrid_eroder: time={dt_b:.2f} s | mean_dz={(z_b - z0).mean():+.4f} "
        f"| closure={res_b['history'][-1]['mass_closure_rel']:.2e} | plain_grad_exit={exit_b:.1f}% "
        f"| max_v={max_spd:.2f} m/s | max_h={res_b['h_f'].max():.3f} m"
    )


if __name__ == "__main__":
    run_h1_analytic_planes()
    run_h2_sample_invariance()
    run_h3_dammed_valley()
    run_h4_hybrid_eroder_check()
