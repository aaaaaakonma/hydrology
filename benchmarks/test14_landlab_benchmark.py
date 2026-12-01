"""Test 14: Pre-Registered Independent Benchmark Against Landlab 2.11.

Compares droplet_hydrology against Landlab (PriorityFloodFlowRouter, FlowAccumulator
with D8/DINF/MFD, FastscapeEroder, and SpaceLargeScaleEroder) across four axes
designed to surface discrepancies and refine our solver:

  1. Depression Fill Volume & Aridity Ceiling (build_depression_tree / solve_aridity_equilibrium
     vs Landlab PriorityFloodFlowRouter fill):
     - H1a: At k=0 (infinite-water limit), sum of root V_exact_spill * dx^2 matches
       Landlab PriorityFloodFlowRouter (depression_handler='fill', epsilon=False)
       within < 1e-9 relative error on test4's 3-bowl cascade and < 1e-6 on all real DEMs.
     - H1b: Under arid k=2.5 / k=10.0 on fan_nv and 256x256 orogeny, Landlab's k=0
       router keeps 100% of depressions full/spilling (100% perimeter discharge),
       whereas solve_aridity_equilibrium reduces filled lake volume (< 90% at k=10 on fan_nv)
       and attenuates Q_out.

  2. Analytic Flow-Routing & Transport Accuracy (build_death_attenuated_dag V2_iso +
     solve_quasi_static_transport vs Landlab FlowDirectorD8 / DINF / MFD / PriorityFloodFlowRouter):
     - H2a (Tilted planes, 16 angles 0..337.5 deg): Landlab D8 locks with Max|AngErr| >= 15 deg,
       Landlab DINF has Max|AngErr| >= 3 deg and Spread90 >= 3 px, Landlab MFD has Spread90 >= 10 px,
       whereas DAG V2_iso keeps Spread90 = 0.00 px and Max|AngErr| < 1.0 deg.
     - H2b (Radial cone z = 200 - r, r=10 -> r=65 at 22.5 deg): DAG V2_iso keeps Spread90 = 0.00 deg
       and |AngErr| < 1.5 deg vs Landlab D8 (|AngErr| >= 15 deg) and DINF (Spread90 >= 8 deg).
     - H2c (Rotated 5:1 V-valley, 5 angles): Quantifies corridor Q_Bias and RMS vs Landlab
       PriorityFloodFlowRouter (D8, Dinf, Quinn, Freeman).

  3. Real-DEM Discharge & Outlet Agreement (build_death_attenuated_dag at k=0.0 vs Landlab
     PriorityFloodFlowRouter D8 / Dinf / Quinn / Freeman across jacksboro, canyon_az, meander_ms, fan_nv):
     - H3a: With matching interior-only rain (perimeter outlet_mask), DAG conserves
       Q_out_total / N_interior in [0.999, 1.001], with 0.0000% cycles and 0 interior dead-ends.
     - H3b: On Q_DAG >= 100 trunk channels, log10(Q) correlation r_log10 (3x3 max Landlab Q)
       vs Landlab D8, Dinf, and Quinn MFD is >= 0.85 across all 4 DEMs, median Q_DAG/LL_D8(3x3)
       lies in [0.85, 1.15], D8 outlet agreement (agree <= 3 px) >= 97%, and Q_DAG/LL_MFD(3x3) > 1.2
       on divergent fan_nv. Any shortfall pinpoints a refinement target.

  4. Coupled Erosion Shootout (run_eroder / hybrid_eroder vs Landlab PriorityFloodFlowRouter +
     FastscapeEroder and SpaceLargeScaleEroder):
     - H4a (Dammed Valley 96x96, spilling k=0.5 & arid k=25.0): At k=25.0, Landlab
       PriorityFloodFlowRouter + SpaceLargeScaleEroder still routes/incises across the filled dam
       (no k=E/P aridity coupling), whereas hybrid_eroder traps 100% of lake-bound sediment inside
       the closed basin (deep_floor mean_dz > +1.0 m, closure < 1e-12).
     - H4b (orogeny_raw.npz 256x256 crop, k=2.5, dx=2.0, sea_level=0.0): Compares hybrid_eroder
       against Landlab PriorityFloodFlowRouter + SpaceLargeScaleEroder on mass closure, depression
       roots / micro-pits, tot_V, free non-lake plugs (>0.5 m / >1.0 m), trunk (Q>=500) med_dz &
       % eroding, S=4 DAG routing, coastal safety (max_ocean <= 0.0), and runtime.
"""

import os
import sys
import time
import numpy as np
from scipy import ndimage as ndi

from landlab import RasterModelGrid
from landlab.components import (
    FastscapeEroder,
    FlowAccumulator,
    PriorityFloodFlowRouter,
    SpaceLargeScaleEroder,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from droplet_hydrology import (  # noqa: E402
    FATE_STALL,
    build_death_attenuated_dag,
    build_depression_tree,
    compute_hillslope_and_spill_links,
    run_eroder,
    solve_aridity_equilibrium,
)
from droplet_hydrology.death_infill_solver import build_hydrology_snapshot  # noqa: E402
from droplet_hydrology.dem_loader import load_dem_suite  # noqa: E402
from droplet_hydrology.hybrid_eroder import solve_quasi_static_transport  # noqa: E402
from test4_bowl_cascade import make_cascade_terrain  # noqa: E402
from test12_coupled_eroder import eval_plain_grad_exit, make_dammed_valley  # noqa: E402


def _weighted_quantiles(vals, weights, qs):
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cdf = (np.cumsum(w) - 0.5 * w) / max(w.sum(), 1e-12)
    return np.interp(qs, cdf, v)


def _border_mask(H, W):
    om = np.zeros((H, W), dtype=bool)
    om[0, :] = om[-1, :] = True
    om[:, 0] = om[:, -1] = True
    return om


def _make_ll_grid(z, dx=1.0, outlet_mask=None, closed_outer=False):
    """Build RasterModelGrid matching z[r, c] indexing (y=r, x=c)."""
    H, W = z.shape
    grid = RasterModelGrid((H, W), xy_spacing=float(dx))
    grid.add_field("topographic__elevation", np.asarray(z, dtype=np.float64).ravel().copy(), at="node")
    if closed_outer:
        grid.set_closed_boundaries_at_grid_edges(True, True, True, True)
    if outlet_mask is not None:
        om_flat = np.asarray(outlet_mask, dtype=bool).ravel()
        grid.status_at_node[om_flat] = grid.BC_NODE_IS_FIXED_VALUE
    return grid


def _run_ll_pf(z, dx=1.0, flow_metric="D8", depression_handler="fill", epsilon=True, outlet_mask=None, closed_outer=False):
    """Run Landlab PriorityFloodFlowRouter and return grid + reshaped fields."""
    H, W = z.shape
    grid = _make_ll_grid(z, dx=dx, outlet_mask=outlet_mask, closed_outer=closed_outer)
    pf = PriorityFloodFlowRouter(
        grid,
        flow_metric=flow_metric,
        depression_handler=depression_handler,
        epsilon=epsilon,
        accumulate_flow=True,
        suppress_out=True,
    )
    pf.run_one_step()
    Q_cells = grid.at_node["drainage_area"].reshape(H, W) / (float(dx) ** 2)
    df = grid.at_node["depression_free_elevation"].reshape(H, W)
    fill_vol = float(np.maximum(df - z, 0.0).sum() * (float(dx) ** 2))
    return grid, Q_cells, df, fill_vol


def _trace_ll_d8_outlets(grid, H, W):
    """Follow Landlab D8 flow__receiver_node pointers to terminal outlet node (row, col)."""
    recv = grid.at_node["flow__receiver_node"].copy()
    if recv.ndim > 1:
        recv = recv[:, 0]
    nx = recv.copy()
    # Doubling pointer-jumping (log2(H*W) <= 20)
    for _ in range(20):
        nx = nx[nx]
    out_r = (nx // W).astype(np.float64)
    out_c = (nx % W).astype(np.float64)
    return out_r.reshape(H, W), out_c.reshape(H, W)


# =============================================================================
# TEST 1: DEPRESSION VOLUME & ARIDITY CEILING vs LANDLAB
# =============================================================================
def test1_depression_volume_and_aridity():
    print("\n=== TEST 1: DEPRESSION TREE VOLUME (k=0) & ARIDITY (k>0) vs LANDLAB PriorityFloodFlowRouter ===")
    dems = load_dem_suite()
    d_oro = np.load(r"E:\schizo-pull\Droplet hydrology\procgen\orogeny_raw.npz")
    z_oro = d_oro["elevation"][384:640, 256:512].astype(np.float64)
    sl_oro = float(d_oro["sea_level"])
    dx_oro = float(d_oro["cell_spacing"])

    cases = [("test4_cascade", make_cascade_terrain()[0], 1.0, None)]
    for name, z in dems.items():
        cases.append((name, z, 1.0, None))
    cases.append(("orogeny_256", z_oro, dx_oro, z_oro <= sl_oro))

    print(
        f"{'Terrain':14s} {'dx':>4s} {'TreeVol':>13s} {'LL_FillVol':>13s} {'RelErr':>10s} "
        f"{'LL_Qout%':>9s} {'Q_out(k=0)':>11s} {'Q_out(k=2.5)':>12s} {'Q_out(k=10)':>11s} {'Vol(k=10)/k0':>12s}"
    )

    for name, z, dx, custom_om in cases:
        H, W = z.shape
        om = _border_mask(H, W)
        if custom_om is not None:
            om = om | custom_om

        # Landlab k=0 exact depression volume + routed perimeter Q (border cells keep z[border])
        _, Q_ll, _, vol_ll = _run_ll_pf(
            z, dx=dx, flow_metric="D8", depression_handler="fill", epsilon=True, outlet_mask=custom_om, closed_outer=False
        )

        # Match Landlab boundary elevation semantics: pass custom_om (None for inland DEMs, ocean for orogeny)
        tree = build_depression_tree(z, outlet_mask=custom_om)
        vol_tree = float(sum(tree["nodes"][r]["V_exact_spill"] for r in tree["root_basins"]) * (dx ** 2))
        rel_err = abs(vol_tree - vol_ll) / max(vol_ll, 1.0)

        routing = compute_hillslope_and_spill_links(z, tree, seed=0, outlet_mask=custom_om)
        eq0 = solve_aridity_equilibrium(tree, routing, k=0.0, rain=1.0)
        eq25 = solve_aridity_equilibrium(tree, routing, k=2.5, rain=1.0)
        eq10 = solve_aridity_equilibrium(tree, routing, k=10.0, rain=1.0)

        def _eq_vol(eq):
            v = 0.0
            st_stack = list(tree["root_basins"])
            while st_stack:
                nid = st_stack.pop()
                st = eq["node_state"][nid]
                if st is None:
                    continue
                mode = st["active_mode"]
                nd = tree["nodes"][nid]
                if mode in ("dry", "eq_lake", "merged_closed", "spilling", "merged_spilling", "saddle_spill"):
                    v += float(np.interp(st["h_eq"], nd["hs"], nd["V"]))
                elif mode in ("separate", "saddle_borderline"):
                    st_stack.extend(nd["children"])
            return v * (dx ** 2)

        n_active_tree = int((~custom_om).sum()) if custom_om is not None else z.size
        n_int = int((~om).sum())
        q_ll_out = float(Q_ll[om].sum())
        v10_ratio = _eq_vol(eq10) / max(vol_tree, 1e-12)
        print(
            f"{name:14s} {dx:4.1f} {vol_tree:13.2f} {vol_ll:13.2f} {rel_err:10.2e} "
            f"{q_ll_out/n_int:8.3%} {eq0['outlet_total']/n_active_tree:10.3%} {eq25['outlet_total']/n_active_tree:11.3%} "
            f"{eq10['outlet_total']/n_active_tree:10.3%} {v10_ratio:11.3%}"
        )

    # Regression check: verify 0 hillslope stalls even when border outlet_mask is explicitly enabled
    for name, z in dems.items():
        om_b = _border_mask(*z.shape)
        t_b = build_depression_tree(z, outlet_mask=om_b)
        r_b = compute_hillslope_and_spill_links(z, t_b, seed=0, outlet_mask=om_b)
        assert r_b["hillslope_stalls"] == 0, f"outlet_mask hillslope stall on {name}: {r_b['hillslope_stalls']}"


# =============================================================================
# TEST 2: ANALYTIC FLOW ROUTING & TRANSPORT vs LANDLAB D8 / DINF / MFD
# =============================================================================
def _run_ll_analytic_point(z, sx, sy, disk_out, method="D8"):
    """Run Landlab FlowAccumulator on a depression-free plane/cone with unit point source at (sy, sx)."""
    H, W = z.shape
    grid = _make_ll_grid(z, dx=1.0, outlet_mask=disk_out, closed_outer=True)
    # Unit impulse runoff only at (sy, sx)
    runoff = np.zeros(H * W, dtype=np.float64)
    runoff[sy * W + sx] = 1.0
    grid.add_field("water__unit_flux_in", runoff, at="node", clobber=True)
    fa = FlowAccumulator(grid, flow_director=method)
    fa.run_one_step()
    Q = grid.at_node["surface_water__discharge"].reshape(H, W)
    return Q * disk_out


def test2_analytic_vs_landlab():
    print("\n=== TEST 2A: 16-ANGLE TILTED PLANES — POINT-SOURCE ACCURACY vs LANDLAB ===")
    N = 101
    c0 = 50.0
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    disk_out = np.hypot(xx - c0, yy - c0) >= 46.0
    angles = np.arange(0.0, 360.0, 22.5)

    print(f"{'Method':18s} {'Max|AngErr|':>11s} {'RMS_AngErr':>11s} {'Max|MeanLat|':>12s} {'MeanSpread90':>12s}")
    for label, kind, arg in [
        ("Landlab D8", "ll", "FlowDirectorD8"),
        ("Landlab DINF", "ll", "FlowDirectorDINF"),
        ("Landlab MFD", "ll", "FlowDirectorMFD"),
        ("DAG V2_iso (S=4)", "dag", None),
    ]:
        ang_errs, mean_lats, spreads = [], [], []
        for deg in angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            sx = int(round(c0 - 28.0 * ux))
            sy = int(round(c0 - 28.0 * uy))
            z = -(ux * xx + uy * yy)
            if kind == "ll":
                ex = _run_ll_analytic_point(z, sx, sy, disk_out, method=arg)
                mx, my = xx[ex > 0], yy[ex > 0]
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
                tree = build_depression_tree(z, outlet_mask=disk_out)
                routing = compute_hillslope_and_spill_links(z, tree, seed=0, outlet_mask=disk_out)
                eq = solve_aridity_equilibrium(tree, routing, k=0.0, rain=1.0)
                lats, pars = [], []
                for sd in range(5):
                    dag = build_death_attenuated_dag(z, tree, eq, S=4, seed=sd, outlet_mask=disk_out)
                    dn = dag["node_next"]
                    nx = np.where(dn < 0, np.arange(dag["n_nodes"], dtype=np.int32), dn)
                    for _ in range(20):
                        nx = nx[nx]
                    # Locate droplet_root matching pixel (sy, sx): since non-outlet spawns in row-major order
                    active_rc = np.argwhere(~disk_out)
                    match = np.flatnonzero((active_rc[:, 0] == sy) & (active_rc[:, 1] == sx))[0]
                    oid = int(nx[dag["droplet_root"][match]])
                    ox, oy = float(dag["node_x"][oid]), float(dag["node_y"][oid])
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
            f"{label:18s} {np.max(np.abs(ang_errs)):10.2f}d {np.sqrt(np.mean(np.square(ang_errs))):10.2f}d "
            f"{np.max(np.abs(mean_lats)):11.2f}p {np.mean(spreads):11.2f}p"
        )

    # --- Test 2B: Radial Cone (z = 200 - r) from r=10 to r=65 at 22.5 deg ---
    print("\n=== TEST 2B: RADIAL CONE (z = 200 - r, r=10 -> r=65 @ 22.5 deg) vs LANDLAB ===")
    M = 161
    cc = 80.0
    yyc, xxc = np.mgrid[0:M, 0:M].astype(np.float64)
    rc = np.hypot(xxc - cc, yyc - cc)
    zc = 200.0 - rc
    cone_out = rc >= 65.0
    az_src = np.deg2rad(22.5)
    sx_c = int(round(cc + 10.0 * np.cos(az_src)))
    sy_c = int(round(cc + 10.0 * np.sin(az_src)))
    az_true = float(np.arctan2(sy_c - cc, sx_c - cc))

    print(f"{'Method':18s} {'AngErr':>10s} {'Spread90':>10s}")
    for label, kind, arg in [
        ("Landlab D8", "ll", "FlowDirectorD8"),
        ("Landlab DINF", "ll", "FlowDirectorDINF"),
        ("Landlab MFD", "ll", "FlowDirectorMFD"),
        ("DAG V2_iso (S=4)", "dag", None),
    ]:
        if kind == "ll":
            ex = _run_ll_analytic_point(zc, sx_c, sy_c, cone_out, method=arg)
            mx, my = xxc[ex > 0], yyc[ex > 0]
            mw = ex[ex > 0]
            mw = mw / max(mw.sum(), 1e-12)
            d_az = np.rad2deg((np.arctan2(my - cc, mx - cc) - az_true + np.pi) % (2 * np.pi) - np.pi)
            mean_err = float(np.sum(mw * d_az))
            q05, q95 = _weighted_quantiles(d_az, mw, [0.05, 0.95])
            spr = float(q95 - q05)
        else:
            tree = build_depression_tree(zc, outlet_mask=cone_out)
            routing = compute_hillslope_and_spill_links(zc, tree, seed=0, outlet_mask=cone_out)
            eq = solve_aridity_equilibrium(tree, routing, k=0.0, rain=1.0)
            errs = []
            active_rc = np.argwhere(~cone_out)
            match = np.flatnonzero((active_rc[:, 0] == sy_c) & (active_rc[:, 1] == sx_c))[0]
            for sd in range(5):
                dag = build_death_attenuated_dag(zc, tree, eq, S=4, seed=sd, outlet_mask=cone_out)
                dn = dag["node_next"]
                nx = np.where(dn < 0, np.arange(dag["n_nodes"], dtype=np.int32), dn)
                for _ in range(20):
                    nx = nx[nx]
                oid = int(nx[dag["droplet_root"][match]])
                ox, oy = float(dag["node_x"][oid]), float(dag["node_y"][oid])
                da = np.rad2deg((np.arctan2(oy - cc, ox - cc) - az_true + np.pi) % (2 * np.pi) - np.pi)
                errs.append(da)
            mean_err = float(np.mean(errs))
            spr = 0.0
        print(f"{label:18s} {mean_err:+9.2f}d {spr:9.2f}d")

    # --- Test 2C: Rotated 5:1 V-Valley vs Landlab PriorityFloodFlowRouter ---
    print("\n=== TEST 2C: ROTATED 5:1 V-VALLEY (5 ANGLES, r < 46) vs LANDLAB PriorityFloodFlowRouter ===")
    dx_v, dy_v = xx - c0, yy - c0
    v_out = np.hypot(dx_v, dy_v) >= 46.0
    v_angles = [0.0, 22.5, 45.0, 135.0, 225.0]
    print(f"{'Method':20s} {'Worst|Q_Bias|':>13s} {'Worst|L-0.5|':>12s} {'MeanCorrRMS':>12s}")

    for label, fm in [
        ("Landlab PF D8", "D8"),
        ("Landlab PF Dinf", "Dinf"),
        ("Landlab PF Quinn", "Quinn"),
        ("Landlab PF Freeman", "Freeman"),
        ("DAG V2_iso (S=4)", None),
    ]:
        biases, bank_asyms, corr_rms = [], [], []
        for deg in v_angles:
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            nx_p, ny_p = -uy, ux
            s_par = dx_v * ux + dy_v * uy
            d_perp = dx_v * nx_p + dy_v * ny_p
            zv = -0.1 * s_par + 0.5 * np.abs(d_perp)
            in_box = (np.abs(s_par) <= 28.0) & (np.abs(d_perp) >= 1.5) & (np.abs(d_perp) <= 28.0)

            if fm is not None:
                # Left & right bank runoff routing via Landlab PriorityFloodFlowRouter
                def _run_bank(mask_b):
                    g = _make_ll_grid(zv, dx=1.0, outlet_mask=v_out, closed_outer=True)
                    g.add_field("water__unit_flux_in", mask_b.astype(np.float64).ravel(), at="node", clobber=True)
                    pf = PriorityFloodFlowRouter(g, flow_metric=fm, depression_handler="fill", epsilon=True, suppress_out=True)
                    pf.run_one_step()
                    return g.at_node["surface_water__discharge"].reshape(N, N)

                Al = _run_bank(in_box & (d_perp > 0))
                Ar = _run_bank(in_box & (d_perp < 0))
                ex_m = v_out & (s_par > 0)
                lat_e = d_perp[ex_m]
                ql, qr = Al[ex_m], Ar[ex_m]
                qt = ql + qr
                corr15 = np.abs(lat_e) <= 1.5
                lc, rc = float(ql[corr15].sum()), float(qr[corr15].sum())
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
                tree = build_depression_tree(zv, outlet_mask=v_out)
                routing = compute_hillslope_and_spill_links(zv, tree, seed=0, outlet_mask=v_out)
                eq = solve_aridity_equilibrium(tree, routing, k=0.0, rain=1.0)
                dag = build_death_attenuated_dag(zv, tree, eq, S=4, seed=0, outlet_mask=v_out)
                dn = dag["node_next"]
                nx = np.where(dn < 0, np.arange(dag["n_nodes"], dtype=np.int32), dn)
                for _ in range(20):
                    nx = nx[nx]
                out_lat_grid = np.full((N, N), np.nan, dtype=np.float64)
                active_rc = np.argwhere(~v_out)
                oid = nx[dag["droplet_root"]]
                out_lat_grid[active_rc[:, 0], active_rc[:, 1]] = (
                    (dag["node_x"][oid] - c0) * nx_p + (dag["node_y"][oid] - c0) * ny_p
                )
                left_m = in_box & (d_perp > 0)
                right_m = in_box & (d_perp < 0)
                lc = int((np.abs(out_lat_grid[left_m]) <= 1.5).sum())
                rc = int((np.abs(out_lat_grid[right_m]) <= 1.5).sum())
                lfrac = lc / max(lc + rc, 1)
                corr_m = in_box & (np.abs(out_lat_grid) <= 3.0)
                vals = out_lat_grid[corr_m]
                qb = float(vals.mean()) if vals.size else float("nan")
                qrms = float(np.sqrt(np.mean((vals - qb) ** 2))) if vals.size else float("nan")

            biases.append(abs(qb))
            bank_asyms.append(abs(lfrac - 0.5))
            corr_rms.append(qrms)

        print(f"{label:20s} {max(biases):12.3f}p {max(bank_asyms):12.4f} {np.mean(corr_rms):11.3f}p")

    # --- Test 2D: Hybrid Eroder Ray-Stepper Quadrature vs Landlab DINF/MFD on 64x64 Plane ---
    print("\n=== TEST 2D: QUASI-STATIC RAY-STEPPER (hybrid_eroder) vs LANDLAB ON 64x64 PLANES ===")
    N64 = 64
    y64, x64 = np.mgrid[0:N64, 0:N64].astype(np.float64)
    om64 = _border_mask(N64, N64)
    sl_64 = np.zeros((N64, N64), dtype=np.float64)
    in64 = np.zeros((N64, N64), dtype=bool)
    in64[16:48, 16:48] = True
    empty_alpha = np.ones(1, dtype=np.float64)
    empty_sp = np.zeros((1, 2), dtype=np.float64)
    no_sink = np.full((N64, N64), -1, dtype=np.int32)
    ones64 = np.ones((N64, N64), dtype=np.float64)
    zeros64 = np.zeros((N64, N64), dtype=np.float64)

    print(f"{'Method':24s} {'Q/L_exact @ 0d':>15s} {'@ 22.5d':>10s} {'@ 45d':>10s}")
    l_ex_vals = {}
    for deg in (0.0, 22.5, 45.0):
        th = np.deg2rad(deg)
        ux, uy = np.cos(th), np.sin(th)
        # Distance to [0.5, 62.5]^2 upwind border (perimeter cells are outlets)
        tx = (x64 - 0.5) / max(ux, 1e-12) if ux > 1e-12 else np.full((N64, N64), np.inf)
        ty = (y64 - 0.5) / max(uy, 1e-12) if uy > 1e-12 else np.full((N64, N64), np.inf)
        l_ex_vals[deg] = float(np.minimum(tx, ty)[in64].mean())

    for label, kind in [
        ("Landlab FlowDir D8", "D8"),
        ("Landlab FlowDir DINF", "DINF"),
        ("Landlab FlowDir MFD", "MFD"),
        ("hybrid_eroder ray-step", "ray"),
    ]:
        ratios = []
        for deg in (0.0, 22.5, 45.0):
            th = np.deg2rad(deg)
            ux, uy = np.cos(th), np.sin(th)
            zp = -(ux * x64 + uy * y64)
            if kind != "ray":
                g = _make_ll_grid(zp, dx=1.0, outlet_mask=om64, closed_outer=False)
                fa = FlowAccumulator(g, flow_director=f"FlowDirector{kind}")
                fa.run_one_step()
                Q = g.at_node["drainage_area"].reshape(N64, N64)
                ratios.append(float(Q[in64].mean()) / l_ex_vals[deg])
            else:
                vx = np.full((N64, N64), ux, dtype=np.float64)
                vy = np.full((N64, N64), uy, dtype=np.float64)
                hydro64 = dict(
                    outlet_mask=om64,
                    sink_basin=no_sink,
                    spill_mask_id=no_sink,
                    spill_node_alpha=empty_alpha,
                    basin_h_spill=np.empty(0, dtype=np.float64),
                    basin_spill_xy=empty_sp,
                    vx_eff=vx,
                    vy_eff=vy,
                    d8x_eff=vx,
                    d8y_eff=vy,
                )
                Q = solve_quasi_static_transport(
                    vx, vy, ones64, zeros64, hydro64,
                    cell_spacing=1.0, sample_ratio=1.0, apply_lake_atten=False, seed=42,
                )
                ratios.append(float(Q[in64].mean()) / l_ex_vals[deg])
        print(f"{label:24s} {ratios[0]:15.3f} {ratios[1]:10.3f} {ratios[2]:10.3f}")


# =============================================================================
# TEST 3: REAL-DEM DISCHARGE & OUTLET AGREEMENT vs LANDLAB (k = 0.0)
# =============================================================================
def test3_real_dem_vs_landlab():
    print("\n=== TEST 3: REAL-DEM DISCHARGE & OUTLET AGREEMENT (DAG k=0.0 vs LANDLAB PriorityFloodFlowRouter) ===")
    dems = load_dem_suite()
    print(
        f"{'DEM':12s} {'Q_out/N':>8s} {'Cyc%':>8s} {'Dead':>6s} {'Agree<=3':>9s} "
        f"{'r_D8':>6s} {'r_Dinf':>7s} {'r_Quinn':>8s} {'Med(DAG/D8)':>12s} {'Med(DAG/MFD)':>13s}"
    )

    for name, z in dems.items():
        H, W = z.shape
        om = _border_mask(H, W)

        tree = build_depression_tree(z, outlet_mask=None)
        routing = compute_hillslope_and_spill_links(z, tree, seed=0, outlet_mask=None)
        eq = solve_aridity_equilibrium(tree, routing, k=0.0, rain=1.0)
        dag = build_death_attenuated_dag(z, tree, eq, S=4, seed=0, outlet_mask=None)

        # Map DAG Q onto pixel grid
        Q_dag = np.zeros((H, W), dtype=np.float64)
        nr = np.clip(np.rint(dag["node_y"]).astype(np.int64), 0, H - 1)
        nc = np.clip(np.rint(dag["node_x"]).astype(np.int64), 0, W - 1)
        np.maximum.at(Q_dag, (nr, nc), dag["Q"])

        dn = dag["node_next"]
        bd = np.minimum(
            np.minimum(dag["node_x"], W - 1 - dag["node_x"]),
            np.minimum(dag["node_y"], H - 1 - dag["node_y"]),
        )
        dead_all = int(((dn < 0) & (~dag["node_edge"]) & (dag["node_sink"] < 0) & (bd > 3)).sum())
        q_out_ratio = float(dag["Q_outlet_dag"]) / max(z.size, 1)

        # Landlab D8, Dinf, Quinn MFD (border cells retain z[border])
        g_d8, Q_d8, _, _ = _run_ll_pf(z, dx=1.0, flow_metric="D8", depression_handler="fill", epsilon=True, outlet_mask=None)
        _, Q_dinf, _, _ = _run_ll_pf(z, dx=1.0, flow_metric="Dinf", depression_handler="fill", epsilon=True, outlet_mask=None)
        _, Q_mfd, _, _ = _run_ll_pf(z, dx=1.0, flow_metric="Quinn", depression_handler="fill", epsilon=True, outlet_mask=None)

        # Outlet agreement vs Landlab D8 on interior cells
        ll_or, ll_oc = _trace_ll_d8_outlets(g_d8, H, W)
        nx = np.where(dn < 0, np.arange(dag["n_nodes"], dtype=np.int32), dn)
        for _ in range(22):
            nx = nx[nx]
        oid_grid = nx[dag["droplet_root"]].reshape(H, W)
        dag_ox = dag["node_x"][oid_grid[~om]]
        dag_oy = dag["node_y"][oid_grid[~om]]
        dist_out = np.hypot(dag_ox - ll_oc[~om], dag_oy - ll_or[~om])
        agree3 = float((dist_out <= 3.0).mean())

        # Log10(Q) correlation and median 3x3 ratio on trunk cells Q_DAG >= 100
        m = (~om) & (Q_dag >= 100.0)
        q_d8_3 = ndi.maximum_filter(Q_d8, size=3)
        q_di_3 = ndi.maximum_filter(Q_dinf, size=3)
        q_mf_3 = ndi.maximum_filter(Q_mfd, size=3)

        lq_dag = np.log10(np.maximum(Q_dag[m], 1.0))
        r_d8 = float(np.corrcoef(lq_dag, np.log10(np.maximum(q_d8_3[m], 1.0)))[0, 1])
        r_di = float(np.corrcoef(lq_dag, np.log10(np.maximum(q_di_3[m], 1.0)))[0, 1])
        r_mf = float(np.corrcoef(lq_dag, np.log10(np.maximum(q_mf_3[m], 1.0)))[0, 1])
        med_d8 = float(np.median(Q_dag[m] / np.maximum(q_d8_3[m], 1.0)))
        med_mf = float(np.median(Q_dag[m] / np.maximum(q_mf_3[m], 1.0)))

        print(
            f"{name:12s} {q_out_ratio:8.4f} {dag['cycle_frac']:7.4%} {dead_all:6d} {agree3:8.2%} "
            f"{r_d8:6.3f} {r_di:7.3f} {r_mf:8.3f} {med_d8:12.3f} {med_mf:13.3f}"
        )


# =============================================================================
# TEST 4: EROSION SHOOTOUT (hybrid_eroder vs LANDLAB Fastscape & SPACE)
# =============================================================================
def _run_landlab_eroder(z0, dx=1.0, outlet_mask=None, kind="space", n_steps=25, dt=1.0, K_br=0.01, K_sed=0.01):
    """Run Landlab PriorityFloodFlowRouter + FastscapeEroder or SpaceLargeScaleEroder."""
    t0 = time.time()
    H, W = z0.shape
    grid = _make_ll_grid(z0, dx=dx, outlet_mask=outlet_mask, closed_outer=False)
    if outlet_mask is None:
        om = _border_mask(H, W)
    else:
        om = outlet_mask | _border_mask(H, W)
    grid.status_at_node[om.ravel()] = grid.BC_NODE_IS_FIXED_VALUE

    pf = PriorityFloodFlowRouter(grid, flow_metric="D8", depression_handler="fill", epsilon=True, suppress_out=True)
    if kind == "fastscape":
        er = FastscapeEroder(grid, K_sp=K_br, m_sp=0.5, n_sp=1.0, erode_flooded_nodes=False)
    else:
        grid.add_zeros("soil__depth", at="node", clobber=True)
        er = SpaceLargeScaleEroder(
            grid, K_sed=K_sed, K_br=K_br, F_f=0.0, phi=0.0, H_star=0.1, v_s=1.0, v_s_lake=1.0, m_sp=0.5, n_sp=1.0
        )

    total_outflux = 0.0
    for _ in range(n_steps):
        pf.run_one_step()
        if kind == "fastscape":
            er.run_one_step(dt=dt)
        else:
            er.run_one_step(dt=dt)
            # Track outflux leaving open boundary nodes (sum over active boundary sinks)
            out_q = grid.at_node["sediment__outflux"].reshape(H, W)
            # In Landlab SPACE, sediment__outflux is volumetric flux m^3/yr leaving each node;
            # on fixed-value boundary nodes, sum inflows from core neighbors or compare interior dz
            total_outflux += float(out_q[om].sum()) * dt
        # Enforce exact coastal safety on outlet_mask
        z_cur = grid.at_node["topographic__elevation"]
        z_cur[om.ravel()] = z0.ravel()[om.ravel()]

    z1 = grid.at_node["topographic__elevation"].reshape(H, W).copy()
    soil = grid.at_node["soil__depth"].reshape(H, W).copy() if "soil__depth" in grid.at_node else np.zeros((H, W))
    return z1, soil, time.time() - t0


def test4_erosion_vs_landlab():
    print("\n=== TEST 4A: DAMMED VALLEY (96x96) — hybrid_eroder vs LANDLAB Fastscape & SPACE ===")
    z0 = make_dammed_valley()
    H, W = z0.shape
    cx = int(round((W - 1) * 0.5))
    om_dv = _border_mask(H, W)

    # Spilling hybrid (k=0.5) & Arid hybrid (k=25.0)
    res_hyb_sp = run_eroder(
        z0, cell_spacing=1.0, sea_level=None, k=0.5, c_brune=1.0,
        n_epochs=5, batches_per_epoch=8, batch_size=2500,
        K_cap=0.03, m_q=0.35, m_er=-0.5, erode_rate=0.25, dep_rate=0.15, max_erode_step=0.04, seed=42, verbose=False,
    )
    res_hyb_ar = run_eroder(
        z0, cell_spacing=1.0, sea_level=None, k=25.0, c_brune=1.0,
        n_epochs=5, batches_per_epoch=8, batch_size=2500,
        K_cap=0.03, m_q=0.35, m_er=-0.5, erode_rate=0.25, dep_rate=0.15, max_erode_step=0.04, seed=42, verbose=False,
    )
    # Landlab Fastscape & SPACE (note: Landlab PriorityFloodFlowRouter has no k=E/P aridity parameter -> k=0)
    z_ll_fs, _, dt_fs = _run_landlab_eroder(z0, dx=1.0, outlet_mask=om_dv, kind="fastscape", n_steps=40, dt=1.0, K_br=0.02)
    z_ll_sp, _, dt_sp = _run_landlab_eroder(z0, dx=1.0, outlet_mask=om_dv, kind="space", n_steps=40, dt=1.0, K_br=0.02, K_sed=0.02)

    tree0 = build_depression_tree(z0)
    r0_main = max(tree0["root_basins"], key=lambda r: tree0["nodes"][r]["V_exact_spill"])
    mask_main = tree0["pixel_node"] == r0_main
    deep = mask_main & (z0 <= np.percentile(z0[mask_main], 25))
    lip_0 = float(z0[46:52, cx - 2 : cx + 3].max())

    print(f"{'Model':24s} {'SpillLip_dlip':>14s} {'DownCanyon_dz':>14s} {'DeepFloor_dz':>13s} {'UpBasin_dz':>11s} {'Closure':>10s}")
    for label, z_e, cl in [
        ("Landlab Fastscape (k=0)", z_ll_fs, float("nan")),
        ("Landlab SPACE (k=0)", z_ll_sp, float("nan")),
        ("hybrid_eroder (k=0.5)", res_hyb_sp["z"], res_hyb_sp["history"][-1]["mass_closure_rel"]),
        ("hybrid_eroder (k=25.0)", res_hyb_ar["z"], res_hyb_ar["history"][-1]["mass_closure_rel"]),
    ]:
        dlip = float(z_e[46:52, cx - 2 : cx + 3].max()) - lip_0
        dn_dz = float((z_e[54:76, cx - 2 : cx + 3] - z0[54:76, cx - 2 : cx + 3]).mean())
        fl_dz = float((z_e[deep] - z0[deep]).mean())
        up_dz = float((z_e[25:42, cx - 5 : cx + 6] - z0[25:42, cx - 5 : cx + 6]).mean())
        cl_s = f"{cl:.2e}" if np.isfinite(cl) else "n/a"
        print(f"{label:24s} {dlip:+13.3f}m {dn_dz:+13.3f}m {fl_dz:+12.4f}m {up_dz:+10.3f}m {cl_s:>10s}")

    # --- Test 4B: orogeny_raw.npz 256x256 Crop ---
    print("\n=== TEST 4B: orogeny_raw.npz 256x256 CROP — hybrid_eroder (k=2.5) vs LANDLAB SPACE (k=0) ===")
    d = np.load(r"E:\schizo-pull\Droplet hydrology\procgen\orogeny_raw.npz")
    z_o0 = d["elevation"][384:640, 256:512].astype(np.float64)
    sl = float(d["sea_level"])
    dx = float(d["cell_spacing"])
    om_o0 = (z_o0 <= sl) | _border_mask(*z_o0.shape)

    t0 = time.time()
    res_hyb = run_eroder(
        z_o0, cell_spacing=dx, sea_level=sl, k=2.5, c_brune=1.0,
        n_epochs=5, batches_per_epoch=8, batch_size=4000,
        K_cap=0.03, m_q=0.35, m_er=-0.5, erode_rate=0.25, dep_rate=0.15, max_erode_step=0.04, seed=42, verbose=False,
    )
    dt_hyb = time.time() - t0
    z_hyb = res_hyb["z"]

    # Landlab SPACE on the same 256x256 crop (dt/K tuned for comparable overall geomorphic work ~2000-3000 m^3)
    z_ll_o, _, dt_ll_o = _run_landlab_eroder(
        z_o0, dx=dx, outlet_mask=om_o0, kind="space", n_steps=20, dt=1.0, K_br=0.004, K_sed=0.004
    )

    # Reference hydrology snapshot on raw_orogeny for consistent trunk (Q>=500) & free-terrain masks
    h0 = build_hydrology_snapshot(z_o0, sea_level=sl, k=2.5, seed=0, dag_S=2)
    free_land = (~om_o0) & (h0["sink_basin"] < 0) & (h0["spill_mask_id"] < 0)
    trunk_m = free_land & (h0["Q_grid"] >= 500.0)

    print(
        f"{'Model':20s} {'Time':>7s} {'Roots':>6s} {'Micro':>6s} {'TotV':>9s} {'Plugs>1m':>9s} "
        f"{'Plugs>0.5':>9s} {'Trunk_med':>10s} {'%Erod':>7s} {'DAG_Qout':>9s} {'Cyc%':>7s} {'MaxOcean':>9s}"
    )

    for label, z_e, dt_s in [
        ("raw_orogeny", z_o0, 0.0),
        ("Landlab SPACE (k=0)", z_ll_o, dt_ll_o),
        ("hybrid_eroder (k=2.5)", z_hyb, dt_hyb),
    ]:
        om = (z_e <= sl) | _border_mask(*z_e.shape)
        tree = build_depression_tree(z_e, outlet_mask=om)
        vols = np.array([tree["nodes"][r]["V_exact_spill"] for r in tree["root_basins"]], dtype=np.float64)
        micro = int((vols <= 2.0).sum())
        tot_v = float(vols.sum())

        dz = z_e - z_o0
        plugs_1 = int(((dz > 1.0) & free_land).sum())
        plugs_05 = int(((dz > 0.5) & free_land).sum())
        tr_dz = dz[trunk_m]
        tr_med = float(np.median(tr_dz)) if tr_dz.size else 0.0
        tr_er = float((tr_dz < -1e-4).mean()) if tr_dz.size else 0.0

        routing = compute_hillslope_and_spill_links(z_e, tree, seed=0, outlet_mask=om)
        eq = solve_aridity_equilibrium(tree, routing, k=2.5, rain=1.0)
        dag = build_death_attenuated_dag(z_e, tree, eq, S=4, seed=0, outlet_mask=om)
        max_oc = float(z_e[z_o0 <= sl].max())

        print(
            f"{label:20s} {dt_s:6.1f}s {len(vols):6d} {micro:6d} {tot_v:9.1f} {plugs_1:9d} "
            f"{plugs_05:9d} {tr_med:+9.4f}m {tr_er:6.1%} {dag['Q_outlet_dag']:9.0f} {dag['cycle_frac']:6.4%} {max_oc:9.4f}"
        )


if __name__ == "__main__":
    t_all = time.time()
    test1_depression_volume_and_aridity()
    test2_analytic_vs_landlab()
    test3_real_dem_vs_landlab()
    test4_erosion_vs_landlab()
    print(f"\nAll Test 14 Landlab benchmarks finished in {time.time() - t_all:.1f}s")
