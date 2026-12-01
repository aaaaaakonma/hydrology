"""Test 15: Pre-Registered NHD / NHDPlus HR Ground-Truth Validation Suite.

Implements Stage 1 (H-NHD-1, H-NHD-2, H-NHD-3) of docs/NHD_TEST_PLAN.md across
5 diverse USGS WBDHU12 watersheds co-registered to 30 m USGS 3DEP DEMs (EPSG:5070),
benchmarked side-by-side against Landlab 2.11 PriorityFloodFlowRouter (D8, Dinf, Quinn).

Strictly anti-circular (GEMINI.md Rules 1-4):
  - Zero stream burning of NHDFlowline into the DEM.
  - Zero per-watershed post-hoc Q tuning (A_thresh derived from NHD perennial head TotDASqKM).
  - Reports both 1x1 exact pixel matches and 3x3 / 5x5 neighborhood matches explicitly.
"""

import os
import sys
import time
import warnings
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import geopandas as gpd
import py3dep
import pynhd
import rasterio.features
from shapely.geometry import LineString, MultiLineString

from landlab import RasterModelGrid
from landlab.components import PriorityFloodFlowRouter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from droplet_hydrology import (  # noqa: E402
    breach_thin_saddles,
    build_death_attenuated_dag,
    build_depression_tree,
    compute_hillslope_and_spill_links,
    solve_aridity_equilibrium,
)
from droplet_hydrology.death_infill_solver import build_death_informed_surface  # noqa: E402

CACHE_DIR = os.path.join(os.path.dirname(__file__), "_nhd_cache")
TARGET_CRS = 5070
RES_M = 30.0
BUF_M = 600.0  # 20 cells buffer around HUC-12 boundary

# Pinned 5 multi-regime USGS WBDHU12 watersheds (from docs/NHD_TEST_PLAN.md)
WATERSHEDS = [
    ("1_steep_ky", "051002040205", "Clifty Creek-Red River (Steep Canyon)"),
    ("2_meander_ms", "080302071002", "Gravel Bayou-Big Sunflower (Meander)"),
    ("3_arid_ivanpah", "160600151300", "Ivanpah Lake (Arid Playa/Fan)"),
    ("4_kettle_mn", "070101050101", "Pine Mountain Lake (Kettle Lakes)"),
    ("5_reservoir_tn", "060102051105", "Cove Creek (Valley + Reservoir)"),
]


def _fetch_or_load_watershed(key, huc12):
    """Fetch and cache 3DEP 30 m DEM + HUC12 + NHDPlusHR flowlines/waterbodies in EPSG:5070."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    npz_path = os.path.join(CACHE_DIR, f"{key}_{huc12}_dem30.npz")
    huc_path = os.path.join(CACHE_DIR, f"{key}_{huc12}_huc12.gpkg")
    fl_path = os.path.join(CACHE_DIR, f"{key}_{huc12}_flowline.gpkg")
    wb_path = os.path.join(CACHE_DIR, f"{key}_{huc12}_waterbody.gpkg")

    if all(os.path.exists(p) for p in (npz_path, huc_path, fl_path, wb_path)):
        d = np.load(npz_path)
        return (
            d["z"],
            d["in_huc"],
            float(d["x0"]),
            float(d["y0"]),
            float(d["dx"]),
            float(d["dy"]),
            gpd.read_file(huc_path),
            gpd.read_file(fl_path),
            gpd.read_file(wb_path),
        )

    print(f"  [fetch] Downloading {key} ({huc12}) from USGS 3DEP + NHDPlusHR...", flush=True)
    huc_4326 = pynhd.NHDPlusHR("huc12").byids("huc12", [huc12])
    huc_5070 = huc_4326.to_crs(TARGET_CRS)
    buf_5070 = huc_5070.geometry.iloc[0].buffer(BUF_M)
    buf_4326 = gpd.GeoSeries([buf_5070], crs=TARGET_CRS).to_crs(4326).iloc[0]

    dem = py3dep.get_dem(buf_4326.bounds, resolution=int(RES_M)).rio.reproject(TARGET_CRS, resolution=RES_M)
    z = np.asarray(dem.values, dtype=np.float64)
    if z.ndim == 3:
        z = z[0]
    # Fill any isolated boundary NaNs via nearest valid neighbor (never inside HUC)
    if np.isnan(z).any():
        _, idx = ndi.distance_transform_edt(np.isnan(z), return_distances=True, return_indices=True)
        z = z[tuple(idx)]

    x_coords = np.asarray(dem.x.values, dtype=np.float64)
    y_coords = np.asarray(dem.y.values, dtype=np.float64)
    x0, y0 = float(x_coords[0]), float(y_coords[0])
    dx = float(x_coords[1] - x_coords[0])
    dy = float(y_coords[1] - y_coords[0])
    transform = dem.rio.transform()

    in_huc = rasterio.features.rasterize(
        [(huc_5070.geometry.iloc[0], 1)],
        out_shape=z.shape,
        transform=transform,
        fill=0,
        dtype=np.uint8,
    ).astype(bool)

    fl_list = []
    for layer in ("flowline", "non_network_flowline"):
        try:
            gdf_l = pynhd.NHDPlusHR(layer).bygeom(buf_4326, geo_crs=4326)
            if len(gdf_l):
                gdf_l = gdf_l.to_crs(TARGET_CRS).copy()
                gdf_l.columns = [c.lower() if c != gdf_l.geometry.name else "geometry" for c in gdf_l.columns]
                gdf_l = gdf_l.set_geometry("geometry")
                gdf_l = gdf_l.loc[:, ~gdf_l.columns.duplicated()]
                gdf_l["is_network"] = (layer == "flowline")
                fl_list.append(gdf_l)
        except Exception:
            pass
    fl_5070 = (
        gpd.GeoDataFrame(gpd.pd.concat(fl_list, ignore_index=True), geometry="geometry", crs=TARGET_CRS)
        if fl_list
        else gpd.GeoDataFrame(geometry=[], crs=TARGET_CRS)
    )
    fl_5070.columns = [c.lower() if c != "geometry" else "geometry" for c in fl_5070.columns]
    fl_5070 = fl_5070.loc[:, ~fl_5070.columns.duplicated()]

    try:
        wb_5070 = pynhd.NHDPlusHR("waterbody").bygeom(buf_4326, geo_crs=4326).to_crs(TARGET_CRS)
        wb_5070.columns = [c.lower() if c != wb_5070.geometry.name else "geometry" for c in wb_5070.columns]
        wb_5070 = wb_5070.set_geometry("geometry")
        wb_5070 = wb_5070.loc[:, ~wb_5070.columns.duplicated()]
    except Exception:
        wb_5070 = gpd.GeoDataFrame(geometry=[], crs=TARGET_CRS)

    np.savez_compressed(npz_path, z=z, in_huc=in_huc, x0=x0, y0=y0, dx=dx, dy=dy)
    huc_5070.to_file(huc_path, driver="GPKG")
    fl_5070.to_file(fl_path, driver="GPKG")
    wb_5070.to_file(wb_path, driver="GPKG")
    return z, in_huc, x0, y0, dx, dy, huc_5070, fl_5070, wb_5070


def _xy_to_px(x, y, x0, y0, dx, dy):
    """Map projected EPSG:5070 meters to continuous pixel-center (col, row) coordinates."""
    return (x - x0) / dx, (y - y0) / dy


def _iter_lines(geom):
    """Yield non-empty LineString parts from LineString, MultiLineString, or GeometryCollection."""
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        if geom.length > 0:
            yield geom
    elif hasattr(geom, "geoms"):
        for g in geom.geoms:
            yield from _iter_lines(g)


def _sample_lines_px(geoms, x0, y0, dx, dy, step_px=0.5):
    """Sample LineString/MultiLineString geometries every step_px pixels -> (N, 2) (col, row)."""
    pts = []
    for geom in geoms:
        for ln in _iter_lines(geom):
            step_m = step_px * abs(dx)
            n = max(2, int(np.ceil(ln.length / step_m)) + 1)
            for s in np.linspace(0.0, ln.length, n):
                p = ln.interpolate(s)
                c, r = _xy_to_px(p.x, p.y, x0, y0, dx, dy)
                pts.append((c, r))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _run_ll(z, dx_m, flow_metric="D8", depression_handler="fill"):
    H, W = z.shape
    grid = RasterModelGrid((H, W), xy_spacing=abs(dx_m))
    grid.add_field("topographic__elevation", z.ravel().copy(), at="node")
    pf = PriorityFloodFlowRouter(
        grid,
        flow_metric=flow_metric,
        depression_handler=depression_handler,
        epsilon=True,
        accumulate_flow=True,
        suppress_out=True,
    )
    pf.run_one_step()
    Q_cells = grid.at_node["drainage_area"].reshape(H, W) / (abs(dx_m) ** 2)
    flooded = (grid.at_node["flood_status_code"].reshape(H, W) == 3)
    return Q_cells, flooded


def _centerline_metrics(nhd_pts, method_pts):
    """Compute bidirectional chamfer p50/p90 and buffered precision/recall/F1 in pixels."""
    if nhd_pts.shape[0] == 0 or method_pts.shape[0] == 0:
        return dict(p50_rec=np.nan, p90_rec=np.nan, p50_prec=np.nan, sym_p50=np.nan, f1_15=np.nan, f1_30=np.nan)
    t_m = cKDTree(method_pts)
    t_n = cKDTree(nhd_pts)
    d_rec, _ = t_m.query(nhd_pts)
    d_prec, _ = t_n.query(method_pts)
    p50_rec = float(np.median(d_rec))
    p90_rec = float(np.percentile(d_rec, 90))
    p50_prec = float(np.median(d_prec))
    sym_p50 = 0.5 * (p50_rec + p50_prec)

    def _f1(thresh):
        rec = float((d_rec <= thresh).mean())
        prec = float((d_prec <= thresh).mean())
        return 2.0 * rec * prec / max(rec + prec, 1e-12)

    return dict(
        p50_rec=p50_rec,
        p90_rec=p90_rec,
        p50_prec=p50_prec,
        sym_p50=sym_p50,
        f1_15=_f1(1.5),
        f1_30=_f1(3.0),
    )


def run_nhd_validation():
    warnings.filterwarnings("ignore", category=FutureWarning)
    t_all = time.time()

    h1_rows = []
    h2_rows = []
    h3_rows = []

    for key, huc12, desc in WATERSHEDS:
        print(f"\n--- Processing {key} ({huc12}: {desc}) ---", flush=True)
        z, in_huc, x0, y0, dx, dy, huc_gdf, fl_gdf, wb_gdf = _fetch_or_load_watershed(key, huc12)
        H, W = z.shape
        dx_m = abs(dx)
        cell_km2 = (dx_m * dx_m) / 1e6
        huc_poly = huc_gdf.geometry.iloc[0]

        # Clip flowlines strictly inside HUC-12 and apply pre-defined NHD filtering
        if len(fl_gdf):
            fl_clip = gpd.clip(fl_gdf, huc_poly)
            fl_nat = fl_clip[fl_clip["ftype"] == 460].copy()
        else:
            fl_nat = gpd.GeoDataFrame(geometry=[], crs=TARGET_CRS)

        if "totdasqkm" in fl_nat.columns and (fl_nat["totdasqkm"] > 0).any():
            per = fl_nat[(fl_nat["fcode"] == 46006) & (fl_nat["totdasqkm"] > 0)]
            src_df = per if len(per) else fl_nat[fl_nat["totdasqkm"] > 0]
            a_thresh_km2 = float(src_df["totdasqkm"].min())
        else:
            a_thresh_km2 = 0.5  # fallback if network TotDASqKM absent
        a_thresh_km2 = max(a_thresh_km2, 4.0 * cell_km2)  # at least 4 cells
        q_thresh = a_thresh_km2 / cell_km2

        fl_eval = fl_nat[fl_nat["totdasqkm"] >= a_thresh_km2] if "totdasqkm" in fl_nat.columns else fl_nat
        if len(fl_eval) == 0:
            fl_eval = fl_nat
        nhd_pts = _sample_lines_px(fl_eval.geometry, x0, y0, dx, dy, step_px=0.5)

        # Build droplet_hydrology tree + routing + DAG on raw z (with hydro-flattened surface lake detection)
        tree = build_depression_tree(z)
        routing = compute_hillslope_and_spill_links(z, tree, seed=0)
        eq0 = solve_aridity_equilibrium(tree, routing, k=0.0, rain=1.0)
        eq25 = solve_aridity_equilibrium(tree, routing, k=2.5, rain=1.0)
        eq10 = solve_aridity_equilibrium(tree, routing, k=10.0, rain=1.0)

        dag0 = build_death_attenuated_dag(z, tree, eq0, S=4, seed=0)
        dag25 = build_death_attenuated_dag(z, tree, eq25, S=4, seed=0)

        # Thin-saddle culvert breaching (1..2 px embankments, protecting >=20 px flat lakes)
        z_br, br_info = breach_thin_saddles(z, return_info=True)
        tree_br = build_depression_tree(z_br)
        routing_br = compute_hillslope_and_spill_links(z_br, tree_br, seed=0)
        eq0_br = solve_aridity_equilibrium(tree_br, routing_br, k=0.0, rain=1.0)
        eq25_br = solve_aridity_equilibrium(tree_br, routing_br, k=2.5, rain=1.0)
        eq10_br = solve_aridity_equilibrium(tree_br, routing_br, k=10.0, rain=1.0)
        dag0_br = build_death_attenuated_dag(z_br, tree_br, eq0_br, S=4, seed=0)

        # Map DAG Q onto (H, W) grid for drainage area comparisons
        def _dag_q_grid(dag):
            qg = np.zeros((H, W), dtype=np.float64)
            nr = np.clip(np.rint(dag["node_y"]).astype(np.int64), 0, H - 1)
            nc = np.clip(np.rint(dag["node_x"]).astype(np.int64), 0, W - 1)
            np.maximum.at(qg, (nr, nc), dag["Q"])
            return qg

        Q_dag0 = _dag_q_grid(dag0)
        Q_dag25 = _dag_q_grid(dag25)
        Q_dag0_br = _dag_q_grid(dag0_br)

        # Run Landlab D8, Dinf, Quinn MFD, D8(breach) on raw z + D8(fill) on z_br
        Q_d8, ll_flooded = _run_ll(z, dx_m, flow_metric="D8")
        Q_dinf, _ = _run_ll(z, dx_m, flow_metric="Dinf")
        Q_mfd, _ = _run_ll(z, dx_m, flow_metric="Quinn")
        Q_d8_llb, ll_b_flooded = _run_ll(z, dx_m, flow_metric="D8", depression_handler="breach")
        Q_d8_br, ll_br_flooded = _run_ll(z_br, dx_m, flow_metric="D8")

        # --- H-NHD-1: Centerline Localization ---
        for d_name, dag_obj in [("DAG_V2_iso(k=0)", dag0), (f"DAG_Br2({br_info['n_breached']})", dag0_br)]:
            dag_mask = (dag_obj["Q"] >= q_thresh)
            dc = dag_obj["node_x"][dag_mask]
            dr = dag_obj["node_y"][dag_mask]
            di = np.clip(np.rint(dr).astype(np.int64), 0, H - 1)
            dj = np.clip(np.rint(dc).astype(np.int64), 0, W - 1)
            in_d = in_huc[di, dj]
            dag_pts = np.column_stack([dc[in_d], dr[in_d]])
            m_dag = _centerline_metrics(nhd_pts, dag_pts)
            h1_rows.append((key, f"{H}x{W}", a_thresh_km2, nhd_pts.shape[0], d_name, m_dag))

        for ll_name, Q_ll in [
            ("Landlab_D8", Q_d8),
            ("Landlab_Dinf", Q_dinf),
            ("Landlab_Quinn", Q_mfd),
            ("Landlab_D8_brch", Q_d8_llb),
            ("Landlab_D8_onBr2", Q_d8_br),
        ]:
            rr_ll, cc_ll = np.nonzero(in_huc & (Q_ll >= q_thresh))
            ll_pts = np.column_stack([cc_ll.astype(np.float64), rr_ll.astype(np.float64)])
            m_ll = _centerline_metrics(nhd_pts, ll_pts)
            h1_rows.append((key, f"{H}x{W}", a_thresh_km2, nhd_pts.shape[0], ll_name, m_ll))

        # --- H-NHD-2: Cumulative Drainage Area vs TotDASqKM ---
        if "totdasqkm" in fl_eval.columns and len(fl_eval):
            mid_rc = []
            da_true = []
            for _, row in fl_eval.iterrows():
                da = float(row["totdasqkm"])
                if not np.isfinite(da) or da < a_thresh_km2:
                    continue
                lines = list(_iter_lines(row.geometry))
                if not lines:
                    continue
                geom = max(lines, key=lambda g: g.length)
                mp = geom.interpolate(0.5 * geom.length)
                c_f, r_f = _xy_to_px(mp.x, mp.y, x0, y0, dx, dy)
                ri, ci = int(round(r_f)), int(round(c_f))
                if 0 <= ri < H and 0 <= ci < W and in_huc[ri, ci]:
                    mid_rc.append((ri, ci))
                    da_true.append(da)
            da_true = np.asarray(da_true, dtype=np.float64)
            if da_true.size >= 5:
                rs = np.array([p[0] for p in mid_rc], dtype=np.int64)
                cs = np.array([p[1] for p in mid_rc], dtype=np.int64)

                def _da_eval(Q_arr, size):
                    q_win = Q_arr if size == 1 else ndi.maximum_filter(Q_arr, size=size)
                    pred_km2 = np.maximum(q_win[rs, cs] * cell_km2, 1e-6)
                    r_log = float(np.corrcoef(np.log10(da_true), np.log10(pred_km2))[0, 1])
                    rat = pred_km2 / da_true
                    med_rat = float(np.median(rat))
                    w25 = float(((rat >= 0.75) & (rat <= 1.25)).mean())
                    return r_log, med_rat, w25

                h2_rows.append((
                    key, da_true.size,
                    _da_eval(Q_dag0, 1),
                    _da_eval(Q_dag0, 3),
                    _da_eval(Q_dag0, 5),
                    _da_eval(Q_dag0_br, 5),
                    _da_eval(Q_dag25, 5),
                    _da_eval(Q_d8, 5),
                    _da_eval(Q_d8_llb, 5),
                    _da_eval(Q_d8_br, 5),
                    _da_eval(Q_dinf, 5),
                ))

        # --- H-NHD-3: Lakes & Playas vs NHDWaterbody ---
        if len(wb_gdf):
            wb_clip = gpd.clip(wb_gdf, huc_poly)
            wb_clip = wb_clip[wb_clip["ftype"].isin([390, 436, 361])].copy()
        else:
            wb_clip = gpd.GeoDataFrame(geometry=[], crs=TARGET_CRS)

        if len(wb_clip):
            wb_mask = rasterio.features.rasterize(
                [(g, 1) for g in wb_clip.geometry if g is not None and not g.is_empty],
                out_shape=(H, W),
                transform=rasterio.Affine(dx, 0.0, x0 - 0.5 * dx, 0.0, dy, y0 - 0.5 * dy),
                fill=0,
                dtype=np.uint8,
            ).astype(bool) & in_huc
        else:
            wb_mask = np.zeros((H, W), dtype=bool)

        t_fl_all = cKDTree(nhd_pts) if nhd_pts.shape[0] else None

        def _eval_h3(label_mode, t_obj, eq_25, eq_10, ll_fl_mask):
            tree_lake = (t_obj["pixel_node"] >= 0) & in_huc
            ll_lake = ll_fl_mask & in_huc
            iou_tree = float((tree_lake & wb_mask).sum() / max((tree_lake | wb_mask).sum(), 1))
            iou_ll = float((ll_lake & wb_mask).sum() / max((ll_lake | wb_mask).sum(), 1))

            n_wb_big = 0
            n_playa = 0
            n_playa_closed_10 = 0
            n_lake_spilling_25 = 0
            spill_dists = []

            def _active_mode(eq, nid):
                cur = nid
                while cur >= 0:
                    st = eq["node_state"][cur]
                    if st is not None and st["active_mode"] in (
                        "dry",
                        "eq_lake",
                        "merged_closed",
                        "separate",
                        "saddle_borderline",
                        "spilling",
                        "merged_spilling",
                        "saddle_spill",
                    ):
                        return st["active_mode"], cur
                    cur = t_obj["nodes"][cur]["parent"]
                return "none", nid

            for _, wrow in wb_clip.iterrows():
                geom = wrow.geometry
                if geom is None or geom.is_empty:
                    continue
                pmask = rasterio.features.rasterize(
                    [(geom, 1)],
                    out_shape=(H, W),
                    transform=rasterio.Affine(dx, 0.0, x0 - 0.5 * dx, 0.0, dy, y0 - 0.5 * dy),
                    fill=0,
                    dtype=np.uint8,
                ).astype(bool)
                if pmask.sum() < 4:
                    continue
                n_wb_big += 1
                ftype = int(wrow["ftype"])
                nids = t_obj["pixel_node"][pmask]
                nids = nids[nids >= 0]
                if nids.size == 0:
                    if ftype == 361:
                        n_playa += 1
                    continue
                vals, cnts = np.unique(nids, return_counts=True)
                dom_nid = int(vals[np.argmax(cnts)])
                m25, _ = _active_mode(eq_25, dom_nid)
                m10, _ = _active_mode(eq_10, dom_nid)
                if ftype == 361:
                    n_playa += 1
                    if m10 in ("dry", "eq_lake", "merged_closed", "separate", "saddle_borderline"):
                        n_playa_closed_10 += 1
                else:
                    if m25 in ("spilling", "merged_spilling", "saddle_spill"):
                        n_lake_spilling_25 += 1

                sp_rc = t_obj["nodes"][dom_nid]["spill_out_rc"]
                if sp_rc is not None and t_fl_all is not None:
                    d_sp, _ = t_fl_all.query([float(sp_rc[1]), float(sp_rc[0])])
                    spill_dists.append(float(d_sp))

            med_sp_dist = float(np.median(spill_dists)) if spill_dists else float("nan")
            h3_rows.append((
                f"{key}:{label_mode}", int(wb_mask.sum()), int(tree_lake.sum()), iou_tree, iou_ll,
                n_wb_big, n_playa, n_playa_closed_10, n_lake_spilling_25, med_sp_dist,
            ))

        _eval_h3("raw", tree, eq25, eq10, ll_flooded)
        _eval_h3("Br2", tree_br, eq25_br, eq10_br, ll_br_flooded)

    # --- Print Summary Tables ---
    print("\n=== H-NHD-1: CENTERLINE LOCALIZATION vs NHDFlowline (30 m 3DEP, EPSG:5070) ===")
    print(
        f"{'Watershed':16s} {'Shape':>9s} {'A_th(km2)':>9s} {'Method':16s} "
        f"{'p50_Rec':>8s} {'p90_Rec':>8s} {'p50_Prec':>8s} {'Sym_p50':>8s} {'F1@1.5p':>8s} {'F1@3.0p':>8s}"
    )
    for key, shp, ath, _npts, meth, m in h1_rows:
        print(
            f"{key:16s} {shp:>9s} {ath:9.3f} {meth:16s} "
            f"{m['p50_rec']:7.2f}p {m['p90_rec']:7.2f}p {m['p50_prec']:7.2f}p "
            f"{m['sym_p50']:7.2f}p {m['f1_15']:8.3f} {m['f1_30']:8.3f}"
        )

    print("\n=== H-NHD-2: CUMULATIVE DRAINAGE AREA vs NHDPlus TotDASqKM ===")
    print(
        f"{'Watershed':16s} {'N':>4s} | {'DAG(1x1)':>14s} | {'DAG(3x3)':>14s} | "
        f"{'DAG(5x5)':>14s} | {'DAG_Br2(5x5)':>14s} | {'LL_D8(5x5)':>14s} | {'LL_Brch(5x5)':>14s} | {'LL_onBr2(5x5)':>14s} | {'LL_Dinf(5x5)':>14s}"
    )
    def _fmt(t):
        return f"{t[0]:.3f}/{t[1]:.2f}/{t[2]*100:3.0f}%"
    for key, nseg, d1, d3, d5, dbr, _dk25, ld8, ldb, ldob, ldi in h2_rows:
        print(
            f"{key:16s} {nseg:4d} | {_fmt(d1):>14s} | {_fmt(d3):>14s} | "
            f"{_fmt(d5):>14s} | {_fmt(dbr):>14s} | {_fmt(ld8):>14s} | {_fmt(ldb):>14s} | {_fmt(ldob):>14s} | {_fmt(ldi):>14s}"
        )

    print("\n=== H-NHD-3: LAKES & PLAYAS vs NHDWaterbody ===")
    print(
        f"{'Watershed':20s} {'WB_px':>6s} {'Tree_px':>7s} {'IoU_Tree':>8s} {'IoU_LL':>8s} "
        f"{'WB>=4px':>7s} {'Playa_cl@10':>11s} {'Lake_sp@2.5':>11s} {'MedSpillDist':>12s}"
    )
    for key, wpx, tpx, it, il, nbig, npl, nplc, nlsp, msd in h3_rows:
        pl_s = f"{nplc}/{npl}" if npl else "0/0"
        lk_s = f"{nlsp}/{max(nbig-npl,0)}" if (nbig - npl) else "0/0"
        print(
            f"{key:20s} {wpx:6d} {tpx:7d} {it:8.3f} {il:8.3f} "
            f"{nbig:7d} {pl_s:>11s} {lk_s:>11s} {msd:11.2f}p"
        )

    print(f"\nAll Test 15 NHD checks finished in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    run_nhd_validation()
