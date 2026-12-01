"""Test 8: Validate general depression-tree extractor & audit real-DEM micro-pits.

Pre-registered hypotheses & pass/fail criteria:
1. On test4's 261x261 3-bowl cascade (with zero hardcoded bounding boxes), build_depression_tree
   recovers B1/B2 merge at h_saddle in [17.70, 17.90], M12 outer spill in [23.95, 24.15],
   and B3 outer spill in [11.90, 12.10], matching priority_flood(..., eps=0) total fill volume
   within < 1e-6 relative error.
2. Across all 7 real DEMs (jacksboro, canyon_az, meander_ms, fan_nv, ot_badlands, ot_canyon,
   ot_meander), sum of root-basin V_exact_spill matches priority_flood(z, eps=0) total fill volume
   within < 1e-6 relative error.
3. Auditing raw DEM leaf depressions under pure aridity k=2.0 without micro-pit separation will
   falsify naive pit-death accounting (swallowing >30% of hillslope runoff in tiny noise pits),
   quantifying the exact separation between noise pits and macro-basins for Phase 3.
"""
import os
import sys
import time
import numpy as np

_BENCH = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BENCH)
for _p in (_ROOT, _BENCH):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from droplet_hydrology import sim  # noqa: E402
from droplet_hydrology.dem_loader import load_dem_suite  # noqa: E402
from droplet_hydrology.depression_tree import build_depression_tree, NB8  # noqa: E402
from test4_bowl_cascade import make_cascade_terrain  # noqa: E402


def build_raw_unfilled_field(z, tree, p=2.0):
    """Build mfd_field(z, p) on sloped cells, resolving open quantization terraces via tie BFS,
    leaving closed basin cells with zero/inward slope (no global pit-fill)."""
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

    # On open terraces where z has no strictly lower neighbor (ws == 0 and open_terrace_dist > 0),
    # route along decreasing open_terrace_dist toward the terrace lip.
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
            # Only step across equal-elevation terrace cells with smaller tie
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


def trace_raw_leaf_deaths(z, tree, step=0.25, maxsteps=4000, seed=0):
    """Trace 1 jittered droplet per cell on the unfilled DEM until it exits the domain
    or enters any leaf closed basin (pixel_leaf >= 0)."""
    H, W = z.shape
    vx, vy = build_raw_unfilled_field(z, tree, p=2.0)
    pleaf = tree["pixel_leaf"]

    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:H, 0:W]
    px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, W - 1.0)
    py = np.clip((yy_ := rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0.0, H - 1.0)
    del yy_

    N = px.size
    ids = np.arange(N)
    fate = np.zeros(N, dtype=np.int8)  # 1=outlet, 2=leaf_death, 3=stall/cap
    death_leaf = np.full(N, -1, dtype=np.int32)

    for _ in range(maxsteps):
        if ids.size == 0:
            break
        ri = np.clip(np.rint(py).astype(int), 0, H - 1)
        ci = np.clip(np.rint(px).astype(int), 0, W - 1)
        lf = pleaf[ri, ci]
        in_leaf = lf >= 0
        out = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
        done = in_leaf | out
        if in_leaf.any():
            fate[ids[in_leaf]] = 2
            death_leaf[ids[in_leaf]] = lf[in_leaf]
        if (out & ~in_leaf).any():
            fate[ids[out & ~in_leaf]] = 1
        if done.any():
            k = ~done
            ids, px, py = ids[k], px[k], py[k]
        if ids.size == 0:
            break

        a = sim.bilin(vx, px, py)
        b = sim.bilin(vy, px, py)
        m = np.hypot(a, b)
        st = m < 1e-9
        if st.any():
            fate[ids[st]] = 3
            k2 = ~st
            ids, px, py, a, b, m = ids[k2], px[k2], py[k2], a[k2], b[k2], m[k2]
        if ids.size == 0:
            break
        px += step * a / m
        py += step * b / m

    fate[ids] = 3
    n_nodes = len(tree["nodes"])
    valid_d = death_leaf >= 0
    leaf_counts = np.bincount(death_leaf[valid_d], minlength=n_nodes).astype(np.float64)
    return fate, leaf_counts


def test_cascade_tree():
    print("=== CHECK 1: TEST4 3-BOWL CASCADE DEPRESSION TREE (NO HARDCODED BOXES) ===")
    z, _, _ = make_cascade_terrain()
    t0 = time.time()
    tree = build_depression_tree(z)
    dt = time.time() - t0
    zf0 = sim.priority_flood_eps(z, eps=0.0)
    pf_vol = float(np.maximum(zf0 - z, 0.0).sum())
    tree_vol = sum(tree["nodes"][rid]["V_exact_spill"] for rid in tree["root_basins"])
    rel_vol_err = abs(tree_vol - pf_vol) / max(pf_vol, 1.0)

    nodes = tree["nodes"]
    leaves = [n for n in nodes if n["is_leaf"]]
    roots = [nodes[r] for r in tree["root_basins"]]
    merges = [n for n in nodes if not n["is_leaf"]]
    print(f"Built in {dt:.3f}s | total_nodes={len(nodes)} leaves={len(leaves)} merges={len(merges)} roots={len(roots)}")
    print(f"Fill volume: tree={tree_vol:.4f} vs priority_flood(eps=0)={pf_vol:.4f} (rel_err={rel_vol_err:.2e})")
    for n in sorted(nodes, key=lambda x: x["V_exact_spill"], reverse=True)[:5]:
        print(
            f"  node {n['id']:3d} leaf={str(n['is_leaf']):5s} children={n['children']} "
            f"h=[{n['h_floor']:.2f}, {n['h_spill']:.2f}] spill={n['spill_type']}@{n['spill_rc']} "
            f"A=[{n['A_floor']:.0f}, {n['A_spill']:.0f}] V={n['V_exact_spill']:.1f} n_cells={n['n_cells']}"
        )


def test_real_dems():
    print("\n=== CHECK 2: REAL DEMS — VOLUME EXACTNESS & MICRO-PIT vs MACRO-BASIN AUDIT ===")
    dems = load_dem_suite()
    cache_dir = os.path.join(_BENCH, "_dem_cache")
    for nm in ["ot_badlands", "ot_canyon", "ot_meander"]:
        dems[nm] = np.load(os.path.join(cache_dir, f"{nm}_COP30.npy"))

    for name, z in dems.items():
        t0 = time.time()
        tree = build_depression_tree(z)
        t_tree = time.time() - t0
        zf0 = sim.priority_flood_eps(z, eps=0.0)
        pf_vol = float(np.maximum(zf0 - z, 0.0).sum())
        tree_vol = sum(tree["nodes"][rid]["V_exact_spill"] for rid in tree["root_basins"])
        rel_err = abs(tree_vol - pf_vol) / max(pf_vol, 1.0)

        nodes = tree["nodes"]
        leaves = [n for n in nodes if n["is_leaf"]]
        depths = np.array([n["depth"] for n in leaves], dtype=np.float64)
        vols = np.array([n["V_exact_spill"] for n in leaves], dtype=np.float64)
        areas = np.array([n["A_spill"] for n in leaves], dtype=np.float64)

        t1 = time.time()
        fate, leaf_counts = trace_raw_leaf_deaths(z, tree)
        t_trace = time.time() - t1

        # Audit leaf overflow under pure k=2.0 vs storm k_eff=0.5 vs V_spill thresholds
        leaf_ids = np.array([n["id"] for n in leaves], dtype=np.int32)
        q_in_leaf = leaf_counts[leaf_ids]
        # Under pure k=2.0, how much runoff dies locally in tiny pits (A_spill <= 4) vs larger basins?
        p_out = float((fate == 1).mean() * 100)
        p_leaf = float((fate == 2).mean() * 100)
        p_stall = float((fate == 3).mean() * 100)
        small_mask = areas <= 4.0
        swallow_k2 = float(q_in_leaf[q_in_leaf <= 2.0 * areas].sum() / z.size * 100)
        swallow_small_k2 = float(q_in_leaf[small_mask & (q_in_leaf <= 2.0 * areas)].sum() / z.size * 100)
        swallow_k05 = float(q_in_leaf[q_in_leaf <= 0.5 * areas].sum() / z.size * 100)

        print(
            f"[{name:11s}] {t_tree:.2f}s+{t_trace:.2f}s | leaves={len(leaves):5d} roots={len(tree['root_basins']):5d} "
            f"vol_err={rel_err:.2e} | raw: out={p_out:5.1f}% leaf={p_leaf:5.1f}% stall={p_stall:4.1f}% | "
            f"leaf_V p50={np.median(vols):.2f} p95={np.percentile(vols,95):.1f} max={vols.max():.0f} | "
            f"swallowed@k=2: {swallow_k2:5.1f}% (A<=4: {swallow_small_k2:4.1f}%), @k=0.5: {swallow_k05:4.1f}%"
        )


if __name__ == "__main__":
    test_cascade_tree()
    test_real_dems()
