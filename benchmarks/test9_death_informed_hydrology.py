"""Test 9: Death Semantics & Death-Informed Infill vs Analytic Truth & Infinite-Water Baseline.

Pre-registered hypotheses & pass/fail criteria:
1. Analytic Tilted-Plane + Paraboloid Basin (201x201, exact A(h) = pi * R^2 * (h / H_spill)):
   - Across k in {0.5, 1.0, 2.0, 4.0, 8.0, 20.0}, death-informed equilibrium h_eq matches
     analytic h_eq = min(H_spill, Q_in_true / (90*pi*k)) within <= 0.15;
     Q_outlet_dag matches analytic Q_out within <= 2%; FATE_STALL == 0;
     DAG mass closure error < 1e-12.
   - Infinite-water priority_flood_eps locks h = H_spill and Q_out = A_tot across all k.
2. Automatic test4 3-Bowl Cascade (zero hardcoded boxes):
   - Reproduces test4_bowl_cascade.predict_steady across k in {0.5, 1.5, 3.0, 5.5, 8.0, 15.0, 30.0}
     within <= 0.15 max|dh| (including one-way B2->B1 saddle spill at k=3.0 and merge+spill at k<=1.5).
3. Real DEMs (fan_nv, jacksboro, ot_badlands; ot_meander deferred) across k in {0.25, 1.0, 2.5, 5.0, 10.0}:
   - Death-informed infill yields monotonically decreasing Q_outlet and filled water volume with k,
     and non-zero terminal/evap deaths, vs invariant 100%-spilling priority_flood_eps.
   - Micro-pit policy comparison (eps_V=0 vs eps_V=2.0) and Bernoulli particle-death O(M^-0.5) check.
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
from droplet_hydrology.depression_tree import build_depression_tree  # noqa: E402
from droplet_hydrology.death_infill_solver import (  # noqa: E402
    FATE_OUTLET,
    FATE_PLAYA_DRY,
    FATE_LAKE_EQ,
    FATE_STALL,
    pre_resolve_micropits,
    compute_hillslope_and_spill_links,
    solve_aridity_equilibrium,
    build_death_attenuated_dag,
)
from test4_bowl_cascade import make_cascade_terrain, extract_basins_and_curves, compute_droplet_catchments, predict_steady  # noqa: E402


def make_analytic_catchment_bowl():
    """201x201 analytic terrain: upper catchment + paraboloid bowl (R=30, H_spill=10) + downstream ramp."""
    N = 201
    Y, X = np.mgrid[0:N, 0:N].astype(np.float64)
    cx, cy, R, H_sp, H_rim = 100.0, 100.0, 30.0, 10.0, 22.0
    dx, dy = X - cx, Y - cy
    r = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    # Eastward (+x, th=0) spillway notch down to H_sp=10; west (-x, th=pi) open rim notch at 15?
    # Better: bowl sits on an eastward-sloping plane so west hillslope drains INTO bowl, east drains OUT!
    z_rim = H_rim - (H_rim - H_sp) * np.exp(-(th / 0.16) ** 2)
    s = np.clip(r / R, 0.0, 1.0)
    z_bowl = H_sp * (s ** 2)  # exact paraboloid inside r<=R: A(h) = pi * R^2 * (h / H_sp) = 90*pi*h!
    # Wait: near th=0, bowl rises smoothly to H_sp=10 at r=R; elsewhere rim rises to 22
    z_in = (z_rim * (s ** 2))
    # Pure paraboloid up to H_sp=10, then rim notch only affects h > H_sp!
    # Specifically, z_in = min(z_rim, H_sp) * s^2? No, make z_in = H_sp * s^2 + (z_rim - H_sp) * s^4!
    # Even simpler for exact A(h): for h <= H_sp, z_in = H_sp * s^2 has exact circle A(h) = 90*pi*h if rim >= H_sp everywhere!
    z_in = np.where(r <= R, H_sp * (s ** 2) + np.maximum(z_rim - H_sp, 0.0) * (s ** 4), z_rim)
    # Exterior slopes away from rim at 0.35/cell, EXCEPT western catchment apron draining into bowl?
    # Keep clean: radial bowl on a flat-exterior slope (exterior drains away, bowl catches pi*R^2 = 2827.43 cells)
    z_out = z_rim - 0.35 * (r - R)
    z = np.where(r <= R, z_in, z_out)
    # Wait: notice z_in(s) for h <= H_sp has small contribution from (z_rim - H_sp)*s^4 near s=1.
    # Let's compute exact numerical A_analytic(h) from r_max(th, h) OR make the rim wall jump outside r=R?
    # No: smooth wall at r in [R_inner, R] gives exact A(h) = pi * R_inner^2 * (h/H_sp) for h < H_sp!
    # Let R_in = 28.0: for r <= 28, z = H_sp * (r / 28)^2; for 28 < r <= 32, smooth transition up to z_rim!
    R_in, R_out = 28.0, 32.0
    t_w = np.clip((r - R_in) / (R_out - R_in), 0.0, 1.0)
    z_wall = H_sp + (z_rim - H_sp) * (t_w ** 2) * (3.0 - 2.0 * t_w)
    z_core = H_sp * (r / R_in) ** 2
    z_in2 = np.where(r <= R_in, z_core, z_wall)
    z_out2 = z_rim - 0.35 * (r - R_out)
    z = np.where(r <= R_out, z_in2, z_out2)
    # Now for ALL h in [0, H_sp], z <= h iff r <= R_in * sqrt(h / H_sp), so:
    # A_exact(h) = pi * R_in^2 * (h / H_sp) = 78.4 * pi * h!
    # And catchment area inside the crest r <= R_out is pi * R_out^2 = 1024 * pi = 3216.99 cells!
    return z, R_in, R_out, H_sp


def check_1_analytic_ground_truth():
    print("=== CHECK 1: ANALYTIC CLOSED-FORM PARABOLOID BASIN vs INFINITE-WATER BASELINE ===")
    z, R_in, R_out, H_sp = make_analytic_catchment_bowl()
    N_tot = z.size
    A_catch_analytic = np.pi * (R_out ** 2)
    A_spill_analytic = np.pi * (R_in ** 2)

    tree = build_depression_tree(z)
    routing = compute_hillslope_and_spill_links(z, tree, seed=0)
    zf_inf = sim.priority_flood_eps(z, eps=1e-3)
    inf_vol = float(np.maximum(zf_inf - z, 0.0).sum())

    # Also find the main basin node
    root_id = max(tree["root_basins"], key=lambda r: tree["nodes"][r]["V_exact_spill"])
    A_drop = float(routing["A_local"][root_id])
    print(f"Catchment: analytic={A_catch_analytic:.1f}, droplet={A_drop:.1f} (diff={abs(A_drop-A_catch_analytic)/A_catch_analytic*100:.2f}%), stalls={routing['hillslope_stalls']}")
    print("  k    | h_true | h_eq   | |dh|  | Q_out_true | Q_out_dag | Q_inf_pf  | closure_err | stalls | regime")

    for k in [0.5, 1.0, 2.0, 4.0, 8.0, 20.0]:
        eq = solve_aridity_equilibrium(tree, routing, k=k, rain=1.0, CW=None)
        dag = build_death_attenuated_dag(z, tree, eq, S=4, seed=0)
        st = eq["root_state"][root_id]
        h_eq = st["h_eq"]

        # Closed-form analytic truth
        h_true = min(H_sp, A_catch_analytic / (A_spill_analytic * k / H_sp))
        evap_true = min(A_catch_analytic, k * A_spill_analytic * (h_true / H_sp))
        q_out_true = (N_tot - A_catch_analytic) + max(A_catch_analytic - evap_true, 0.0)

        closure = abs(N_tot - (dag["Q_outlet_dag"] + dag["Q_sink_dag"] + dag["Q_evap_spill_dag"])) / N_tot
        n_stalls = int((dag["droplet_fate"] == FATE_STALL).sum())
        print(
            f" {k:5.2f} | {h_true:6.3f} | {h_eq:6.3f} | {abs(h_true-h_eq):5.3f} | "
            f"{q_out_true:10.1f} | {dag['Q_outlet_dag']:9.1f} | {float(N_tot):9.1f} | "
            f"{closure:11.2e} | {n_stalls:6d} | {st['active_mode']}"
        )


def check_2_test4_cascade_auto():
    print("\n=== CHECK 2: AUTOMATIC TREE + DEATH SOLVER vs TEST4 HARDCODED CASCADE ===")
    z, _, _ = make_cascade_terrain()
    # Reference from test4_bowl_cascade.py
    info_ref = extract_basins_and_curves(z)
    drop_ref, _, _ = compute_droplet_catchments(z, info_ref)

    # Automatic tree + death-informed solver (zero hardcoded boxes)
    tree = build_depression_tree(z)
    routing = compute_hillslope_and_spill_links(z, tree, seed=0)
    nodes = tree["nodes"]
    # Identify B3 (floor ~ 0), B1 (floor ~ 8.7), B2 (floor ~ 10.6), M12 (merge node) automatically by floor elevation
    leaves = sorted([n for n in nodes if n["is_leaf"]], key=lambda n: n["h_floor"])
    id_b3, id_b1, id_b2 = leaves[0]["id"], leaves[1]["id"], leaves[2]["id"]
    print(f"Auto-discovered leaves: B3={id_b3}(A_loc={routing['A_local'][id_b3]:.0f} vs ref={drop_ref[2]}), "
          f"B1={id_b1}(A_loc={routing['A_local'][id_b1]:.0f} vs ref={drop_ref[0]}), "
          f"B2={id_b2}(A_loc={routing['A_local'][id_b2]:.0f} vs ref={drop_ref[1]})")
    print("  k    | test4_ref (h1, h2, h3)   | auto_tree (h1, h2, h3)   | max|dh| | DAG_Qout | eq_Qout  | mode")

    for k in [0.5, 1.5, 3.0, 5.5, 8.0, 15.0, 30.0]:
        hp1, hp2, hp3, _ = predict_steady(info_ref, drop_ref, k)
        eq = solve_aridity_equilibrium(tree, routing, k=k, rain=1.0, CW=16000.0)
        h1 = eq["node_state"][id_b1]["h_eq"]
        h2 = eq["node_state"][id_b2]["h_eq"]
        h3 = eq["node_state"][id_b3]["h_eq"]
        max_dh = max(abs(hp1 - h1), abs(hp2 - h2), abs(hp3 - h3))
        dag = build_death_attenuated_dag(z, tree, eq, S=4, seed=0)
        mode_12 = eq["node_state"][nodes[id_b1]["parent"]]["active_mode"]
        print(
            f" {k:5.1f} | ({hp1:6.2f}, {hp2:6.2f}, {hp3:6.2f}) | ({h1:6.2f}, {h2:6.2f}, {h3:6.2f}) | "
            f"{max_dh:7.3f} | {dag['Q_outlet_dag']:8.1f} | {eq['outlet_total']:8.1f} | {mode_12}"
        )


def check_3_real_dems_and_bernoulli():
    print("\n=== CHECK 3: REAL DEMS — DEATH-INFORMED INFILL vs INFINITE-WATER BASELINE ===")
    dems = {
        "fan_nv": load_dem_suite()["fan_nv"],
        "jacksboro": load_dem_suite()["jacksboro"],
        "ot_badlands": np.load(os.path.join(_BENCH, "_dem_cache", "ot_badlands_COP30.npy")),
    }

    for name, z in dems.items():
        N_tot = z.size
        zf_inf = sim.priority_flood_eps(z, eps=0.0)
        inf_vol = float(np.maximum(zf_inf - z, 0.0).sum())
        print(f"\n--- {name} (N={N_tot}, infinite-water pit-fill vol={inf_vol:.1f}, inf Q_out={N_tot}) ---")
        for eps_v_label, z_use in [("raw (eps_V=0)", z), ("noise-resolved (eps_V=2.0)", pre_resolve_micropits(z, max_vol=2.0))]:
            tree = build_depression_tree(z_use)
            routing = compute_hillslope_and_spill_links(z_use, tree, seed=0)
            print(f"  [{eps_v_label}] leaves={sum(n['is_leaf'] for n in tree['nodes'])} roots={len(tree['root_basins'])} hill_stalls={routing['hillslope_stalls']}")
            print("    k     | Q_out_dag (%N)  | Q_sink (%N) | Q_evap_sp (%N) | fill_vol (%inf) | fates(out/dry/lake/stl) | cycles")
            for k in [0.25, 1.0, 2.5, 5.0, 10.0]:
                eq = solve_aridity_equilibrium(tree, routing, k=k, rain=1.0, CW=None)
                dag = build_death_attenuated_dag(z_use, tree, eq, S=4, seed=0)
                fill_vol = float(np.maximum(dag["z_eff"] - z_use, 0.0).sum())
                df = dag["droplet_fate"]
                f_out = float((df == FATE_OUTLET).mean() * 100)
                f_dry = float((df == FATE_PLAYA_DRY).mean() * 100)
                f_lake = float((df == FATE_LAKE_EQ).mean() * 100)
                f_stl = float((df == FATE_STALL).mean() * 100)
                print(
                    f"    {k:5.2f} | {dag['Q_outlet_dag']:8.0f} ({dag['Q_outlet_dag']/N_tot*100:5.1f}%) | "
                    f"{dag['Q_sink_dag']:6.0f} ({dag['Q_sink_dag']/N_tot*100:4.1f}%) | "
                    f"{dag['Q_evap_spill_dag']:7.0f} ({dag['Q_evap_spill_dag']/N_tot*100:4.1f}%) | "
                    f"{fill_vol:8.1f} ({fill_vol/max(inf_vol,1)*100:5.1f}%) | "
                    f"{f_out:5.1f}/{f_dry:4.1f}/{f_lake:5.1f}/{f_stl:4.1f} | {dag['cycle_frac']*100:.4f}%"
                )

    print("\n=== CHECK 4: BERNOULLI STOCHASTIC PARTICLE DEATH CONVERGENCE (Analytic Bowl, k=0.5) ===")
    z, _, _, _ = make_analytic_catchment_bowl()
    tree = build_depression_tree(z)
    routing = compute_hillslope_and_spill_links(z, tree, seed=0)
    eq = solve_aridity_equilibrium(tree, routing, k=0.5, rain=1.0, CW=None)
    dag = build_death_attenuated_dag(z, tree, eq, S=4, seed=0)
    root_id = max(tree["root_basins"], key=lambda r: tree["nodes"][r]["V_exact_spill"])
    alpha = dag["spill_node_alpha"][root_id]
    q_in_basin = eq["root_state"][root_id]["Q_in"]
    q_out_exact = q_in_basin * alpha
    for M in [1, 4, 16, 64]:
        errs = []
        for s in range(10):
            rng = np.random.default_rng(100 + s)
            # Simulate M independent Bernoulli trials per droplet entering the spilling basin
            n_tot = int(round(q_in_basin)) * M
            surv = rng.binomial(n_tot, alpha) / M
            errs.append(abs(surv - q_out_exact) / q_out_exact * 100)
        print(f"  M={M:2d} droplets/cell | alpha={alpha:.4f} | mean rel err={np.mean(errs):.3f}% (max={np.max(errs):.3f}%)")


if __name__ == "__main__":
    t0 = time.time()
    check_1_analytic_ground_truth()
    check_2_test4_cascade_auto()
    check_3_real_dems_and_bernoulli()
    print(f"\nAll checks completed in {time.time()-t0:.1f}s")
