"""Test 11: Phase 4 Death-Informed Sediment Infill & 'Hungry Waters' Evolution.

Pre-registered hypotheses & pass/fail criteria:
1. Analytic Paraboloid Bowl (201x201, A(h) = pi*R_in^2*(h/H_sp)):
   - Regime A (Terminal k=2.0, Q_in < k*A_spill): 'bed_horizontal' keeps h_eq = h_eq0 while
     z_bed < h_eq0, switches to rising dry playa at t_playa = V(h_eq0)/S_in, and reaches
     filled_plain at T_fill = V_spill/S_in within <1%, max|dh| < 0.25 vs closed form, and
     sediment mass closure < 1e-9. Meanwhile 'infinite_water' falsely predicts spilling at t=0.
   - Regime B (Spilling k=0.5, Q_in > k*A_spill): Brune residence-time trapping produces
     sediment-starved 'hungry water' outflow Qs_out(t) < S_in that rises monotonically toward S_in
     as V_rem -> 0, matching scipy.integrate.solve_ivp within < 1% max|dV|/V_spill and < 1e-9 closure.
2. test4 3-Bowl Cascade (k=1.0, cascading spilling lakes M12 -> B3):
   - Cascading Brune trapping releases strongly sediment-starved hungry water below B3
     (peak deficit > 50% early, relaxing toward < 15% as lakes infill), with closure < 1e-9.
3. Real/Eroded DEMs (fan_nv, ot_badlands, eroded_128): Median micro-pit fill lifetime T_fill
   is >100x shorter than the largest macro-basin lifetime, demonstrating natural noise self-healing.
"""
import os
import sys
import time
import numpy as np
from scipy.integrate import solve_ivp

_BENCH = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BENCH)
for _p in (_ROOT, _BENCH):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from droplet_hydrology.dem_loader import load_dem_suite  # noqa: E402
from droplet_hydrology.depression_tree import build_depression_tree  # noqa: E402
from droplet_hydrology.death_infill_solver import compute_hillslope_and_spill_links  # noqa: E402
from droplet_hydrology.sediment_infill import build_mask_av, solve_basin_water_eq, deposit_sediment_step, evolve_single_basin  # noqa: E402
from test3_eroded_terrain import make_droplet_eroded_terrain  # noqa: E402
from test4_bowl_cascade import make_cascade_terrain  # noqa: E402
from test9_death_informed_hydrology import make_analytic_catchment_bowl  # noqa: E402


def check_1_analytic_paraboloid_sediment():
    print("=== CHECK 1: ANALYTIC PARABOLOID BOWL (TERMINAL k=2.0 & SPILLING HUNGRY-WATER k=0.5) ===")
    z0, R_in, R_out, H_sp = make_analytic_catchment_bowl()
    tree = build_depression_tree(z0)
    root_id = max(tree["root_basins"], key=lambda rid: tree["nodes"][rid]["V_exact_spill"])
    mask = tree["pixel_node"] == root_id
    _, _, _, V0_sp = build_mask_av(z0, mask, H_sp)

    Q_in = float(np.pi * R_out ** 2)
    alpha_p = np.pi * (R_in ** 2) / H_sp
    S_in = 150.0
    C_BRUNE = 0.05
    DT = 0.5
    T_MAX = 150.0

    print("  --- Regime A: Terminal Basin (k=2.0, Q_in < k*A_spill) ---")
    K_TERM = 2.0
    h_eq0_true = Q_in / (K_TERM * alpha_p)
    t_fill_true = V0_sp / S_in
    for mode in ("bed_horizontal", "infinite_water"):
        res = evolve_single_basin(z0, mask, H_sp, Q_in, S_in, k=K_TERM, dt=DT, T_max=T_MAX, mode=mode, c_brune=C_BRUNE)
        ts = res["ts"]
        closure = abs(S_in * T_MAX - (res["tot_dep"] + res["tot_bypass"])) / (S_in * T_MAX)
        pl_idx = np.where(np.array(res["regimes"]) == "filled_plain")[0]
        t_full_num = float(ts[pl_idx[0]]) if pl_idx.size else np.nan
        if mode == "bed_horizontal":
            h_true = np.minimum(H_sp, np.maximum(h_eq0_true, np.sqrt(2.0 * S_in * ts / alpha_p)))
            max_dh = float(np.abs(res["h_eq"] - h_true).max())
            print(
                f"    [{mode:14s}] h0={res['h_eq'][0]:.3f} (true {h_eq0_true:.3f}) | "
                f"t_plain={t_full_num:.1f} (true {t_fill_true:.1f}, err={abs(t_full_num-t_fill_true)/t_fill_true*100:.2f}%) | "
                f"max|dh|={max_dh:.3f} | Qs_out(t=0,end)=({res['Qs_out'][0]:.1f}, {res['Qs_out'][-1]:.1f}) | "
                f"closure={closure:.2e}"
            )
        else:
            print(
                f"    [{mode:14s}] h0={res['h_eq'][0]:.3f} (false spill!) | t_plain={t_full_num:.1f} | "
                f"Qs_out(t=0,end)=({res['Qs_out'][0]:.1f}, {res['Qs_out'][-1]:.1f}) | closure={closure:.2e}"
            )

    print("  --- Regime B: Spilling Hungry-Water Basin (k=0.5, Q_in > k*A_spill) ---")
    K_SP = 0.5
    C_BRUNE_SP = 1.0  # Strong residence-time trapping (tau = V_rem / Q_in ~ 3.8 -> eta ~ 0.79)
    T_MAX_SP = 240.0

    def brune_ode(_t, y):
        v = max(y[0], 0.0)
        eta = 1.0 - 1.0 / (1.0 + C_BRUNE_SP * v / Q_in) if v > 0 else 0.0
        return [-eta * S_in]

    sol = solve_ivp(brune_ode, (0.0, T_MAX_SP), [V0_sp], method="RK45", rtol=1e-8, atol=1e-6, dense_output=True)
    res_sp = evolve_single_basin(z0, mask, H_sp, Q_in, S_in, k=K_SP, dt=DT, T_max=T_MAX_SP, mode="bed_horizontal", c_brune=C_BRUNE_SP)
    ts_sp = res_sp["ts"]
    v_ivp = np.array([float(sol.sol(t)[0]) for t in ts_sp])
    max_dv_pct = float(np.abs(res_sp["V_rem"] - v_ivp).max() / V0_sp * 100)
    closure_sp = abs(S_in * T_MAX_SP - (res_sp["tot_dep"] + res_sp["tot_bypass"])) / (S_in * T_MAX_SP)
    print(
        f"    [bed_horizontal] V0={V0_sp:.1f} -> V_end={res_sp['V_rem'][-1]:.1f} (ivp max|dV|={max_dv_pct:.3f}%) | "
        f"eta(t=0,end)=({res_sp['eta'][0]:.3f}, {res_sp['eta'][-1]:.3f}) | "
        f"Qs_out(t=0,end)=({res_sp['Qs_out'][0]:.1f}, {res_sp['Qs_out'][-1]:.1f}) / {S_in:.1f} | "
        f"closure={closure_sp:.2e}"
    )


def check_2_cascade_hungry_waters():
    print("\n=== CHECK 2: test4 3-BOWL CASCADE — CASCADING BRUNE HUNGRY-WATER DEFICIT (k=1.0) ===")
    z0, _, _ = make_cascade_terrain()
    tree = build_depression_tree(z0)
    routing = compute_hillslope_and_spill_links(z0, tree, seed=0)
    nodes = tree["nodes"]
    pnode = tree["pixel_node"]

    roots = sorted(tree["root_basins"], key=lambda r: nodes[r]["h_spill"])
    id_b3, id_m12 = roots[0], roots[1]
    leaves12 = nodes[id_m12]["children"]

    mask_12 = np.isin(pnode, [id_m12] + leaves12)
    mask_3 = pnode == id_b3
    h_sp12 = nodes[id_m12]["h_spill"]
    h_sp3 = nodes[id_b3]["h_spill"]

    Q12_in = float(sum(routing["A_local"][l] for l in leaves12))
    Q3_loc = float(routing["A_local"][id_b3])
    K = 1.0
    S12_in = 0.05 * Q12_in
    S3_loc = 0.05 * Q3_loc
    C_BRUNE = 1.0
    DT = 1.0
    T_MAX = 250.0
    n_steps = int(round(T_MAX / DT))

    z = z0.copy()
    tot_s_in = (S12_in + S3_loc) * T_MAX
    tot_dep = 0.0
    tot_out_s = 0.0
    deficits = []

    for i in range(n_steps):
        hs12, A12, _, V12_ex = build_mask_av(z, mask_12, h_sp12)
        h12, _, v12_rem, _, q12_out, reg12 = solve_basin_water_eq(hs12, A12, V12_ex, h_sp12, Q12_in, K)
        eta12 = 0.0 if reg12 == "filled_plain" else (1.0 if reg12 in ("dry", "eq_lake") else 1.0 - 1.0 / (1.0 + C_BRUNE * v12_rem / max(Q12_in, 1e-12)))
        qs12_out = (1.0 - eta12) * S12_in
        dep12 = deposit_sediment_step(z, mask_12, h12, h_sp12, eta12 * S12_in * DT, mode="bed_horizontal")
        qs12_pass = qs12_out + max(eta12 * S12_in * DT - dep12, 0.0) / DT

        q3_in = Q3_loc + q12_out
        s3_in = S3_loc + qs12_pass
        hs3, A3, _, V3_ex = build_mask_av(z, mask_3, h_sp3)
        h3, _, v3_rem, _, q3_out, reg3 = solve_basin_water_eq(hs3, A3, V3_ex, h_sp3, q3_in, K)
        eta3 = 0.0 if reg3 == "filled_plain" else (1.0 if reg3 in ("dry", "eq_lake") else 1.0 - 1.0 / (1.0 + C_BRUNE * v3_rem / max(q3_in, 1e-12)))
        qs3_out = (1.0 - eta3) * s3_in
        dep3 = deposit_sediment_step(z, mask_3, h3, h_sp3, eta3 * s3_in * DT, mode="bed_horizontal")
        qs3_pass = qs3_out + max(eta3 * s3_in * DT - dep3, 0.0) / DT

        s_tot_supply = S12_in + S3_loc
        deficits.append(max(s_tot_supply - qs3_pass, 0.0) / s_tot_supply)
        tot_dep += dep12 + dep3
        tot_out_s += qs3_pass * DT

    closure = abs(tot_s_in - (tot_dep + tot_out_s)) / tot_s_in
    print(f"  Hungry-water downstream deficit vs total catchment yield: t=0: {deficits[0]*100:.1f}% -> t=125: {deficits[n_steps//2]*100:.1f}% -> end: {deficits[-1]*100:.1f}%")
    print(f"  Total trapped={tot_dep:.1f}, passed={tot_out_s:.1f}, global sediment mass closure={closure:.2e}")


def check_3_real_and_eroded_lifetimes():
    print("\n=== CHECK 3: LAKE INFILL LIFETIMES T_fill = V_spill / S_in (MICRO-PITS vs MACRO-BASINS) ===")
    cases = [
        ("fan_nv", load_dem_suite()["fan_nv"]),
        ("ot_badlands", np.load(os.path.join(_BENCH, "_dem_cache", "ot_badlands_COP30.npy"))),
        ("eroded_128", make_droplet_eroded_terrain(N=128, n_droplets=150000, seed=42)),
    ]
    for name, z in cases:
        tree = build_depression_tree(z)
        routing = compute_hillslope_and_spill_links(z, tree, seed=0)
        nodes = tree["nodes"]
        A_loc = routing["A_local"]
        t_fills = []
        vols = []
        for rid in tree["root_basins"]:
            st = [rid]
            al = 0.0
            while st:
                c = st.pop()
                if nodes[c]["is_leaf"]:
                    al += A_loc[c]
                else:
                    st.extend(nodes[c]["children"])
            v = nodes[rid]["V_exact_spill"]
            s_in = 0.01 * max(al, 1.0)
            t_fills.append(v / s_in)
            vols.append(v)
        t_fills = np.asarray(t_fills)
        vols = np.asarray(vols)
        micro = vols <= 2.0
        med_micro = float(np.median(t_fills[micro])) if micro.any() else np.nan
        max_macro = float(t_fills.max())
        ratio = max_macro / max(med_micro, 1e-12)
        print(
            f"  [{name:11s}] roots={len(vols):4d} | micro(V<=2) n={micro.sum():4d} median T_fill={med_micro:6.2f} | "
            f"max macro T_fill={max_macro:8.1f} (V_max={vols.max():.1f}) | ratio macro/micro={ratio:.1f}x"
        )


if __name__ == "__main__":
    t0 = time.time()
    check_1_analytic_paraboloid_sediment()
    check_2_cascade_hungry_waters()
    check_3_real_and_eroded_lifetimes()
    print(f"\nCompleted in {time.time()-t0:.1f}s")
