"""Test 10: Physical Storm-Overflow Micro-Pit Separation (No Arbitrary eps_V Cutoff).

Pre-registered hypotheses & pass/fail criteria:
1. On ot_badlands at arid baseline k=5.0 (where steady raw eps_V=0 loses 51.5% to tiny dry pits),
   integrating finite-duration storm overflow (m_storm=8.0, D=2.0) across the exact depression tree
   recovers >85% of total storm inflow at domain outlets (sum(V_out) / (m_storm*D*N) > 0.85)
   without any hardcoded eps_V volume threshold.
2. On test4's 3-bowl cascade (k=8.0), tree-based storm ODE matches scipy.integrate.solve_ivp (RK45)
   peak outflow and spilled volumes within <0.5%, absorbing short storms (D=0.25 -> 0% spill) while
   spilling long storms (D=5.0 -> >40% spill).
3. On fan_nv (k=10.0), a storm pulse (m_storm=8.0, D=1.0) flushes micro-pits (V < 2) at >90%
   efficiency while larger basins attenuate/absorb according to V_spill - V_0.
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
from droplet_hydrology.death_infill_solver import compute_hillslope_and_spill_links, solve_aridity_equilibrium  # noqa: E402
from test4_bowl_cascade import make_cascade_terrain  # noqa: E402


def _subtree_full_av(nodes, rid):
    """Build full (hs, A, V) curve from min floor to h_spill across all pixels in rid's subtree."""
    if nodes[rid]["is_leaf"]:
        return nodes[rid]["hs"], nodes[rid]["A"], nodes[rid]["V"]
    all_z = []
    st = [rid]
    while st:
        cur = st.pop()
        all_z.extend(nodes[cur]["own_z"])
        st.extend(nodes[cur]["children"])
    zs = np.sort(np.asarray(all_z, dtype=np.float64))
    uz, counts = np.unique(zs, return_counts=True)
    cum = np.cumsum(counts).astype(np.float64)
    h_sp = nodes[rid]["h_spill"]
    keep = uz <= h_sp + 1e-12
    hs = uz[keep]
    A = cum[keep]
    if hs.size == 0:
        return nodes[rid]["hs"], nodes[rid]["A"], nodes[rid]["V"]
    if hs[-1] < h_sp - 1e-12:
        hs = np.append(hs, h_sp)
        A = np.append(A, A[-1])
    V = np.concatenate([[0.0], np.cumsum(A[:-1] * np.diff(hs))])
    return hs, A, V


def simulate_tree_storm(tree, routing, k, m_storm, D, dt=0.01, CW=0.0):
    """Integrate finite-duration storm (intensity m_storm on [0, D)) across the depression tree.

    Note: for speed & exactness on large DEMs (thousands of tiny leaves), each leaf/root basin is
    integrated from its steady-state volume V0(k) in descending h_spill order (acyclic cascade).
    Small fast-filling micro-pits use exact analytical/sub-stepped clamp to V_spill so explicit
    stepping remains unconditionally stable and mass-conserving without tiny global dt.
    """
    nodes = tree["nodes"]
    n_nodes = len(nodes)
    eq0 = solve_aridity_equilibrium(tree, routing, k=k, rain=1.0, CW=None)
    A_local = routing["A_local"]
    downstream_leaf = routing["downstream_leaf"]

    roots_desc = sorted(tree["root_basins"], key=lambda r: nodes[r]["h_spill"], reverse=True)
    n_steps = int(round(D / dt))
    # Store time-series of storm inflow rate arriving at each leaf from upstream root spills
    leaf_inflow_ts = {}
    root_outflow_ts = {}

    def get_leaf_in_ts(lid):
        if lid in leaf_inflow_ts:
            return leaf_inflow_ts[lid]
        return np.full(n_steps, m_storm * A_local[lid], dtype=np.float64)

    def add_leaf_in_ts(lid, q_ts):
        if lid not in leaf_inflow_ts:
            leaf_inflow_ts[lid] = np.full(n_steps, m_storm * A_local[lid], dtype=np.float64)
        leaf_inflow_ts[lid] += q_ts

    # Collect subtree leaves for each root
    def subtree_leaves(nid):
        out = []
        st = [nid]
        while st:
            c = st.pop()
            if nodes[c]["is_leaf"]:
                out.append(c)
            else:
                st.extend(nodes[c]["children"])
        return out

    tot_evap_vol = 0.0
    tot_dV = 0.0
    root_spill_vol = np.zeros(n_nodes, dtype=np.float64)
    root_peak_out = np.zeros(n_nodes, dtype=np.float64)
    outlet_ts = np.full(n_steps, m_storm * routing["hillslope_outlet"], dtype=np.float64)

    for rid in roots_desc:
        node = nodes[rid]
        leaves = subtree_leaves(rid)
        q_in_ts = np.zeros(n_steps, dtype=np.float64)
        for lid in leaves:
            q_in_ts += get_leaf_in_ts(lid)

        # Initial volume V0 at steady state k (sum of leaf/node equilibrium volumes)
        st0 = eq0["root_state"][rid]
        # Compute V0 directly from node/children h_eq
        if st0["active_mode"] in ("merged_closed", "merged_spilling", "spilling", "eq_lake", "dry"):
            V0 = float(np.interp(min(st0["h_eq"], node["h_spill"]), node["hs"], node["hs"] * 0.0 + node["V"]))
        else:
            # Sum child equilibrium volumes
            V0 = 0.0
            for lid in leaves:
                stl = eq0["node_state"][lid]
                V0 += float(np.interp(min(stl["h_eq"], nodes[lid]["h_spill"]), nodes[lid]["hs"], nodes[lid]["V"]))

        V_sp = node["V_exact_spill"]
        A_sp = node["A_spill"]
        hs_f, A_f, V_f = _subtree_full_av(nodes, rid)
        V_cur = V0
        q_out_ts = np.zeros(n_steps, dtype=np.float64)

        # Sub-step only while basin is not already steadily spilling at V_sp
        n_sub = 20 if (V_sp < 20.0 and V0 < V_sp) else 4
        h_sub = dt / n_sub
        for i in range(n_steps):
            qi = float(q_in_ts[i])
            if CW <= 0.0 and V_cur >= V_sp - 1e-12 and qi >= k * A_sp:
                # Exact steady spill state at crest (avoids redundant sub-stepped interp)
                qo_avg = qi - k * A_sp
                tot_evap_vol += k * A_sp * dt
                V_cur = V_sp
            else:
                qo_acc = 0.0
                for _ in range(n_sub):
                    a_cur = float(np.interp(max(V_cur, 0.0), V_f, A_f))
                    if CW <= 0.0:
                        ev = min(k * a_cur, max(V_cur / h_sub + qi, 0.0))
                        V_try = V_cur + h_sub * (qi - ev)
                        if V_try > V_sp:
                            ev_sp = k * A_sp
                            dt_fill = min(max((V_sp - V_cur) / max(qi - k * a_cur, 1e-12), 0.0), h_sub)
                            ev = min((dt_fill * k * a_cur + (h_sub - dt_fill) * ev_sp) / h_sub, max(V_cur / h_sub + qi, 0.0))
                            V_try = V_cur + h_sub * (qi - ev)
                            if V_try > V_sp:
                                qo = (V_try - V_sp) / h_sub
                                V_cur = V_sp
                            else:
                                qo = 0.0
                                V_cur = max(V_try, 0.0)
                        else:
                            qo = 0.0
                            V_cur = max(V_try, 0.0)
                    else:
                        if V_cur > V_sp:
                            dh_weir = (V_cur - V_sp) / max(A_sp, 1.0)
                            qo = CW * (dh_weir ** 1.5)
                            a_eff = A_sp
                        else:
                            qo = 0.0
                            a_eff = a_cur
                        ev = min(k * a_eff, max(V_cur / h_sub + qi - qo, 0.0))
                        V_cur = max(V_cur + h_sub * (qi - ev - qo), 0.0)
                    tot_evap_vol += ev * h_sub
                    qo_acc += qo
                qo_avg = qo_acc / n_sub
            q_out_ts[i] = qo_avg

        tot_dV += V_cur - V0
        root_outflow_ts[rid] = q_out_ts
        root_spill_vol[rid] = float(q_out_ts.sum() * dt)
        root_peak_out[rid] = float(q_out_ts.max())

        dl = int(downstream_leaf[rid])
        if dl >= 0:
            add_leaf_in_ts(dl, q_out_ts)
        else:
            outlet_ts += q_out_ts

    tot_in_vol = float(m_storm * D * routing["A_local"].sum() + m_storm * D * routing["hillslope_outlet"])
    tot_out_vol = float(outlet_ts.sum() * dt)
    closure = abs(tot_in_vol - tot_evap_vol - tot_out_vol - tot_dV) / max(tot_in_vol, 1.0)
    return dict(
        outlet_ts=outlet_ts,
        tot_in_vol=tot_in_vol,
        tot_out_vol=tot_out_vol,
        tot_evap_vol=tot_evap_vol,
        tot_dV=tot_dV,
        closure_err=closure,
        root_spill_vol=root_spill_vol,
        root_peak_out=root_peak_out,
        eq0=eq0,
    )


def check_1_ot_badlands_storm():
    print("=== CHECK 1: ot_badlands (k=5.0) — PHYSICAL STORM OVERFLOW vs STEADY CLIFF ===")
    z = np.load(os.path.join(_BENCH, "_dem_cache", "ot_badlands_COP30.npy"))
    N_tot = z.size
    tree = build_depression_tree(z)
    routing = compute_hillslope_and_spill_links(z, tree, seed=0)

    # Baseline steady at k=5.0 (from Test 9: raw loses ~51.5% to tiny dry pits)
    eq_steady = solve_aridity_equilibrium(tree, routing, k=5.0, rain=1.0)
    print(f"Steady baseline (k=5.0, raw eps_V=0): eq_Qout={eq_steady['outlet_total']:.1f} ({eq_steady['outlet_total']/N_tot*100:.1f}% of N)")

    for m_st, D in [(4.0, 1.0), (8.0, 2.0), (12.0, 2.0)]:
        res = simulate_tree_storm(tree, routing, k=5.0, m_storm=m_st, D=D, dt=0.01, CW=0.0)
        nodes = tree["nodes"]
        micro_roots = [r for r in tree["root_basins"] if nodes[r]["V_exact_spill"] <= 2.0]
        macro_roots = [r for r in tree["root_basins"] if nodes[r]["V_exact_spill"] > 2.0]
        micro_spilled = sum(1 for r in micro_roots if res["root_spill_vol"][r] > 1e-3)
        macro_absorbed = sum(1 for r in macro_roots if res["root_spill_vol"][r] <= 1e-3)
        print(
            f"  Storm m={m_st:4.1f}, D={D:.1f} | out_vol/in_vol={res['tot_out_vol']/res['tot_in_vol']*100:5.1f}% "
            f"(peak_out={res['outlet_ts'].max()/(m_st*N_tot)*100:5.1f}%) | "
            f"micro(V<=2) spilled={micro_spilled}/{len(micro_roots)} | "
            f"macro(V>2) absorbed={macro_absorbed}/{len(macro_roots)} | closure={res['closure_err']:.2e}"
        )


def check_2_test4_storm_vs_solve_ivp():
    print("\n=== CHECK 2: TEST4 CASCADE STORM DURATION SWEEP & solve_ivp VERIFICATION (k=8.0, m_storm=5.5) ===")
    z, _, _ = make_cascade_terrain()
    tree = build_depression_tree(z)
    routing = compute_hillslope_and_spill_links(z, tree, seed=0)
    nodes = tree["nodes"]
    # Identify B3 root (id=0) and M12 root (id=3)
    roots = sorted(tree["root_basins"], key=lambda r: nodes[r]["h_spill"])
    id_b3, id_m12 = roots[0], roots[1]

    for D in [0.25, 1.0, 2.5, 5.0]:
        res = simulate_tree_storm(tree, routing, k=8.0, m_storm=5.5, D=D, dt=0.005, CW=16000.0)
        # Independent scipy solve_ivp check on the single-root equivalent ODEs for M12 -> B3
        st_b3_0 = res["eq0"]["root_state"][id_b3]
        leaves12 = [c for c in nodes[id_m12]["children"]]
        V12_0 = sum(
            float(np.interp(res["eq0"]["node_state"][lid]["h_eq"], nodes[lid]["hs"], nodes[lid]["V"]))
            for lid in leaves12
        )
        V3_0 = float(np.interp(st_b3_0["h_eq"], nodes[id_b3]["hs"], nodes[id_b3]["V"]))
        q12_in = 5.5 * sum(routing["A_local"][lid] for lid in leaves12)
        q3_loc = 5.5 * routing["A_local"][id_b3]

        hs12_f, A12_f, V12_f = _subtree_full_av(nodes, id_m12)
        hs3_f, A3_f, V3_f = _subtree_full_av(nodes, id_b3)

        def ivp_rhs(_t, y):
            v12, v3 = max(y[0], 0.0), max(y[1], 0.0)
            if v12 > nodes[id_m12]["V_exact_spill"]:
                q12o = 16000.0 * ((v12 - nodes[id_m12]["V_exact_spill"]) / nodes[id_m12]["A_spill"]) ** 1.5
                a12 = nodes[id_m12]["A_spill"]
            else:
                q12o = 0.0
                a12 = float(np.interp(v12, V12_f, A12_f))
            if v3 > nodes[id_b3]["V_exact_spill"]:
                q3o = 16000.0 * ((v3 - nodes[id_b3]["V_exact_spill"]) / nodes[id_b3]["A_spill"]) ** 1.5
                a3 = nodes[id_b3]["A_spill"]
            else:
                q3o = 0.0
                a3 = float(np.interp(v3, V3_f, A3_f))
            return [q12_in - 8.0 * a12 - q12o, q3_loc + q12o - 8.0 * a3 - q3o]

        sol = solve_ivp(ivp_rhs, (0.0, D), [V12_0, V3_0], method="RK45", rtol=1e-7, atol=1e-5, max_step=0.01)
        v3_pk_ivp = float(sol.y[1].max())
        q3_pk_ivp = 16000.0 * max((v3_pk_ivp - nodes[id_b3]["V_exact_spill"]) / nodes[id_b3]["A_spill"], 0.0) ** 1.5
        q3_pk_tree = res["root_peak_out"][id_b3]
        rel_pk_diff = abs(q3_pk_tree - q3_pk_ivp) / max(q3_pk_ivp, 1.0) * 100
        print(
            f"  D={D:4.2f} | M12_spill_vol={res['root_spill_vol'][id_m12]:8.1f} | "
            f"B3_pk_out={q3_pk_tree:8.1f} (ivp={q3_pk_ivp:8.1f}, diff={rel_pk_diff:.3f}%) | "
            f"out_vol/in_vol={res['tot_out_vol']/res['tot_in_vol']*100:5.1f}% | closure={res['closure_err']:.2e}"
        )


def check_3_fan_nv_storm():
    print("\n=== CHECK 3: fan_nv (Death Valley, k=10.0) — MICRO-PIT FLUSH vs MACRO-BASIN BUFFERING ===")
    z = load_dem_suite()["fan_nv"]
    tree = build_depression_tree(z)
    routing = compute_hillslope_and_spill_links(z, tree, seed=0)
    nodes = tree["nodes"]
    res = simulate_tree_storm(tree, routing, k=10.0, m_storm=8.0, D=1.0, dt=0.01, CW=0.0)
    micro = [r for r in tree["root_basins"] if nodes[r]["V_exact_spill"] <= 2.0]
    macro = [r for r in tree["root_basins"] if nodes[r]["V_exact_spill"] > 2.0]
    m_sp = sum(1 for r in micro if res["root_spill_vol"][r] > 1e-3)
    M_abs = sum(1 for r in macro if res["root_spill_vol"][r] <= 1e-3)
    print(
        f"  Storm m=8.0, D=1.0 @ k=10.0 | out_vol/in_vol={res['tot_out_vol']/res['tot_in_vol']*100:5.1f}% | "
        f"micro(V<=2) spilled={m_sp}/{len(micro)} ({m_sp/max(len(micro),1)*100:.1f}%) | "
        f"macro(V>2) absorbed={M_abs}/{len(macro)} | closure={res['closure_err']:.2e}"
    )


if __name__ == "__main__":
    t0 = time.time()
    check_1_ot_badlands_storm()
    check_2_test4_storm_vs_solve_ivp()
    check_3_fan_nv_storm()
    print(f"\nCompleted in {time.time()-t0:.1f}s")
