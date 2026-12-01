"""Phase 4: Death-Informed Sediment Infill & 'Hungry Waters' Evolution Solver.

Models coupled lake equilibrium + sediment deposition from droplet deaths:
1. Terminal / dry basins (h_eq < h_spill): 100% trap efficiency (eta_trap = 1.0);
   sediment deposits inside the wetted zone z <= h_eq via:
   - Mode 'bed_horizontal': bottom-up flat lacustrine fill inside z <= h_eq
   - Mode 'wetted_uniform': uniform wetted-area / deltaic aggradation inside z <= h_eq
     (forces h_eq(t) to climb toward h_spill until terminal -> spilling transition!)
2. Spilling basins (h_eq >= h_spill): Brune residence-time trap efficiency
   eta_trap = 1 - 1 / (1 + c_brune * V_rem / Q_in), yielding sediment-starved
   'hungry water' outflow Q_s_out = (1 - eta_trap) * Q_s_in downstream.
"""
import numpy as np


def build_mask_av(z, mask, h_spill):
    """Extract sorted elevation breakpoints and exact (hs, A, V) inside mask up to h_spill.

    Clamps/caps hs cleanly at h_spill so V[-1] matches V_exact even when unique
    elevations lie within 1e-12 of h_spill.
    """
    vals = np.sort(z[mask].astype(np.float64))
    if vals.size == 0:
        return np.array([h_spill]), np.array([0.0]), np.array([0.0]), 0.0
    uz, counts = np.unique(vals, return_counts=True)
    cum = np.cumsum(counts).astype(np.float64)
    keep = uz <= h_spill + 1e-12
    if not keep.any():
        # Entire basin already filled >= h_spill
        return np.array([h_spill]), np.array([float(vals.size)]), np.array([0.0]), 0.0
    below = uz < h_spill
    hs = uz[below]
    A = cum[below]
    a_spill = float(cum[keep][-1])
    if hs.size == 0:
        hs = np.array([h_spill], dtype=np.float64)
        A = np.array([a_spill], dtype=np.float64)
    else:
        hs = np.append(hs, h_spill)
        A = np.append(A, a_spill)
    # Exact pixel-step integration: flooded pixel area is constant A[k] over [hs[k], hs[k+1]),
    # so V[-1] == V_exact identically at h_spill.
    V = np.concatenate([[0.0], np.cumsum(A[:-1] * np.diff(hs))])
    V_exact = float(np.maximum(h_spill - vals, 0.0).sum())
    return hs, A, V, V_exact


def solve_basin_water_eq(hs, A, V_exact, h_spill, Q_in, k, V=None):
    """Return (h_eq, A_eq, v_rem, Q_evap, Q_out, regime) for current basin geometry.

    Note: ``v_rem`` is the equilibrium lake water volume below ``h_eq`` (0.0 for dry or
    filled_plain, V(h_eq) for eq_lake, and V_exact below h_spill when spilling), whereas
    ``evolve_single_basin`` returns ``V_rem`` = total remaining basin accommodation
    volume below ``h_spill`` (``V_ex``).

    Solves ``h_eq = inf{h in [h_floor, h_spill] : k * A_step(h) >= Q_in}`` on the exact
    discrete pixel-step area curve ``A_step``, consistent with ``V'(h) = A_step(h)`` and
    ``V[-1] == V_exact`` at ``h_spill``.
    """
    a_fl, a_sp = float(A[0]), float(A[-1])
    h_fl = float(hs[0])
    if Q_in <= k * a_fl + 1e-12:
        h_eq = h_fl
        a_eq = a_fl
        v_rem = 0.0
        q_ev = Q_in
        q_out = 0.0
        reg = "dry" if h_fl < h_spill - 1e-9 else "filled_plain"
    elif Q_in <= k * a_sp + 1e-12 and hs.size > 1 and h_sp_gap(h_fl, h_spill):
        idx = int(np.searchsorted(k * A, Q_in, side="left"))
        h_eq = float(hs[min(idx, hs.size - 1)])
        a_eq = Q_in / max(k, 1e-15)
        if V is None:
            V = np.concatenate([[0.0], np.cumsum(A[:-1] * np.diff(hs))])
        v_rem = float(np.interp(h_eq, hs, V))
        q_ev = Q_in
        q_out = 0.0
        reg = "eq_lake"
    else:
        h_eq = h_spill
        a_eq = a_sp
        v_rem = V_exact
        q_ev = k * a_sp
        q_out = max(Q_in - q_ev, 0.0)
        reg = "filled_plain" if V_exact <= 1e-9 else "spilling"
    return h_eq, a_eq, v_rem, q_ev, q_out, reg


def h_sp_gap(h_fl, h_spill):
    return (h_spill - h_fl) > 1e-12


def deposit_sediment_step(z, mask, h_eq, h_spill, dV_sed, mode="wetted_uniform"):
    """Apply dV_sed deposition inside basin mask on 2D elevation array z in-place; return actual deposited V."""
    if dV_sed <= 0.0:
        return 0.0
    z_m = z[mask]
    max_cap = float(np.maximum(h_spill - z_m, 0.0).sum())
    if max_cap <= 1e-12:
        return 0.0
    dV = min(dV_sed, max_cap)

    if mode == "bed_horizontal":
        # Raise lowest pixels horizontally up to z_bed such that sum(clamp(z_bed - z_m, 0, h_spill - z_m)) == dV
        hs, _, V_tab, _ = build_mask_av(z, mask, h_spill)
        if hs.size <= 1 and max_cap <= 1e-12:
            return 0.0
        z_bed = float(np.interp(dV, V_tab, hs))
        z[mask] = np.maximum(z_m, np.minimum(z_bed, h_spill))
        return dV

    if mode == "wetted_uniform":
        # Deposit inside wetted lake zone z <= h_eq (expanding to z < h_spill only if needed near full fill)
        wet = z_m <= h_eq + 1e-9
        if not wet.any():
            wet = z_m < h_spill - 1e-12
        if not wet.any():
            return 0.0
        # Iteratively distribute dV without exceeding h_spill (exact conservation)
        rem = dV
        z_cur = z_m.copy()
        for _ in range(12):
            if rem <= 1e-12:
                break
            w_idx = np.flatnonzero((z_cur <= h_eq + 1e-9) & (z_cur < h_spill - 1e-12))
            if w_idx.size == 0:
                w_idx = np.flatnonzero(z_cur < h_spill - 1e-12)
            if w_idx.size == 0:
                break
            dh = rem / w_idx.size
            headroom = h_spill - z_cur[w_idx]
            add = np.minimum(dh, headroom)
            z_cur[w_idx] += add
            rem -= float(add.sum())
        z[mask] = z_cur
        return dV - rem

    if mode == "infinite_water":
        # Infinite water assumes h_eq == h_spill always: deposits uniformly across entire basin < h_spill
        rem = dV
        z_cur = z_m.copy()
        for _ in range(12):
            if rem <= 1e-12:
                break
            w_idx = np.flatnonzero(z_cur < h_spill - 1e-12)
            if w_idx.size == 0:
                break
            dh = rem / w_idx.size
            add = np.minimum(dh, h_spill - z_cur[w_idx])
            z_cur[w_idx] += add
            rem -= float(add.sum())
        z[mask] = z_cur
        return dV - rem

    raise ValueError(f"Unknown sediment mode: {mode}")


def evolve_single_basin(z0, mask, h_spill, Q_in, S_in, k, dt, T_max, mode="wetted_uniform", c_brune=0.05):
    """Evolve a single basin under constant water Q_in, sediment S_in, aridity k, tracking hungry water.

    Returns a dict whose ``V_rem`` array is the total remaining basin accommodation volume
    below ``h_spill`` (``V_ex`` from ``build_mask_av``), whereas ``solve_basin_water_eq``
    returns ``v_rem`` = lake water volume below ``h_eq`` (which equals ``V_ex`` when spilling).
    """
    z = z0.copy()
    n_steps = int(round(T_max / dt))
    ts = np.arange(n_steps) * dt
    h_eq_t = np.zeros(n_steps)
    V_rem_t = np.zeros(n_steps)
    eta_t = np.zeros(n_steps)
    Qs_out_t = np.zeros(n_steps)
    Q_out_t = np.zeros(n_steps)
    regimes = []
    tot_dep = 0.0
    tot_bypass = 0.0

    for i in range(n_steps):
        hs, A, V, V_ex = build_mask_av(z, mask, h_spill)
        if mode == "infinite_water":
            # Infinite-water baseline ignores aridity k and assumes full spilling lake at h_spill
            h_eq, a_eq, v_rem, q_ev, q_out, reg = h_spill, float(A[-1]), V_ex, 0.0, Q_in, ("filled_plain" if V_ex <= 1e-9 else "spilling")
        else:
            h_eq, a_eq, v_rem, q_ev, q_out, reg = solve_basin_water_eq(hs, A, V_ex, h_spill, Q_in, k, V=V)

        if reg in ("dry", "eq_lake"):
            eta = 1.0
        elif reg == "filled_plain":
            eta = 0.0
        else:
            # Brune residence-time trap efficiency
            tau = v_rem / max(Q_in, 1e-12)
            eta = 1.0 - 1.0 / (1.0 + c_brune * tau)

        ds_rate = eta * S_in
        qs_out = (1.0 - eta) * S_in

        h_eq_t[i] = h_eq
        V_rem_t[i] = V_ex
        eta_t[i] = eta
        Qs_out_t[i] = qs_out
        Q_out_t[i] = q_out
        regimes.append(reg)

        actual_dep = deposit_sediment_step(z, mask, h_eq, h_spill, ds_rate * dt, mode=mode)
        tot_dep += actual_dep
        # Any un-deposited excess if basin hit exact h_spill mid-step bypasses cleanly
        tot_bypass += qs_out * dt + max(ds_rate * dt - actual_dep, 0.0)

    return dict(
        ts=ts, h_eq=h_eq_t, V_rem=V_rem_t, eta=eta_t, Qs_out=Qs_out_t, Q_out=Q_out_t,
        regimes=regimes, tot_dep=tot_dep, tot_bypass=tot_bypass, z_end=z,
    )
