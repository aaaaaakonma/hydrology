"""Test 4: 3-Bowl Cascade + Saddle Merge/Un-merge Hydrological Test.

Pre-registered hypotheses & pass/fail criteria:
1. Depression hierarchy on the 261x261 DEM recovers B1, B2 merging at h_saddle=18.0+-0.2,
   M12 spilling at h_spill_12=24.0+-0.2, and downstream B3 spilling at h_spill_3=12.0+-0.2.
   Droplet catchment areas agree with D8 basins within <=1.5%, with 0 stalled/capped droplets.
2. Semi-implicit / RK45 solver agrees with analytical brentq steady states to <1e-3 across all
   regimes (including one-way B1->B2 saddle spill when B1 has larger catchment than B2).
3. Storm pulse drives: separate (B1,B2) -> one-way saddle spill B1->B2 -> merge M12 -> outer spill
   into B3 -> B3 spill to outlet -> post-storm un-merge back below h_saddle with:
   - Global mass closure error < 1e-6 of total inflow
   - Peak cascade attenuation: outlet_peak/total_inflow_peak < M12_out_peak/M12_in_peak
   - Independent scipy solve_ivp (RK45) agreement on peak levels within < 0.01.
"""
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

N = 261
CW_SADDLE = 16000.0
CW_OUTER = 16000.0
CW_B3 = 16000.0


def make_cascade_terrain():
    """Construct a 261x261 terrain with upper twin bowls (B1, B2) draining to lower bowl B3."""
    Y, X = np.mgrid[0:N, 0:N].astype(np.float64)

    # Asymmetric twin bowls inside upper basin:
    # B1 at (88, 76), floor z=8.0, wider catchment; B2 at (162, 76), floor z=10.0, narrower catchment.
    # Both reach z=18.0 at the internal saddle (130, 76).
    f1 = ((X - 88.0) / 42.0) ** 2 + ((Y - 76.0) / 38.0) ** 2
    f2 = ((X - 162.0) / 32.0) ** 2 + ((Y - 76.0) / 32.0) ** 2
    z1 = 8.0 + 10.0 * f1
    z2 = 10.0 + 8.0 * f2
    tau = 0.3
    m_min = np.minimum(z1, z2)
    z_twin = m_min - tau * np.log(np.exp(-(z1 - m_min) / tau) + np.exp(-(z2 - m_min) / tau))

    # Outer compound rim around upper region: ellipse centered at (126, 76), rx=88, ry=54
    ru = np.hypot((X - 126.0) / 88.0, (Y - 76.0) / 54.0)
    th_u = np.arctan2((Y - 76.0) / 54.0, (X - 126.0) / 88.0)
    # Lowest notch at south (+pi/2, toward B3) down to h_spill_12 = 24.0; rim crest = 36.0
    dth_u = (th_u - np.pi / 2.0 + np.pi) % (2 * np.pi) - np.pi
    z_rim_u = 36.0 - 12.0 * np.exp(-(dth_u / 0.18) ** 2)
    # Smooth south spillway notch inside upper rim so h_spill_12 ~ 24.0 without an inner hump
    w_rim = np.clip(ru, 0.0, 1.0) ** 4
    z_upper = (1.0 - w_rim) * z_twin + w_rim * z_rim_u
    # Along the south spillway corridor (x~126, y in [95, 130]), clamp below the 24.0 spill saddle
    # by taking a smooth min with a ramp peaking at 24.0 at y=130
    s_cor = np.clip((Y - 86.0) / (130.0 - 86.0), 0.0, 1.0)
    z_corridor = 16.5 + 7.5 * (s_cor ** 1.5) + 0.025 * (X - 126.0) ** 2
    in_cor = np.exp(-((X - 126.0) / 14.0) ** 2) * np.exp(-((Y - 118.0) / 22.0) ** 2)
    z_upper = (1.0 - 0.85 * in_cor) * z_upper + (0.85 * in_cor) * np.minimum(z_upper, z_corridor)
    z_u_out = z_rim_u - 0.35 * (ru - 1.0) * 54.0
    z_top = np.where(ru <= 1.0, z_upper, z_u_out)

    # Lower bowl B3 centered at (126, 198), radius R3=44, flat floor RF=7, z_floor=0
    r3 = np.hypot(X - 126.0, Y - 198.0)
    th3 = np.arctan2(Y - 198.0, X - 126.0)
    dth3 = (th3 - np.pi / 2.0 + np.pi) % (2 * np.pi) - np.pi
    z_rim_3 = 22.0 - 10.0 * np.exp(-(dth3 / 0.20) ** 2)  # south spill notch = 12.0
    dth3_inlet = (th3 + np.pi / 2.0 + np.pi) % (2 * np.pi) - np.pi
    z_rim_3 = z_rim_3 - 6.0 * np.exp(-(dth3_inlet / 0.28) ** 2)  # north inlet notch = 16.0
    s3 = np.clip((r3 - 7.0) / (44.0 - 7.0), 0.0, 1.0)
    z3_in = 0.0 + z_rim_3 * s3**2
    z3_out = z_rim_3 - 0.45 * (r3 - 44.0)
    z_bot = np.where(r3 <= 44.0, z3_in, z3_out)

    # Bridge upper rim (y=130, z=24.0) monotonically down to B3 north inlet (y=154, z=16.0)
    w_bot = 1.0 / (1.0 + np.exp(-(Y - 154.0) / 1.5))
    z_blend = (1.0 - w_bot) * z_top + w_bot * z_bot
    # Inside spillway channel y in [128, 158]: strictly downhill from 24.0 at y=130 to 16.0 at y=154
    t_chan = np.clip((Y - 130.0) / (154.0 - 130.0), 0.0, 1.0)
    z_chan = 24.0 - 8.0 * t_chan + 0.03 * (X - 126.0) ** 2
    in_chan = (Y >= 128.0) & (Y <= 156.0) & (np.abs(X - 126.0) <= 20.0)
    z_blend = np.where(in_chan, z_chan, z_blend)
    # Exterior southward ramp outside basins so all exterior droplets exit cleanly
    z_ramp = 20.0 - 0.35 * (Y - 130.0) - 0.08 * np.abs(X - 126.0)
    in_upper = ru <= 1.02
    in_lower = r3 <= 44.5
    z = np.where(in_upper | in_lower | in_chan, z_blend, np.minimum(z_blend, z_ramp))
    return z, X, Y


def extract_basins_and_curves(z):
    """Discover B1, B2, M12, B3 basins, saddle/spill heights, and A(h), V(h) directly from DEM."""
    b1_r, b1_c = np.unravel_index(np.argmin(z[45:115, 50:125]), (70, 75))
    b1_r, b1_c = b1_r + 45, b1_c + 50
    b2_r, b2_c = np.unravel_index(np.argmin(z[45:115, 130:205]), (70, 75))
    b2_r, b2_c = b2_r + 45, b2_c + 130
    b3_r, b3_c = np.unravel_index(np.argmin(z[175:225, 95:160]), (50, 65))
    b3_r, b3_c = b3_r + 175, b3_c + 95

    # Flood-fill sweep to detect exact h_saddle (where B1 and B2 components first merge)
    # and outer spill levels (where component first touches domain border or escapes into lower basin)
    # Specifically, track components of (z <= h)
    edge = np.zeros_like(z, dtype=bool)
    edge[0] = edge[-1] = edge[:, 0] = edge[:, -1] = True

    hs_scan = np.arange(0.0, 30.001, 0.05)
    h_saddle = None
    h_spill_12 = None
    h_spill_3 = None

    for h in hs_scan:
        lab, _ = ndi.label(z <= h + 1e-9, structure=np.ones((3, 3), int))
        l1, l2, l3 = lab[b1_r, b1_c], lab[b2_r, b2_c], lab[b3_r, b3_c]
        if h_saddle is None and l1 > 0 and l1 == l2:
            h_saddle = float(h)
        if h_spill_12 is None and l1 > 0 and (l1 == l3 or np.any((lab == l1) & edge)):
            h_spill_12 = float(h)
        if h_spill_3 is None and l3 > 0 and np.any((lab == l3) & edge):
            h_spill_3 = float(h)

    # Extract area-elevation A(h) and volume V(h) for each basin strictly inside its closed mask
    # For B1 and B2 below h_saddle: connected components at h < h_saddle
    # For M12 above h_saddle: connected component containing b1 & b2, capped by the M12 spill mask (z <= h_spill_12 at spill, extended by watershed above spill)
    lab_sad, _ = ndi.label(z <= h_saddle - 0.05, structure=np.ones((3, 3), int))
    lab_sp12, _ = ndi.label(z <= h_spill_12 - 0.05, structure=np.ones((3, 3), int))
    lab_sp3, _ = ndi.label(z <= h_spill_3 - 0.05, structure=np.ones((3, 3), int))

    mask_m12_base = lab_sp12 == lab_sp12[b1_r, b1_c]
    mask_b3_base = lab_sp3 == lab_sp3[b3_r, b3_c]
    # Extend masks slightly outward by 6 cells using dilation so weir head above spill has smooth A(h), V(h)
    mask_m12 = ndi.binary_dilation(mask_m12_base, iterations=6) & (np.mgrid[0:N, 0:N][0] < 135)
    mask_b3 = ndi.binary_dilation(mask_b3_base, iterations=6) & (np.mgrid[0:N, 0:N][0] > 148)

    # Build monotonic A(h), V(h) tables
    def build_av(h_min, h_max, seed_rc, domain_mask, dh=0.05):
        hs = np.arange(h_min, h_max + 1e-9, dh)
        A = np.zeros_like(hs)
        sr, sc = seed_rc
        for i, h in enumerate(hs):
            m = (z <= h + 1e-9) & domain_mask
            if not m[sr, sc]:
                continue
            lab, _ = ndi.label(m)
            A[i] = (lab == lab[sr, sc]).sum()
        # Ensure strictly non-decreasing (floor at 1 pixel minimum at h_min)
        A = np.maximum.accumulate(A)
        V = np.concatenate([[0.0], np.cumsum(0.5 * (A[1:] + A[:-1]) * np.diff(hs))])
        return hs, A, V

    # For B1 & B2 up to h_saddle (plus headroom above saddle for un-merged saddle spill):
    # Partition M12 into B1-side (c < sad_col) and B2-side (c >= sad_col) using the saddle ridge!
    # Find saddle x between b1_c and b2_c
    sad_row = (b1_r + b2_r) // 2
    sad_col = b1_c + int(np.argmax(z[sad_row, b1_c : b2_c + 1]))
    mask_b1_only = mask_m12 & (np.mgrid[0:N, 0:N][1] < sad_col)
    mask_b2_only = mask_m12 & (np.mgrid[0:N, 0:N][1] >= sad_col)

    hs1, A1, V1 = build_av(z[b1_r, b1_c], h_spill_12 + 4.0, (b1_r, b1_c), mask_b1_only)
    hs2, A2, V2 = build_av(z[b2_r, b2_c], h_spill_12 + 4.0, (b2_r, b2_c), mask_b2_only)
    # Merged M12 starts at h_saddle: V_12(h) = V1_sat + V2_sat + integral from h_saddle of A_12(h)
    V1_sat = float(np.interp(h_saddle, hs1, V1))
    V2_sat = float(np.interp(h_saddle, hs2, V2))
    A1_sat = float(np.interp(h_saddle, hs1, A1))
    A2_sat = float(np.interp(h_saddle, hs2, A2))

    hs12 = np.arange(h_saddle, h_spill_12 + 8.001, 0.05)
    A12 = np.zeros_like(hs12)
    for i, h in enumerate(hs12):
        m = (z <= h + 1e-9) & mask_m12
        lab, _ = ndi.label(m)
        A12[i] = (lab == lab[b1_r, b1_c]).sum()
    A12 = np.maximum.accumulate(A12)
    V12 = V1_sat + V2_sat + np.concatenate([[0.0], np.cumsum(0.5 * (A12[1:] + A12[:-1]) * np.diff(hs12))])

    hs3, A3, V3 = build_av(z[b3_r, b3_c], h_spill_3 + 8.0, (b3_r, b3_c), mask_b3)

    return dict(
        b1=(b1_r, b1_c, z[b1_r, b1_c]),
        b2=(b2_r, b2_c, z[b2_r, b2_c]),
        b3=(b3_r, b3_c, z[b3_r, b3_c]),
        h_saddle=h_saddle,
        h_spill_12=h_spill_12,
        h_spill_3=h_spill_3,
        hs1=hs1, A1=A1, V1=V1, V1_sat=V1_sat, A1_sat=A1_sat,
        hs2=hs2, A2=A2, V2=V2, V2_sat=V2_sat, A2_sat=A2_sat,
        hs12=hs12, A12=A12, V12=V12,
        hs3=hs3, A3=A3, V3=V3,
        mask_b1_sad=lab_sad == lab_sad[b1_r, b1_c],
        mask_b2_sad=lab_sad == lab_sad[b2_r, b2_c],
        mask_b3_sp=mask_b3_base,
        mask_m12_sp=mask_m12_base,
    )


def compute_droplet_catchments(z, info, step=0.25, maxsteps=4000, seed=0):
    """Trace stratified droplets with plain bilin(grad) to partition catchment areas into B1, B2, B3, and exterior."""
    H, W = z.shape
    gy, gx = np.gradient(z)

    def bil(F, x, y):
        x0 = np.clip(np.floor(x).astype(int), 0, W - 2)
        y0 = np.clip(np.floor(y).astype(int), 0, H - 2)
        fx, fy = x - x0, y - y0
        return (
            F[y0, x0] * (1 - fx) * (1 - fy)
            + F[y0, x0 + 1] * fx * (1 - fy)
            + F[y0 + 1, x0] * (1 - fx) * fy
            + F[y0 + 1, x0 + 1] * fx * fy
        )

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    px = np.clip((xx + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    py = np.clip((yy + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
    ids = np.arange(px.size)
    fate = np.zeros(px.size, np.int8)  # 1=B1, 2=B2, 3=B3, 4=exit, 5=cap/stall

    m1, m2, m3 = info["mask_b1_sad"], info["mask_b2_sad"], info["mask_b3_sp"]
    for _ in range(maxsteps):
        if ids.size == 0:
            break
        ri = np.clip(np.rint(py).astype(int), 0, H - 1)
        ci = np.clip(np.rint(px).astype(int), 0, W - 1)
        in1 = m1[ri, ci]
        in2 = m2[ri, ci]
        in3 = m3[ri, ci]
        out = (px <= 0.5) | (px >= W - 1.5) | (py <= 0.5) | (py >= H - 1.5)
        done = in1 | in2 | in3 | out
        fate[ids[in1]] = 1
        fate[ids[in2 & ~in1]] = 2
        fate[ids[in3 & ~in1 & ~in2]] = 3
        fate[ids[out & ~in1 & ~in2 & ~in3]] = 4
        k = ~done
        ids, px, py = ids[k], px[k], py[k]
        if ids.size == 0:
            break
        a = bil(gx, px, py)
        b = bil(gy, px, py)
        m = np.hypot(a, b)
        st = m < 1e-12
        if st.any():
            fate[ids[st]] = 5
            k2 = ~st
            ids, px, py, a, b, m = ids[k2], px[k2], py[k2], a[k2], b[k2], m[k2]
        px -= step * a / m
        py -= step * b / m
    fate[ids] = 5

    # Also compute D8 catchment counts into the same sink masks for comparison
    # (Any cell whose D8 path enters m1, m2, m3 before border)
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    best = np.full((H, W), -1)
    bs = np.zeros((H, W))
    for k, (dr, dc) in enumerate(nb):
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        s = (z - sh) / np.hypot(dr, dc)
        mk = s > bs
        bs[mk] = s[mk]
        best[mk] = k
    idx = np.arange(H * W).reshape(H, W)
    dr_ = np.array([n[0] for n in nb] + [0])
    dc_ = np.array([n[1] for n in nb] + [0])
    tr = np.clip(np.arange(H)[:, None] + dr_[best], 0, H - 1)
    tc = np.clip(np.arange(W)[None, :] + dc_[best], 0, W - 1)
    edge = np.zeros((H, W), bool)
    edge[0] = edge[-1] = True
    edge[:, 0] = edge[:, -1] = True
    sink = m1 | m2 | m3 | edge | (best < 0)
    nxt = np.where(sink, idx, tr * W + tc).ravel()
    for _ in range(20):
        nxt = nxt[nxt]
    end_rc = nxt.reshape(H, W)
    er, ec = end_rc // W, end_rc % W
    d8_counts = (int(m1[er, ec].sum()), int(m2[er, ec].sum()), int(m3[er, ec].sum()))
    drop_counts = (int((fate == 1).sum()), int((fate == 2).sum()), int((fate == 3).sum()))
    return drop_counts, d8_counts, int((fate == 5).sum())


def make_cascade_rhs(info, A_catch, k, rain_fn):
    """Exact depression-hierarchy state evaluator for (V1, V2, V3) with saddle merge/un-merge."""
    Ac1, Ac2, Ac3 = A_catch
    V1_sat, V2_sat = info["V1_sat"], info["V2_sat"]
    V_merge_thresh = V1_sat + V2_sat
    hs1, A1, V1t = info["hs1"], info["A1"], info["V1"]
    hs2, A2, V2t = info["hs2"], info["A2"], info["V2"]
    hs12, A12, V12t = info["hs12"], info["A12"], info["V12"]
    hs3, A3, V3t = info["hs3"], info["A3"], info["V3"]
    h_sad = info["h_saddle"]
    h_sp12 = info["h_spill_12"]
    h_sp3 = info["h_spill_3"]

    def state_rates(t, V1, V2, V3):
        r_m = rain_fn(t)
        q_in1 = r_m * Ac1
        q_in2 = r_m * Ac2
        q_in3_local = r_m * Ac3

        # Determine upper topology: merged if BOTH >= V_sat, else separate (possible one-way saddle spill)
        merged = (V1 >= V1_sat - 1e-9) and (V2 >= V2_sat - 1e-9)
        if merged:
            V12 = V1 + V2
            h12 = float(np.interp(V12, V12t, hs12))
            a12 = float(np.interp(h12, hs12, A12))
            ev12 = k * a12 if V12 > 0 else 0.0
            q_out12 = CW_OUTER * max(h12 - h_sp12, 0.0) ** 1.5
            dV12 = q_in1 + q_in2 - ev12 - q_out12
            # Split dV12 proportionally to sub-basin surface areas so V1/V2 stay synchronized on merge curve
            f1 = info["A1_sat"] / (info["A1_sat"] + info["A2_sat"])
            dV1 = f1 * dV12
            dV2 = (1.0 - f1) * dV12
            h1 = h2 = h12
            ev1 = ev12 * f1
            ev2 = ev12 * (1.0 - f1)
            q_sad = 0.0
        else:
            h1 = float(np.interp(max(V1, 0.0), V1t, hs1))
            h2 = float(np.interp(max(V2, 0.0), V2t, hs2))
            a1 = float(np.interp(h1, hs1, A1))
            a2 = float(np.interp(h2, hs2, A2))
            ev1 = k * a1 if V1 > 1e-12 else min(k * a1, q_in1)
            ev2 = k * a2 if V2 > 1e-12 else min(k * a2, q_in2)
            q1to2 = CW_SADDLE * max(h1 - h_sad, 0.0) ** 1.5 if V2 < V2_sat else 0.0
            q2to1 = CW_SADDLE * max(h2 - h_sad, 0.0) ** 1.5 if V1 < V1_sat else 0.0
            q_sad = q1to2 - q2to1
            # Note: while un-merged, outer spill can't happen because h_sad < h_sp12
            q_out12 = 0.0
            dV1 = q_in1 - ev1 - q1to2 + q2to1
            dV2 = q_in2 - ev2 - q2to1 + q1to2

        h3 = float(np.interp(max(V3, 0.0), V3t, hs3))
        a3 = float(np.interp(h3, hs3, A3))
        ev3 = k * a3 if V3 > 1e-12 else min(k * a3, q_in3_local + q_out12)
        q_out3 = CW_B3 * max(h3 - h_sp3, 0.0) ** 1.5
        dV3 = q_in3_local + q_out12 - ev3 - q_out3

        return (dV1, dV2, dV3), (h1, h2, h3, merged, q_sad, q_out12, q_out3, ev1 + ev2 + ev3)

    return state_rates


def simulate_cascade(info, A_catch, k, T, dt=0.005, rain_fn=lambda t: 1.0, V0=(0.0, 0.0, 0.0)):
    """RK2 (midpoint) / semi-implicit volume-clamped integrator with exact merge/un-merge synchronization."""
    V1_sat, V2_sat = info["V1_sat"], info["V2_sat"]
    A1_sat, A2_sat = info["A1_sat"], info["A2_sat"]
    state_rates = make_cascade_rhs(info, A_catch, k, rain_fn)

    n = int(round(T / dt))
    ts = np.arange(n) * dt
    H1 = np.zeros(n)
    H2 = np.zeros(n)
    H3 = np.zeros(n)
    M_flag = np.zeros(n, dtype=bool)
    Qsad = np.zeros(n)
    Q12 = np.zeros(n)
    Q3 = np.zeros(n)
    Qin_tot = np.zeros(n)
    Ev_tot = np.zeros(n)

    V1, V2, V3 = float(V0[0]), float(V0[1]), float(V0[2])
    Ac_tot = sum(A_catch)
    was_merged = (V1 >= V1_sat - 1e-9) and (V2 >= V2_sat - 1e-9)

    for i in range(n):
        t = ts[i]
        (d1, d2, d3), (h1, h2, h3, merged, qs, q12, q3, ev) = state_rates(t, V1, V2, V3)
        H1[i], H2[i], H3[i] = h1, h2, h3
        M_flag[i] = merged
        Qsad[i], Q12[i], Q3[i] = qs, q12, q3
        Qin_tot[i] = rain_fn(t) * Ac_tot

        # Sub-step when near dry floor (prevents explicit RK2 stiffness at high aridity k)
        n_sub = 20 if min(V1, V2, V3) < 200.0 else 1
        h_sub = dt / n_sub
        ev_acc = 0.0
        q12_acc = 0.0
        q3_acc = 0.0
        for s_i in range(n_sub):
            ts_sub = t + s_i * h_sub
            (sd1, sd2, sd3), _ = state_rates(ts_sub, V1, V2, V3)
            V1m = max(V1 + 0.5 * h_sub * sd1, 0.0)
            V2m = max(V2 + 0.5 * h_sub * sd2, 0.0)
            V3m = max(V3 + 0.5 * h_sub * sd3, 0.0)
            (d1m, d2m, d3m), (_, _, _, _, _, q12m, q3m, evm) = state_rates(ts_sub + 0.5 * h_sub, V1m, V2m, V3m)

            V1_new = V1 + h_sub * d1m
            V2_new = V2 + h_sub * d2m
            V3_new = V3 + h_sub * d3m
            if V1_new < 0:
                evm += V1_new / h_sub
                V1_new = 0.0
            if V2_new < 0:
                evm += V2_new / h_sub
                V2_new = 0.0
            if V3_new < 0:
                evm += V3_new / h_sub
                V3_new = 0.0
            ev_acc += evm
            q12_acc += q12m
            q3_acc += q3m

            now_merged = (V1_new >= V1_sat) and (V2_new >= V2_sat)
            if not was_merged and now_merged:
                exc = (V1_new - V1_sat) + (V2_new - V2_sat)
                f1 = A1_sat / (A1_sat + A2_sat)
                V1_new = V1_sat + f1 * exc
                V2_new = V2_sat + (1.0 - f1) * exc
            elif was_merged:
                V12_tot = V1_new + V2_new
                if V12_tot < V1_sat + V2_sat:
                    def_v = (V1_sat + V2_sat) - V12_tot
                    f1 = A1_sat / (A1_sat + A2_sat)
                    V1_new = max(V1_sat - f1 * def_v, 0.0)
                    V2_new = max(V2_sat - (1.0 - f1) * def_v, 0.0)
                    now_merged = False
                else:
                    exc = V12_tot - (V1_sat + V2_sat)
                    f1 = A1_sat / (A1_sat + A2_sat)
                    V1_new = V1_sat + f1 * exc
                    V2_new = V2_sat + (1.0 - f1) * exc
                    now_merged = True
            was_merged = now_merged
            V1, V2, V3 = V1_new, V2_new, V3_new

        Ev_tot[i] = ev_acc / n_sub
        Q12[i] = q12_acc / n_sub
        Q3[i] = q3_acc / n_sub

    return dict(
        ts=ts, H1=H1, H2=H2, H3=H3, merged=M_flag, Qsad=Qsad, Q12=Q12, Q3=Q3,
        Qin=Qin_tot, Ev=Ev_tot, V_end=(V1, V2, V3),
    )


def predict_steady(info, A_catch, k):
    """Exact steady-state equilibrium levels (h1, h2, h3) using brentq on the hierarchy."""
    Ac1, Ac2, Ac3 = A_catch
    h_sad, h_sp12, h_sp3 = info["h_saddle"], info["h_spill_12"], info["h_spill_3"]
    hs1, A1 = info["hs1"], info["A1"]
    hs2, A2 = info["hs2"], info["A2"]
    hs12, A12 = info["hs12"], info["A12"]
    hs3, A3 = info["hs3"], info["A3"]

    # Check if merged M12 equilibrium holds (Ac1 + Ac2 >= k * A12(h_sad))
    A1_at_sad = float(np.interp(h_sad, hs1, A1))
    A2_at_sad = float(np.interp(h_sad, hs2, A2))
    if Ac1 + Ac2 >= k * float(A12[0]):
        f12 = lambda h: CW_OUTER * max(h - h_sp12, 0.0) ** 1.5 + k * np.interp(h, hs12, A12) - (Ac1 + Ac2)
        h12 = float(brentq(f12, h_sad, hs12[-1]))
        h1 = h2 = h12
        q12_out = CW_OUTER * max(h12 - h_sp12, 0.0) ** 1.5
    elif Ac1 + Ac2 >= k * (A1_at_sad + A2_at_sad):
        # Borderline saddle equilibrium (between A1+A2 and A12[0])
        h1 = h2 = h_sad
        q12_out = 0.0
    else:
        q12_out = 0.0
        if Ac1 > k * A1_at_sad:
            # B1 spills over saddle into B2
            h1 = float(brentq(lambda h: CW_SADDLE * max(h - h_sad, 0.0) ** 1.5 + k * np.interp(h, hs1, A1) - Ac1, h_sad, hs1[-1]))
            q1to2 = CW_SADDLE * max(h1 - h_sad, 0.0) ** 1.5
            in2 = Ac2 + q1to2
            h2 = float(hs2[0]) if in2 <= k * A2[0] else float(brentq(lambda h: k * np.interp(h, hs2, A2) - in2, hs2[0], h_sad))
        elif Ac2 > k * A2_at_sad:
            # B2 spills over saddle into B1
            h2 = float(brentq(lambda h: CW_SADDLE * max(h - h_sad, 0.0) ** 1.5 + k * np.interp(h, hs2, A2) - Ac2, h_sad, hs2[-1]))
            q2to1 = CW_SADDLE * max(h2 - h_sad, 0.0) ** 1.5
            in1 = Ac1 + q2to1
            h1 = float(hs1[0]) if in1 <= k * A1[0] else float(brentq(lambda h: k * np.interp(h, hs1, A1) - in1, hs1[0], h_sad))
        else:
            h1 = float(hs1[0]) if Ac1 <= k * A1[0] else float(brentq(lambda h: k * np.interp(h, hs1, A1) - Ac1, hs1[0], h_sad))
            h2 = float(hs2[0]) if Ac2 <= k * A2[0] else float(brentq(lambda h: k * np.interp(h, hs2, A2) - Ac2, hs2[0], h_sad))

    in3 = Ac3 + q12_out
    if in3 <= k * A3[0]:
        h3 = float(hs3[0])
    else:
        h3 = float(brentq(lambda h: CW_B3 * max(h - h_sp3, 0.0) ** 1.5 + k * np.interp(h, hs3, A3) - in3, hs3[0], hs3[-1]))
    return h1, h2, h3, q12_out


if __name__ == "__main__":
    t0 = time.time()
    z, X, Y = make_cascade_terrain()
    info = extract_basins_and_curves(z)
    print(f"Basin bottoms: B1={info['b1']}  B2={info['b2']}  B3={info['b3']}")
    print(f"Detected thresholds: h_saddle={info['h_saddle']:.2f}, h_spill_12={info['h_spill_12']:.2f}, h_spill_3={info['h_spill_3']:.2f}")
    print(f"Saddle volumes: V1_sat={info['V1_sat']:.0f}, V2_sat={info['V2_sat']:.0f}")

    drop_c, d8_c, n_stalled = compute_droplet_catchments(z, info)
    diffs = [abs(d - g) / max(g, 1) * 100 for d, g in zip(drop_c, d8_c)]
    print(f"Catchment droplets vs D8: B1={drop_c[0]} vs {d8_c[0]} ({diffs[0]:.2f}%), "
          f"B2={drop_c[1]} vs {d8_c[1]} ({diffs[1]:.2f}%), B3={drop_c[2]} vs {d8_c[2]} ({diffs[2]:.2f}%), stalled={n_stalled}")

    A_catch = drop_c  # Use droplet-measured catchment areas in the cascade ODE

    print("\n=== SCENARIO A: STEADY-STATE ARIDITY SWEEP (brentq vs RK2 ODE at T=300) ===")
    print("  k    | pred (h1, h2, h3)        | ODE  (h1, h2, h3)        | max|dh|  | regime")
    for k in [0.5, 1.5, 3.0, 5.5, 8.0, 15.0, 30.0]:
        hp1, hp2, hp3, _ = predict_steady(info, A_catch, k)
        out = simulate_cascade(info, A_catch, k=k, T=300.0, dt=0.01)
        ho1, ho2, ho3 = out["H1"][-1], out["H2"][-1], out["H3"][-1]
        err = max(abs(hp1 - ho1), abs(hp2 - ho2), abs(hp3 - ho3))
        if out["merged"][-1]:
            reg = "merged+spilling" if ho1 > info["h_spill_12"] else "merged_closed"
        elif abs(out["Qsad"][-1]) > 1.0:
            reg = "B1->B2_saddle_spill" if out["Qsad"][-1] > 0 else "B2->B1_saddle_spill"
        else:
            reg = "separate"
        print(f" {k:4.1f}  | ({hp1:6.2f}, {hp2:6.2f}, {hp3:6.2f}) | ({ho1:6.2f}, {ho2:6.2f}, {ho3:6.2f}) | {err:.2e} | {reg}")

    print("\n=== SCENARIO B: STORM PULSE (separate -> B1->B2 spill -> merge M12 -> B3 spill -> un-merge) ===")
    K_STORM = 8.0
    # Start at steady state for k=8.0 (separate sub-lakes below saddle)
    h1_0, h2_0, h3_0, _ = predict_steady(info, A_catch, K_STORM)
    V0 = (
        float(np.interp(h1_0, info["hs1"], info["V1"])),
        float(np.interp(h2_0, info["hs2"], info["V2"])),
        float(np.interp(h3_0, info["hs3"], info["V3"])),
    )
    T0, T1, MULT, T_END, DT = 10.0, 35.0, 5.5, 160.0, 0.005
    rain_fn = lambda t: MULT if T0 <= t < T1 else 1.0
    sim_out = simulate_cascade(info, A_catch, k=K_STORM, T=T_END, dt=DT, rain_fn=rain_fn, V0=V0)
    ts = sim_out["ts"]

    # Mass balance check
    m_in = sim_out["Qin"].sum() * DT
    m_ev = sim_out["Ev"].sum() * DT
    m_out = sim_out["Q3"].sum() * DT
    dV_tot = sum(sim_out["V_end"]) - sum(V0)
    closure_rel = abs(m_in - m_ev - m_out - dV_tot) / m_in
    print(f"Initial eq (k={K_STORM}): h1={h1_0:.3f}, h2={h2_0:.3f}, h3={h3_0:.3f} (saddle={info['h_saddle']:.2f}, sp12={info['h_spill_12']:.2f}, sp3={info['h_spill_3']:.2f})")
    print(f"Mass closure: in={m_in:.3e}, evap={m_ev:.3e}, out={m_out:.3e}, dV={dV_tot:.3e}, rel_err={closure_rel:.2e}")

    # Events timeline
    sad_on = np.where(np.abs(sim_out["Qsad"]) > 1.0)[0]
    mrg_on = np.where(sim_out["merged"])[0]
    sp12_on = np.where(sim_out["Q12"] > 1.0)[0]
    sp3_on = np.where(sim_out["Q3"] > 1.0)[0]
    if sad_on.size:
        sad_dir = "B1->B2" if sim_out["Qsad"][sad_on[0]] > 0 else "B2->B1"
        print(f"Timeline: {sad_dir} saddle spill [{ts[sad_on[0]]:.2f}, {ts[sad_on[-1]]:.2f}]")
    else:
        print("Timeline: no pre-merge saddle spill")
    print(f"          Merged M12          [{ts[mrg_on[0]]:.2f}, {ts[mrg_on[-1]]:.2f}]" if mrg_on.size else "          No merge")
    print(f"          M12 outer spill     [{ts[sp12_on[0]]:.2f}, {ts[sp12_on[-1]]:.2f}]" if sp12_on.size else "          No M12 spill")
    print(f"          B3 outlet spill     [{ts[sp3_on[0]]:.2f}, {ts[sp3_on[-1]]:.2f}]" if sp3_on.size else "          No B3 spill")
    # Check continuity across un-merge transition
    if mrg_on.size and mrg_on[-1] + 1 < ts.size:
        idx_un = mrg_on[-1] + 1
        dh_un = max(abs(sim_out["H1"][idx_un] - sim_out["H1"][idx_un - 1]), abs(sim_out["H2"][idx_un] - sim_out["H2"][idx_un - 1]))
        print(f"          Un-merge jump |dh|={dh_un:.5f} at t={ts[idx_un]:.3f}")

    # Attenuation comparison
    in_12_pk = MULT * (A_catch[0] + A_catch[1])
    in_tot_pk = MULT * sum(A_catch)
    r_12 = sim_out["Q12"].max() / in_12_pk
    r_3 = sim_out["Q3"].max() / in_tot_pk
    print(f"Attenuation: M12_out/M12_in = {r_12:.3f} | B3_out/total_in = {r_3:.3f} (peaks: H12={sim_out['H1'].max():.3f}, H3={sim_out['H3'].max():.3f})")

    # Independent check: scipy solve_ivp RK45 on the exact same ODE across breakpoints
    rhs_fn = make_cascade_rhs(info, A_catch, K_STORM, rain_fn)
    def ivp_rhs(t, y):
        (d1, d2, d3), _ = rhs_fn(t, y[0], y[1], y[2])
        return [d1, d2, d3]
    y_cur = list(V0)
    tt_l, yy_l = [np.array([0.0])], [np.array([[V0[0]], [V0[1]], [V0[2]]])]
    for a, b in [(0.0, T0), (T0, T1), (T1, T_END)]:
        sol = solve_ivp(ivp_rhs, (a, b), y_cur, method="RK45", rtol=1e-7, atol=1e-5, max_step=0.05)
        y_cur = sol.y[:, -1].tolist()
        tt_l.append(sol.t[1:])
        yy_l.append(sol.y[:, 1:])
    tt_ivp = np.concatenate(tt_l)
    yy_ivp = np.concatenate(yy_l, axis=1)
    # Peak H12 and H3 from solve_ivp
    # Note: when merged in solve_ivp, V1+V2 matches V12
    h12_ivp_pk = float(np.interp((yy_ivp[0] + yy_ivp[1]).max(), info["V12"], info["hs12"]))
    h3_ivp_pk = float(np.interp(yy_ivp[2].max(), info["V3"], info["hs3"]))
    print(f"Independent solve_ivp (RK45): peak H12={h12_ivp_pk:.3f} (diff={abs(h12_ivp_pk - sim_out['H1'].max()):.4f}), "
          f"peak H3={h3_ivp_pk:.3f} (diff={abs(h3_ivp_pk - sim_out['H3'].max()):.4f})")
    print(f"Done in {time.time()-t0:.1f}s")
