"""Test 1: Analytic shootout -- droplets vs 4x upsampled D8, MFD, and D-infinity."""
import time
import numpy as np
from scipy import ndimage as ndi

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
# 8 Tarboton (1997) triangular facets: (cardinal dr1,dc1), (diagonal dr2,dc2)
FACETS = [
    ((0, 1), (-1, 1)),
    ((-1, 0), (-1, 1)),
    ((-1, 0), (-1, -1)),
    ((0, -1), (-1, -1)),
    ((0, -1), (1, -1)),
    ((1, 0), (1, -1)),
    ((1, 0), (1, 1)),
    ((0, 1), (1, 1)),
]


def bilin(F, x, y):
    H, W = F.shape
    x0 = np.clip(np.floor(x).astype(np.int64), 0, W - 2)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, H - 2)
    fx = np.clip(x - x0, 0, 1)
    fy = np.clip(y - y0, 0, 1)
    return (
        F[y0, x0] * (1 - fx) * (1 - fy)
        + F[y0, x0 + 1] * fx * (1 - fy)
        + F[y0 + 1, x0] * (1 - fx) * fy
        + F[y0 + 1, x0 + 1] * fx * fy
    )


def mfd_field(z, p=1.0):
    H, W = z.shape
    vx = np.zeros((H, W))
    vy = np.zeros((H, W))
    wsum = np.zeros((H, W))
    for dr, dc in NB:
        sh = np.full((H, W), np.inf)
        r0, r1 = max(0, -dr), H - max(0, dr)
        c0, c1 = max(0, -dc), W - max(0, dc)
        sh[r0:r1, c0:c1] = z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        d = np.hypot(dr, dc)
        s = np.maximum((z - sh) / d, 0.0) ** p
        vx += s * dc / d
        vy += s * dr / d
        wsum += s
    wsum[wsum == 0] = 1.0
    return vx / wsum, vy / wsum


def accumulate_grid(z, mode="d8", init=None):
    """Exact topological accumulation on grid z for mode in {'d8', 'mfd', 'dinf'}."""
    H, W = z.shape
    A = np.ones((H, W), np.float64) if init is None else init.copy()
    Af = A.ravel()
    order = np.argsort(-z.ravel(), kind="stable")

    if mode in ("d8", "mfd"):
        # Precompute neighbor weights vectorized
        slopes = np.zeros((8, H, W), np.float64)
        targets = np.full((8, H, W), -1, np.int64)
        idx = np.arange(H * W).reshape(H, W)
        for k, (dr, dc) in enumerate(NB):
            r0, r1 = max(0, -dr), H - max(0, dr)
            c0, c1 = max(0, -dc), W - max(0, dc)
            d = np.hypot(dr, dc)
            s = np.zeros((H, W), np.float64)
            s[r0:r1, c0:c1] = np.maximum(
                (z[r0:r1, c0:c1] - z[r0 + dr : r1 + dr, c0 + dc : c1 + dc]) / d, 0.0
            )
            slopes[k] = s
            targets[k, r0:r1, c0:c1] = idx[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
        if mode == "d8":
            smax = slopes.max(axis=0)
            W8 = np.where((slopes == smax[None]) & (smax[None] > 0), 1.0, 0.0)
        else:
            W8 = slopes**1.1
        wsum = W8.sum(axis=0)
        wsum[wsum == 0] = 1.0
        W8 /= wsum[None]
        W8f = W8.reshape(8, -1)
        Tf = targets.reshape(8, -1)
        for f in order:
            af = Af[f]
            if af == 0:
                continue
            for k in range(8):
                w = W8f[k, f]
                if w > 0:
                    Af[Tf[k, f]] += af * w
        return A

    elif mode == "dinf":
        # Tarboton (1997) 8-facet D-infinity
        best_s = np.zeros((H, W), np.float64)
        t1 = np.full((H, W), -1, np.int64)
        t2 = np.full((H, W), -1, np.int64)
        w1 = np.zeros((H, W), np.float64)
        w2 = np.zeros((H, W), np.float64)
        idx = np.arange(H * W).reshape(H, W)
        for (dr1, dc1), (dr2, dc2) in FACETS:
            r0 = max(0, -dr1, -dr2)
            r1 = H - max(0, dr1, dr2)
            c0 = max(0, -dc1, -dc2)
            c1 = W - max(0, dc1, dc2)
            z0 = z[r0:r1, c0:c1]
            z1 = z[r0 + dr1 : r1 + dr1, c0 + dc1 : c1 + dc1]
            z2 = z[r0 + dr2 : r1 + dr2, c0 + dc2 : c1 + dc2]
            s1 = z0 - z1
            s2 = z1 - z2
            rg = np.arctan2(s2, s1)
            s = np.hypot(s1, s2)
            m_lo = rg < 0
            rg = np.where(m_lo, 0.0, rg)
            s = np.where(m_lo, s1, s)
            m_hi = rg > (np.pi / 4.0)
            rg = np.where(m_hi, np.pi / 4.0, rg)
            s = np.where(m_hi, (z0 - z2) / np.sqrt(2.0), s)
            better = (s > best_s[r0:r1, c0:c1]) & (s > 0)
            bs_sub = best_s[r0:r1, c0:c1]
            bs_sub[better] = s[better]
            a2 = rg / (np.pi / 4.0)
            a1 = 1.0 - a2
            t1_sub = t1[r0:r1, c0:c1]
            t2_sub = t2[r0:r1, c0:c1]
            w1_sub = w1[r0:r1, c0:c1]
            w2_sub = w2[r0:r1, c0:c1]
            t1_sub[better] = idx[r0 + dr1 : r1 + dr1, c0 + dc1 : c1 + dc1][better]
            t2_sub[better] = idx[r0 + dr2 : r1 + dr2, c0 + dc2 : c1 + dc2][better]
            w1_sub[better] = a1[better]
            w2_sub[better] = a2[better]
        t1f, t2f = t1.ravel(), t2.ravel()
        w1f, w2f = w1.ravel(), w2.ravel()
        for f in order:
            af = Af[f]
            if af == 0:
                continue
            if w1f[f] > 0 and t1f[f] >= 0:
                Af[t1f[f]] += af * w1f[f]
            if w2f[f] > 0 and t2f[f] >= 0:
                Af[t2f[f]] += af * w2f[f]
        return A
    raise ValueError(mode)


def upsample_bilinear(z, S=4):
    """Upsample z by factor S on exact cell coordinates x = j/S, y = i/S."""
    H, W = z.shape
    yy, xx = np.mgrid[0 : (H - 1) * S + 1, 0 : (W - 1) * S + 1] / float(S)
    return bilin(z, xx.ravel(), yy.ravel()).reshape(yy.shape)


def trace_streamlines(vx, vy, sx, sy, step=0.25, maxsteps=2000):
    H, W = vx.shape
    px = sx.astype(np.float64).copy()
    py = sy.astype(np.float64).copy()
    paths_x = [px.copy()]
    paths_y = [py.copy()]
    alive = np.ones(px.size, dtype=bool)
    for _ in range(maxsteps):
        if not alive.any():
            break
        a = bilin(vx, px[alive], py[alive])
        b = bilin(vy, px[alive], py[alive])
        m = np.hypot(a, b)
        ok = m > 1e-12
        idx = np.where(alive)[0]
        if not ok.all():
            alive[idx[~ok]] = False
            idx = idx[ok]
            a, b, m = a[ok], b[ok], m[ok]
        px[idx] += step * a / m
        py[idx] += step * b / m
        out = (px[idx] < 0) | (px[idx] > W - 1) | (py[idx] < 0) | (py[idx] > H - 1)
        alive[idx[out]] = False
        paths_x.append(px.copy())
        paths_y.append(py.copy())
    return np.array(paths_x), np.array(paths_y)


def part_a_point_source():
    print("=== PART A: POINT-SOURCE NON-DISPERSION (22.5 deg plane & cone) ===")
    H = W = 161
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    th = np.deg2rad(22.5)
    ux, uy = np.cos(th), np.sin(th)
    zp = -(ux * xx + uy * yy)
    x0, y0 = 20.0, 20.0
    L = 100.0
    # Transect plane at s = (x-x0)*ux + (y-y0)*uy == L
    s_grid = (xx - x0) * ux + (yy - y0) * uy
    n_grid = -(xx - x0) * uy + (yy - y0) * ux

    def grid_plume_metrics(A, xx_g, yy_g, scale=1.0):
        sg = (xx_g - x0) * ux + (yy_g - y0) * uy
        ng = -(xx_g - x0) * uy + (yy_g - y0) * ux
        band = np.abs(sg - L) <= (0.5 / scale)
        vals = A[band]
        ns = ng[band]
        tot = vals.sum()
        if tot == 0:
            return np.nan, np.nan, 0.0
        ord_i = np.argsort(ns)
        ns_s, v_s = ns[ord_i], vals[ord_i]
        cdf = np.cumsum(v_s) / tot
        lo = ns_s[np.searchsorted(cdf, 0.05)]
        hi = ns_s[np.searchsorted(cdf, 0.95)]
        mean_n = (ns * vals).sum() / tot
        ang_err = np.rad2deg(np.arctan2(mean_n, L))
        return hi - lo, ang_err, vals.max() / tot

    init1 = np.zeros((H, W))
    init1[int(y0), int(x0)] = 1.0
    for mode in ("d8", "mfd", "dinf"):
        A = accumulate_grid(zp, mode=mode, init=init1)
        w90, aerr, pk = grid_plume_metrics(A, xx, yy, 1.0)
        print(f"  plane 1x {mode:5s}: width90={w90:5.2f} cells | angle_err={aerr:+6.2f} deg | peak_frac={pk:.3f}")

    S = 4
    zp4 = upsample_bilinear(zp, S=S)
    H4, W4 = zp4.shape
    y4, x4 = np.mgrid[0:H4, 0:W4] / float(S)
    init4 = np.zeros((H4, W4))
    init4[int(y0 * S), int(x0 * S)] = 1.0
    for mode in ("d8", "dinf"):
        A4 = accumulate_grid(zp4, mode=mode, init=init4)
        w90, aerr, pk = grid_plume_metrics(A4, x4, y4, scale=S)
        print(f"  plane 4x {mode:5s}: width90={w90:5.2f} cells | angle_err={aerr:+6.2f} deg | peak_frac={pk:.3f}")

    # Droplet streamlines
    gy, gx = np.gradient(zp)
    for label, (vx, vy) in [
        ("bilin(grad)", (-gx, -gy)),
        ("mfd_field p=1", mfd_field(zp, 1.0)),
        ("mfd_field p=2", mfd_field(zp, 2.0)),
    ]:
        px, py = trace_streamlines(vx, vy, np.array([x0]), np.array([y0]), step=0.25, maxsteps=800)
        s = (px[:, 0] - x0) * ux + (py[:, 0] - y0) * uy
        n = -(px[:, 0] - x0) * uy + (py[:, 0] - y0) * ux
        k = np.argmin(np.abs(s - L))
        aerr = np.rad2deg(np.arctan2(n[k], s[k]))
        print(f"  plane {label:13s}: width90= 0.00 cells | angle_err={aerr:+6.2f} deg | peak_frac=1.000")

    # Divergent cone z = 200 - r, single point source at r=10, theta=22.5 deg
    cx = cy = 80.0
    rc = np.hypot(xx - cx, yy - cy)
    zc = 200.0 - rc
    sx0 = int(round(cx + 10 * ux))
    sy0 = int(round(cy + 10 * uy))
    initc = np.zeros((H, W))
    initc[sy0, sx0] = 1.0
    # Evaluate angular spread (deg) at ring r in [64.5, 65.5]
    th0 = np.arctan2(sy0 - cy, sx0 - cx)
    for mode in ("d8", "mfd", "dinf"):
        Ac = accumulate_grid(zc, mode=mode, init=initc)
        ring = (rc >= 64.0) & (rc <= 65.8)
        vals = Ac[ring]
        angs = (np.arctan2(yy[ring] - cy, xx[ring] - cx) - th0 + np.pi) % (2 * np.pi) - np.pi
        tot = vals.sum()
        ord_i = np.argsort(angs)
        cdf = np.cumsum(vals[ord_i]) / tot
        lo = angs[ord_i][np.searchsorted(cdf, 0.05)]
        hi = angs[ord_i][np.searchsorted(cdf, 0.95)]
        w_cells = (hi - lo) * 65.0
        aerr = np.rad2deg((angs * vals).sum() / tot)
        print(f"  cone  1x {mode:5s}: spread90={np.rad2deg(hi-lo):5.2f} deg ({w_cells:5.2f} cells) | mean_err={aerr:+6.2f} deg | peak_frac={vals.max()/tot:.3f}")
    zc4 = upsample_bilinear(zc, S=S)
    rc4 = np.hypot(x4 - cx, y4 - cy)
    initc4 = np.zeros_like(zc4)
    initc4[sy0 * S, sx0 * S] = 1.0
    for mode in ("d8", "dinf"):
        Ac4 = accumulate_grid(zc4, mode=mode, init=initc4)
        ring = (rc4 >= 64.5) & (rc4 <= 65.8)
        vals = Ac4[ring]
        angs = (np.arctan2(y4[ring] - cy, x4[ring] - cx) - th0 + np.pi) % (2 * np.pi) - np.pi
        tot = vals.sum()
        ord_i = np.argsort(angs)
        cdf = np.cumsum(vals[ord_i]) / tot
        lo = angs[ord_i][np.searchsorted(cdf, 0.05)]
        hi = angs[ord_i][np.searchsorted(cdf, 0.95)]
        w_cells = (hi - lo) * 65.0
        aerr = np.rad2deg((angs * vals).sum() / tot)
        print(f"  cone  4x {mode:5s}: spread90={np.rad2deg(hi-lo):5.2f} deg ({w_cells:5.2f} cells) | mean_err={aerr:+6.2f} deg | peak_frac={vals.max()/tot:.3f}")
    gyc, gxc = np.gradient(zc)
    for label, (vx, vy) in [
        ("bilin(grad)", (-gxc, -gyc)),
        ("mfd_field p=1", mfd_field(zc, 1.0)),
        ("mfd_field p=2", mfd_field(zc, 2.0)),
    ]:
        px, py = trace_streamlines(vx, vy, np.array([float(sx0)]), np.array([float(sy0)]), step=0.25, maxsteps=800)
        rk = np.hypot(px[:, 0] - cx, py[:, 0] - cy)
        k = np.argmin(np.abs(rk - 65.0))
        aerr = np.rad2deg((np.arctan2(py[k, 0] - cy, px[k, 0] - cx) - th0 + np.pi) % (2 * np.pi) - np.pi)
        print(f"  cone  {label:13s}: spread90= 0.00 deg ( 0.00 cells) | mean_err={aerr:+6.2f} deg | peak_frac=1.000")


def part_b_curved_valley():
    print("\n=== PART B: UNIFORM-RAIN OFF-AXIS CURVED VALLEY (theta=22.5 deg) ===")
    H = W = 161
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    th = np.deg2rad(22.5)
    ux, uy = np.cos(th), np.sin(th)
    s_g = xx * ux + yy * uy
    n_g = -xx * uy + yy * ux
    # Shift valley into center of grid
    n0 = -80.0 * uy + 80.0 * ux
    amp, period = 10.0, 90.0

    def nc_fn(s):
        return n0 + amp * np.sin(2.0 * np.pi * s / period)

    # Evaluate trunk centerline distance |n - nc(s)| across s in [55, 135]
    s_eval = np.linspace(55.0, 135.0, 81)

    for shape_name, alpha, cw in [
        ("U-valley (mod 5:1)", 2.0, 0.015),
        ("V-crease (5:1)", 1.0, 0.5),
        ("V-crease (20:1)", 1.0, 2.0),
    ]:
        z = -0.1 * s_g + cw * (np.abs(n_g - nc_fn(s_g)) ** alpha)
        print(f"\n  -- {shape_name} --")

        # 1x and 4x grid baselines: extract peak-accumulation cell along each s_eval slice
        def eval_grid(zg, xxg, yyg, scale, label):
            Ag = accumulate_grid(zg, mode=label.split()[1])
            sg = xxg * ux + yyg * uy
            ng = -xxg * uy + yyg * ux
            errs = []
            for sv in s_eval:
                band = np.abs(sg - sv) <= (0.6 / scale)
                if not band.any():
                    continue
                vals = Ag[band]
                ns = ng[band]
                # Peak cell centerline
                n_pk = ns[np.argmax(vals)]
                errs.append(abs(n_pk - nc_fn(sv)))
            errs = np.array(errs)
            print(f"    {label:14s}: mean_err={errs.mean():.3f} | rmse={np.sqrt((errs**2).mean()):.3f} | p90={np.percentile(errs,90):.3f} cells")

        for m in ("d8", "mfd", "dinf"):
            eval_grid(z, xx, yy, 1.0, f"1x {m}")
        z4 = upsample_bilinear(z, S=4)
        y4, x4 = np.mgrid[0 : z4.shape[0], 0 : z4.shape[1]] / 4.0
        for m in ("d8", "dinf"):
            eval_grid(z4, x4, y4, 4.0, f"4x {m}")

        # Droplets: launch uniform jittered grid (one per cell), collect all trajectory points in valley floor
        # Also trace a headwater trunk droplet from exact thalweg at s=30, and check uniform-rain stall rate
        rng = np.random.default_rng(0)
        sx = np.clip((xx + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
        sy = np.clip((yy + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
        gy, gx = np.gradient(z)
        for label, (vx, vy) in [
            ("bilin(grad)", (-gx, -gy)),
            ("mfd_field p=1", mfd_field(z, 1.0)),
            ("mfd_field p=2", mfd_field(z, 2.0)),
        ]:
            # Trace trunk droplet starting at s=30 on exact thalweg
            s_start = 30.0
            n_start = nc_fn(s_start)
            x_st = s_start * ux - n_start * uy
            y_st = s_start * uy + n_start * ux
            px, py = trace_streamlines(vx, vy, np.array([x_st]), np.array([y_st]), step=0.25, maxsteps=1200)
            ps = px[:, 0] * ux + py[:, 0] * uy
            pn = -px[:, 0] * uy + py[:, 0] * ux
            m_ev = (ps >= 55.0) & (ps <= 135.0)
            if m_ev.any():
                errs = np.abs(pn[m_ev] - nc_fn(ps[m_ev]))
                reached_end = ps[-1] > 135.0
                s_info = f"mean_err={errs.mean():.3f} | rmse={np.sqrt((errs**2).mean()):.3f} | p90={np.percentile(errs,90):.3f} | end_s={ps[-1]:.1f}"
            else:
                s_info = f"STALLED before s=55 (end_s={ps[-1]:.1f})"
            # Also check uniform-rain stall fraction on whole domain
            pxu, pyu = sx.copy(), sy.copy()
            alive = np.ones(pxu.size, dtype=bool)
            for _ in range(1200):
                if not alive.any():
                    break
                a = bilin(vx, pxu[alive], pyu[alive])
                b = bilin(vy, pxu[alive], pyu[alive])
                mm = np.hypot(a, b)
                ok = mm > 1e-12
                idx = np.where(alive)[0]
                if not ok.all():
                    alive[idx[~ok]] = False
                    idx = idx[ok]
                    a, b, mm = a[ok], b[ok], mm[ok]
                pxu[idx] += 0.25 * a / mm
                pyu[idx] += 0.25 * b / mm
                out = (pxu[idx] < 0) | (pxu[idx] > W - 1) | (pyu[idx] < 0) | (pyu[idx] > H - 1)
                alive[idx[out]] = False
            exited = (pxu < 0) | (pxu > W - 1) | (pyu < 0) | (pyu > H - 1)
            print(f"    {label:14s}: {s_info} | uniform_exit={exited.mean()*100:.1f}%")


if __name__ == "__main__":
    t0 = time.time()
    part_a_point_source()
    part_b_curved_valley()
    print(f"\nDone in {time.time()-t0:.1f}s")
