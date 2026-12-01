"""Test 5: Decoupled Horn 3x3 gradient + (g_hat . u_i)_+^p weighting vs mfd_field & np.gradient.

Pre-registered hypotheses:
1. Decoupled (g_hat . u_i)_+^1 is algebraically identical to g_hat itself (< 1e-12 deg diff).
2. On cone z = 200 - r (r in [10, 50]), Horn 3x3 (and decoupled p=1) drops max|err| from
   mfd_field p=1's 1.66 deg down below 0.25 deg; decoupled p=2 adds ~0.79 deg 8-star ripple.
3. On unfilled V-crease (5:1), Horn 3x3 exits 100% with rmse < 0.15 cells.
4. On pit-filled real DEMs (jacksboro, ot_badlands, ot_meander), Horn 3x3 fails (< 30% clean
   outlet / < 70% D8 agreement) because linear stencils mix +10m channel walls with 1e-3
   pit-fill ramps instead of ignoring uphill neighbors like mfd_field.
"""
import os
import sys
import time
import numpy as np

_BENCH = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BENCH)
_EXT = os.path.join(_ROOT, "droplet_extraction_code__1_")
for _p in (_ROOT, _BENCH, _EXT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from droplet_hydrology import sim  # noqa: E402
sys.modules.setdefault("sim", sim)
from diag4 import mfd_field  # noqa: E402
from droplet_hydrology.dem_loader import load_jacksboro  # noqa: E402
from test2_dag_extractor import d8_and_mfd  # noqa: E402

NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
U_DIRS = np.array([(dc / np.hypot(dr, dc), dr / np.hypot(dr, dc)) for dr, dc in NB], dtype=np.float64)


def horn_grad(z):
    """Downhill gradient (-dz/dx, -dz/dy) using Horn (1981) 3x3 isotropic Sobel stencil."""
    H, W = z.shape
    zp = np.pad(z, 1, mode="edge")
    # Standard Horn weights: [1, 2, 1] / 8 -> downhill is -(right - left), -(bottom - top)
    dzdx = (
        (zp[0:H, 2 : W + 2] + 2.0 * zp[1 : H + 1, 2 : W + 2] + zp[2 : H + 2, 2 : W + 2])
        - (zp[0:H, 0:W] + 2.0 * zp[1 : H + 1, 0:W] + zp[2 : H + 2, 0:W])
    ) / 8.0
    dzdy = (
        (zp[2 : H + 2, 0:W] + 2.0 * zp[2 : H + 2, 1 : W + 1] + zp[2 : H + 2, 2 : W + 2])
        - (zp[0:H, 0:W] + 2.0 * zp[0:H, 1 : W + 1] + zp[0:H, 2 : W + 2])
    ) / 8.0
    return -dzdx, -dzdy


def decoupled_field(z, p=1.0):
    gx, gy = horn_grad(z)
    gm = np.hypot(gx, gy)
    stall = gm < 1e-12
    gm_safe = np.where(stall, 1.0, gm)
    ghx = np.where(stall, 0.0, gx / gm_safe)
    ghy = np.where(stall, 0.0, gy / gm_safe)

    vx = np.zeros_like(z)
    vy = np.zeros_like(z)
    wsum = np.zeros_like(z)
    for ux, uy in U_DIRS:
        w = np.maximum(ghx * ux + ghy * uy, 0.0) ** p
        vx += w * ux
        vy += w * uy
        wsum += w
    wsum = np.where(wsum == 0, 1.0, wsum)
    return vx / wsum, vy / wsum


def test_analytic():
    print("=== 1. IDENTITY, PLANE & CONE ===")
    N = 33
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    thetas = np.linspace(0, 45, 451)
    for name, fn in [
        ("Horn 3x3", lambda z: horn_grad(z)),
        ("Decoupled p=1", lambda z: decoupled_field(z, 1.0)),
        ("Decoupled p=2", lambda z: decoupled_field(z, 2.0)),
        ("mfd_field p=1", lambda z: mfd_field(z, 1.0)),
        ("mfd_field p=2", lambda z: mfd_field(z, 2.0)),
    ]:
        errs = []
        for th in thetas:
            r = np.deg2rad(th)
            z = -(np.cos(r) * xx + np.sin(r) * yy)
            vx, vy = fn(z)
            errs.append(np.rad2deg(np.arctan2(vy[16, 16], vx[16, 16])) - th)
        errs = np.array(errs)
        print(f"  plane {name:14s}: max|err|={np.abs(errs).max():.6f} deg")

    M = 129
    cy = cx = 64
    Y, X = np.mgrid[0:M, 0:M].astype(np.float64)
    R = np.hypot(X - cx, Y - cy)
    zc = 200.0 - R
    mask = (R >= 10) & (R <= 50)
    true_ang = np.arctan2(Y - cy, X - cx)

    hx, hy = horn_grad(zc)
    d1x, d1y = decoupled_field(zc, 1.0)
    ang_h = np.arctan2(hy, hx)
    ang_d1 = np.arctan2(d1y, d1x)
    id_diff = np.rad2deg((ang_d1[mask] - ang_h[mask] + np.pi) % (2 * np.pi) - np.pi)
    print(f"  cone identity max|Decoupled p=1 - Horn 3x3| = {np.abs(id_diff).max():.2e} deg")

    gy, gx = np.gradient(zc)
    for name, (vx, vy) in [
        ("np.gradient", (-gx, -gy)),
        ("Horn 3x3", (hx, hy)),
        ("Decoupled p=1", (d1x, d1y)),
        ("Decoupled p=2", decoupled_field(zc, 2.0)),
        ("mfd_field p=1", mfd_field(zc, 1.0)),
        ("mfd_field p=2", mfd_field(zc, 2.0)),
    ]:
        d = np.rad2deg((np.arctan2(vy, vx) - true_ang + np.pi) % (2 * np.pi) - np.pi)
        print(f"  cone {name:14s}: max|err|={np.abs(d[mask]).max():.4f} deg | rms={np.sqrt((d[mask]**2).mean()):.4f} deg")


def test_v_crease():
    print("\n=== 2. UNFILLED OFF-AXIS V-CREASE (22.5 deg) ===")
    H = W = 161
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    th = np.deg2rad(22.5)
    ux, uy = np.cos(th), np.sin(th)
    s_g = xx * ux + yy * uy
    n_g = -xx * uy + yy * ux
    n0 = -80.0 * uy + 80.0 * ux
    nc_fn = lambda s: n0 + 10.0 * np.sin(2.0 * np.pi * s / 90.0)
    rng = np.random.default_rng(0)
    sxu = np.clip((xx + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    syu = np.clip((yy + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)

    for label, cw in [("V-crease (5:1)", 0.5), ("V-crease (20:1)", 2.0)]:
        z = -0.1 * s_g + cw * np.abs(n_g - nc_fn(s_g))
        print(f"  -- {label} --")
        gy, gx = np.gradient(z)
        for name, (vx, vy) in [
            ("np.gradient", (-gx, -gy)),
            ("Horn 3x3", horn_grad(z)),
            ("Decoupled p=2", decoupled_field(z, 2.0)),
            ("mfd_field p=2", mfd_field(z, 2.0)),
        ]:
            s0 = 30.0
            n_st = nc_fn(s0)
            px = np.array([s0 * ux - n_st * uy])
            py = np.array([s0 * uy + n_st * ux])
            xs, ys = [px[0]], [py[0]]
            for _ in range(1200):
                a, b = sim.bilin(vx, px, py), sim.bilin(vy, px, py)
                m = np.hypot(a, b)
                if m[0] < 1e-12:
                    break
                px += 0.25 * a / m
                py += 0.25 * b / m
                xs.append(px[0])
                ys.append(py[0])
                if px[0] < 0 or px[0] > W - 1 or py[0] < 0 or py[0] > H - 1:
                    break
            xs, ys = np.array(xs), np.array(ys)
            ps = xs * ux + ys * uy
            pn = -xs * uy + ys * ux
            m_ev = (ps >= 55.0) & (ps <= 135.0)
            tr_str = f"rmse={np.sqrt(((pn[m_ev]-nc_fn(ps[m_ev]))**2).mean()):.3f} | end_s={ps[-1]:.1f}" if m_ev.any() else f"STALLED (end_s={ps[-1]:.1f})"

            pxu, pyu = sxu.copy(), syu.copy()
            alive = np.ones(pxu.size, dtype=bool)
            for _ in range(1200):
                if not alive.any():
                    break
                idx = np.where(alive)[0]
                a, b = sim.bilin(vx, pxu[idx], pyu[idx]), sim.bilin(vy, pxu[idx], pyu[idx])
                mm = np.hypot(a, b)
                ok = mm > 1e-12
                if not ok.all():
                    alive[idx[~ok]] = False
                    idx, a, b, mm = idx[ok], a[ok], b[ok], mm[ok]
                pxu[idx] += 0.25 * a / mm
                pyu[idx] += 0.25 * b / mm
                out = (pxu[idx] < 0) | (pxu[idx] > W - 1) | (pyu[idx] < 0) | (pyu[idx] > H - 1)
                alive[idx[out]] = False
            exited = (pxu < 0) | (pxu > W - 1) | (pyu < 0) | (pyu > H - 1)
            print(f"    {name:14s}: {tr_str:28s} | uniform_exit={exited.mean()*100:.1f}%")


def test_real_filled_dems():
    print("\n=== 3. PIT-FILLED REAL DEMS (maxsteps=4000, edge-cell exit) ===")
    dems = {
        "jacksboro": load_jacksboro(),
        "ot_badlands": np.load(os.path.join(_BENCH, "_dem_cache", "ot_badlands_COP30.npy")),
        "ot_meander": np.load(os.path.join(_BENCH, "_dem_cache", "ot_meander_COP30.npy")),
    }
    for dname, z in dems.items():
        zf = sim.priority_flood_eps(z, eps=1e-3)
        H, W = zf.shape
        _, _, d8_out = d8_and_mfd(zf)
        P = 2 * (W - 1) + 2 * (H - 1)

        def perim(r, c):
            return np.where(r <= 0, c, np.where(c >= W - 1, (W - 1) + r, np.where(r >= H - 1, (W - 1) + (H - 1) + ((W - 1) - c), 2 * (W - 1) + (H - 1) + ((H - 1) - r))))

        rng = np.random.default_rng(0)
        rr, cc = np.mgrid[0:H, 0:W]
        sx0 = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
        sy0 = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
        # Subsample 20k stratified cells for fast check across fields
        sub = np.arange(0, sx0.size, max(1, sx0.size // 20000))

        for fname, (vx, vy) in [
            ("Horn 3x3", horn_grad(zf)),
            ("Decoupled p=2", decoupled_field(zf, 2.0)),
            ("mfd_field p=2", mfd_field(zf, 2.0)),
        ]:
            px, py = sx0[sub].copy(), sy0[sub].copy()
            n = px.size
            outcome = np.zeros(n, np.int8)  # 1=exit, 2=cap, 3=stall
            alive = np.ones(n, dtype=bool)
            for _ in range(4000):
                ri = np.rint(py[alive])
                ci = np.rint(px[alive])
                e = (ri <= 0) | (ri >= H - 1) | (ci <= 0) | (ci >= W - 1)
                idx = np.where(alive)[0]
                if e.any():
                    outcome[idx[e]] = 1
                    alive[idx[e]] = False
                    idx = idx[~e]
                if idx.size == 0:
                    break
                a, b = sim.bilin(vx, px[idx], py[idx]), sim.bilin(vy, px[idx], py[idx])
                m = np.hypot(a, b)
                st = m < 1e-12
                if st.any():
                    outcome[idx[st]] = 3
                    alive[idx[st]] = False
                    idx, a, b, m = idx[~st], a[~st], b[~st], m[~st]
                if idx.size == 0:
                    break
                px[idx] += 0.25 * a / m
                py[idx] += 0.25 * b / m
            outcome[alive] = 2

            ok = outcome == 1
            if ok.any():
                ex_r = np.clip(np.rint(py[ok]), 0, H - 1)
                ex_c = np.clip(np.rint(px[ok]), 0, W - 1)
                o8 = d8_out.ravel()[sub[ok]]
                pd = np.abs(perim(ex_r, ex_c) - perim(o8 // W, o8 % W))
                pd = np.minimum(pd, P - pd)
                ag3 = (pd <= 3).mean() * 100
            else:
                ag3 = 0.0
            print(
                f"  [{dname:11s}] {fname:13s}: exit={(outcome==1).mean()*100:5.1f}% | "
                f"cap={(outcome==2).mean()*100:5.1f}% | stall={(outcome==3).mean()*100:5.1f}% | D8_agree<=3={ag3:5.1f}%"
            )


if __name__ == "__main__":
    t0 = time.time()
    test_analytic()
    test_v_crease()
    test_real_filled_dems()
    print(f"\nDone in {time.time()-t0:.1f}s")
