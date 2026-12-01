"""Test 6: Equal-radius r=1 bilinear sampling inside mfd_field (and with 8-nbr fallback).

Pre-registered hypotheses:
1. Plane (0..45 deg): r=1 mfd_field p=1 remains exact (< 1e-12 deg).
2. Cone z = 200 - r (r in [10, 50]): r=1 mfd_field p=1 drops max|err| from 1.66 deg to < 0.50 deg.
3. Unfilled V-crease (5:1): r=1 mfd_field still stalls on crease cells (does not reach 100% exit).
4. Pit-filled real DEMs (jacksboro, ot_badlands, ot_meander):
   - Pure r=1 mfd_field stalls on diagonal-only pit-fill paths where adjacent cardinal walls
     contaminate the (1/sqrt(2), 1/sqrt(2)) bilinear sample (> 10% non-exit).
   - Testing r=1 + 8-nbr fallback reveals how often wsum==0 triggers and whether D8 agreement drops.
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
U_DIRS = [(dc / np.hypot(dr, dc), dr / np.hypot(dr, dc)) for dr, dc in NB]


def mfd_field_r1(z, p=1.0, fallback=False):
    """Equal-radius r=1 rectified directional slopes using bilinear sampling at (x + ux, y + uy)."""
    H, W = z.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    vx = np.zeros((H, W))
    vy = np.zeros((H, W))
    wsum = np.zeros((H, W))

    for ux, uy in U_DIRS:
        sx = xx + ux
        sy = yy + uy
        inb = (sx >= 0.0) & (sx <= W - 1.0) & (sy >= 0.0) & (sy <= H - 1.0)
        z_s = sim.bilin(z, np.clip(sx, 0.0, W - 1.0), np.clip(sy, 0.0, H - 1.0))
        s = np.where(inb, np.maximum(z - z_s, 0.0), 0.0) ** p
        vx += s * ux
        vy += s * uy
        wsum += s

    zero_mask = wsum == 0
    zero_frac = float(zero_mask[1:-1, 1:-1].mean())
    if fallback and zero_mask.any():
        fx, fy = mfd_field(z, p=p)
        vx = np.where(zero_mask, fx, vx / np.where(zero_mask, 1.0, wsum))
        vy = np.where(zero_mask, fy, vy / np.where(zero_mask, 1.0, wsum))
    else:
        wsum_safe = np.where(zero_mask, 1.0, wsum)
        vx /= wsum_safe
        vy /= wsum_safe
    return vx, vy, zero_frac


def test_analytic():
    print("=== 1. PLANE & CONE ===")
    N = 33
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    thetas = np.linspace(0, 45, 451)
    for p in (1.0, 2.0):
        errs = []
        for th in thetas:
            r = np.deg2rad(th)
            z = -(np.cos(r) * xx + np.sin(r) * yy)
            vx, vy, _ = mfd_field_r1(z, p=p)
            errs.append(np.rad2deg(np.arctan2(vy[16, 16], vx[16, 16])) - th)
        print(f"  plane mfd_r1 p={p}: max|err|={np.abs(errs).max():.6f} deg")

    M = 129
    cy = cx = 64
    Y, X = np.mgrid[0:M, 0:M].astype(np.float64)
    R = np.hypot(X - cx, Y - cy)
    zc = 200.0 - R
    mask = (R >= 10) & (R <= 50)
    true_ang = np.arctan2(Y - cy, X - cx)

    for label, fn in [
        ("mfd_field p=1", lambda z: mfd_field(z, 1.0)[:2]),
        ("mfd_r1    p=1", lambda z: mfd_field_r1(z, 1.0)[:2]),
        ("mfd_field p=2", lambda z: mfd_field(z, 2.0)[:2]),
        ("mfd_r1    p=2", lambda z: mfd_field_r1(z, 2.0)[:2]),
    ]:
        vx, vy = fn(zc)
        d = np.rad2deg((np.arctan2(vy, vx) - true_ang + np.pi) % (2 * np.pi) - np.pi)
        print(f"  cone {label:14s}: max|err|={np.abs(d[mask]).max():.4f} deg | rms={np.sqrt((d[mask]**2).mean()):.4f} deg")


def test_v_crease():
    print("\n=== 2. UNFILLED OFF-AXIS V-CREASE (22.5 deg, 5:1) ===")
    H = W = 161
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    th = np.deg2rad(22.5)
    ux, uy = np.cos(th), np.sin(th)
    s_g = xx * ux + yy * uy
    n_g = -xx * uy + yy * ux
    n0 = -80.0 * uy + 80.0 * ux
    nc_fn = lambda s: n0 + 10.0 * np.sin(2.0 * np.pi * s / 90.0)
    z = -0.1 * s_g + 0.5 * np.abs(n_g - nc_fn(s_g))
    rng = np.random.default_rng(0)
    sxu = np.clip((xx + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    syu = np.clip((yy + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)

    for label, (vx, vy, zf_frac) in [
        ("mfd_field p=1", (*mfd_field(z, 1.0), 0.0)),
        ("mfd_r1    p=1", mfd_field_r1(z, 1.0)),
        ("mfd_r1    p=2", mfd_field_r1(z, 2.0)),
    ]:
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
        print(f"  {label:14s}: uniform_exit={exited.mean()*100:5.1f}% | zero_cells={zf_frac*100:.2f}%")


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
        sub = np.arange(0, sx0.size, max(1, sx0.size // 20000))

        for fname, (vx, vy, zfrac) in [
            ("mfd_r1 p=1 (pure)", mfd_field_r1(zf, 1.0, fallback=False)),
            ("mfd_r1 p=2 (pure)", mfd_field_r1(zf, 2.0, fallback=False)),
            ("mfd_r1 p=1 (+fb) ", mfd_field_r1(zf, 1.0, fallback=True)),
            ("mfd_r1 p=2 (+fb) ", mfd_field_r1(zf, 2.0, fallback=True)),
            ("mfd_field p=2    ", (*mfd_field(zf, 2.0), 0.0)),
        ]:
            px, py = sx0[sub].copy(), sy0[sub].copy()
            n = px.size
            outcome = np.zeros(n, np.int8)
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
                f"  [{dname:11s}] {fname}: zero_cells={zfrac*100:5.2f}% | exit={(outcome==1).mean()*100:5.1f}% | "
                f"cap={(outcome==2).mean()*100:4.1f}% | stall={(outcome==3).mean()*100:4.1f}% | D8_agree<=3={ag3:5.1f}%"
            )


if __name__ == "__main__":
    t0 = time.time()
    test_analytic()
    test_v_crease()
    test_real_filled_dems()
    print(f"\nDone in {time.time()-t0:.1f}s")
