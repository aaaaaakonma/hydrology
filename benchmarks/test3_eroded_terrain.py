"""Test 3: Pass-2 plain bilin(grad) on synthetic droplet-eroded terrain + float real DEMs."""
import os
import sys
import time
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from droplet_hydrology.dem_loader import load_dem_suite  # noqa: E402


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


def make_droplet_eroded_terrain(N=128, n_droplets=150000, seed=42):
    """Carve a tilted noisy block using standard particle-based hydraulic erosion + thermal relaxation."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    # Multi-frequency smooth uplift + gentle tilt toward y = N-1
    z = 30.0 * (1.0 - yy / (N - 1))
    for freq, amp in [(2, 4.0), (5, 1.8), (11, 0.7), (23, 0.25)]:
        phx, phy = rng.uniform(0, 2 * np.pi, 2)
        z += amp * np.sin(2 * np.pi * freq * xx / N + phx) * np.cos(2 * np.pi * freq * yy / N + phy)
    z = np.maximum(z, 0.0)
    # Pin borders low at bottom outlet (y=N-1), uplift interior
    z[0, :] = np.maximum(z[0, :], 1.0)

    # Particle erosion (Lague/Beyer style simplified stream-power + capacity)
    inertia = 0.3
    p_cap = 4.0
    erode_r = 0.25
    dep_r = 0.25
    evap = 0.02
    grav = 4.0
    min_slope = 0.01

    batch = 500
    for b in range(n_droplets // batch):
        px = rng.uniform(1.0, N - 2.0, batch)
        py = rng.uniform(1.0, N - 2.0, batch)
        dx = np.zeros(batch)
        dy = np.zeros(batch)
        vel = np.ones(batch)
        water = np.ones(batch)
        sed = np.zeros(batch)
        alive = np.ones(batch, dtype=bool)
        gy, gx = np.gradient(z)
        for _ in range(64):
            if not alive.any():
                break
            idx = np.where(alive)[0]
            g_x = bilin(gx, px[idx], py[idx])
            g_y = bilin(gy, px[idx], py[idx])
            dx[idx] = dx[idx] * inertia - g_x * (1 - inertia)
            dy[idx] = dy[idx] * inertia - g_y * (1 - inertia)
            dm = np.hypot(dx[idx], dy[idx])
            dm[dm < 1e-12] = 1.0
            dx[idx] /= dm
            dy[idx] /= dm
            nx = px[idx] + dx[idx]
            ny = py[idx] + dy[idx]
            out = (nx < 0.5) | (nx > N - 1.5) | (ny < 0.5) | (ny > N - 1.5)
            nx_c = np.clip(nx, 0, N - 1)
            ny_c = np.clip(ny, 0, N - 1)
            dz = np.clip(bilin(z, nx_c, ny_c) - bilin(z, px[idx], py[idx]), -5.0, 5.0)
            cap = np.maximum(-dz, min_slope) * vel[idx] * water[idx] * p_cap
            # Deposit or erode at integer cell (clamped for batch stability)
            ix = np.clip(np.rint(px[idx]).astype(int), 1, N - 2)
            iy = np.clip(np.rint(py[idx]).astype(int), 1, N - 2)
            over = (sed[idx] > cap) | (dz > 0)
            amt_dep = np.clip(np.where(dz > 0, np.minimum(dz, sed[idx]), (sed[idx] - cap) * dep_r), 0.0, 0.2)
            amt_er = np.clip((cap - sed[idx]) * erode_r, 0.0, 0.15)
            delta = np.where(over, amt_dep, -amt_er)
            np.add.at(z, (iy, ix), delta)
            sed[idx] -= delta
            vel[idx] = np.clip(np.sqrt(np.maximum(vel[idx] ** 2 - dz * grav, 0.01)), 0.1, 10.0)
            water[idx] *= 1.0 - evap
            px[idx], py[idx] = nx_c, ny_c
            alive[idx[out]] = False
            # Occasional slight gradient refresh inside batch
        # Mild thermal diffusion every 10 batches to keep walls smooth
        if (b + 1) % 10 == 0:
            lap = 0.25 * (np.roll(z, 1, 0) + np.roll(z, -1, 0) + np.roll(z, 1, 1) + np.roll(z, -1, 1)) - z
            z[1:-1, 1:-1] += 0.05 * lap[1:-1, 1:-1]
    return z


def test_plain_gradient(name, z, step=0.25, maxsteps=2000, seed=0):
    H, W = z.shape
    gy, gx = np.gradient(z)
    rng = np.random.default_rng(seed)
    rr, cc = np.mgrid[0:H, 0:W]
    px = np.clip((cc + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, W - 1)
    py = np.clip((rr + rng.uniform(-0.5, 0.5, (H, W))).ravel(), 0, H - 1)
    N = px.size
    outcome = np.zeros(N, np.int8)  # 1=outlet, 2=cap, 3=stall
    alive = np.ones(N, dtype=bool)
    for _ in range(maxsteps):
        if not alive.any():
            break
        idx = np.where(alive)[0]
        g_x = bilin(gx, px[idx], py[idx])
        g_y = bilin(gy, px[idx], py[idx])
        gm = np.hypot(g_x, g_y)
        stall = gm < 1e-12
        if stall.any():
            outcome[idx[stall]] = 3
            alive[idx[stall]] = False
            idx = idx[~stall]
            g_x, g_y, gm = g_x[~stall], g_y[~stall], gm[~stall]
            if idx.size == 0:
                break
        px[idx] -= step * g_x / gm
        py[idx] -= step * g_y / gm
        out = (px[idx] < 0) | (px[idx] > W - 1) | (py[idx] < 0) | (py[idx] > H - 1)
        if out.any():
            outcome[idx[out]] = 1
            alive[idx[out]] = False
    outcome[alive] = 2
    print(
        f"  [{name:16s}] plain bilin(grad): outlet={(outcome==1).mean()*100:5.1f}% | "
        f"cap={(outcome==2).mean()*100:5.1f}% | stall={(outcome==3).mean()*100:5.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    t0 = time.time()
    print("Building synthetic droplet-eroded terrain (128x128, 150k erosion droplets)...", flush=True)
    z_er = make_droplet_eroded_terrain(N=128, n_droplets=150000)
    print(f"  done in {time.time()-t0:.1f}s, z range [{z_er.min():.2f}, {z_er.max():.2f}]", flush=True)
    test_plain_gradient("eroded_raw", z_er, maxsteps=2000)

    # Also check raw (unfilled) float Terrarium DEMs vs int16 Jacksboro
    print("\nUnfilled real DEMs (testing int16 quantization vs float DEMs):", flush=True)
    for name, z in load_dem_suite().items():
        test_plain_gradient(f"{name}_raw", z, maxsteps=2000)
