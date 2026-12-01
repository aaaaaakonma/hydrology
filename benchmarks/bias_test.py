import os, sys, numpy as np
_BENCH = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BENCH)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from droplet_hydrology import sim   # bilin only

nb = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

def mfd_field(z, p):
    # identical to diag4.mfd_field (copied to avoid importing ref, which loads the DEM)
    H, W = z.shape
    vx = np.zeros((H,W)); vy = np.zeros((H,W)); ws = np.zeros((H,W))
    for dr, dc in nb:
        sh = np.full((H,W), np.inf)
        r0,r1 = max(0,-dr), H-max(0,dr); c0,c1 = max(0,-dc), W-max(0,dc)
        sh[r0:r1, c0:c1] = z[r0+dr:r1+dr, c0+dc:c1+dc]
        s = np.maximum((z - sh)/np.hypot(dr,dc), 0)**p
        n = np.hypot(dr,dc); vx += s*dc/n; vy += s*dr/n; ws += s
    ws[ws == 0] = 1
    return vx/ws, vy/ws

def grad_field(z):
    gy, gx = np.gradient(z); return -gx, -gy

def d8_dir(z):
    H, W = z.shape
    best = np.full((H,W), -1); bs = np.zeros((H,W))
    for k,(dr,dc) in enumerate(nb):
        sh = np.full((H,W), np.inf)
        r0,r1 = max(0,-dr), H-max(0,dr); c0,c1 = max(0,-dc), W-max(0,dc)
        sh[r0:r1, c0:c1] = z[r0+dr:r1+dr, c0+dc:c1+dc]
        s = (z - sh)/np.hypot(dr,dc); m = s > bs; bs[m] = s[m]; best[m] = k
    return best

def wrap(a): return (a + np.pi) % (2*np.pi) - np.pi

# ---------- 1. tilted plane: heading error vs aspect ----------
N = 65; s = 0.1
yy, xx = np.mgrid[0:N, 0:N]
phis = np.deg2rad(np.arange(0, 360, 1.0))
err = {k: [] for k in ('gradient', 'MFD p=1', 'MFD p=2', 'D8')}
for phi in phis:
    z = s*(np.cos(phi)*xx + np.sin(phi)*yy)          # uphill direction = phi
    true = phi + np.pi                               # flow direction
    for name, f in (('gradient', grad_field(z)), ('MFD p=1', mfd_field(z, 1)), ('MFD p=2', mfd_field(z, 2))):
        vx, vy = f; err[name].append(wrap(np.arctan2(vy[32,32], vx[32,32]) - true))
    k = d8_dir(z)[32,32]; dr, dc = nb[k]
    err['D8'].append(wrap(np.arctan2(dr, dc) - true))
print("PLANE: heading error vs true aspect (degrees), slope 0.1, 360 aspects")
for k, v in err.items():
    d = np.rad2deg(np.array(v)); print(f"  {k:9s} max|err| {np.abs(d).max():5.2f}  rms {np.sqrt((d**2).mean()):5.2f}")

# ---------- 2. cone: azimuthal drift of traced paths ----------
M = 241; c0 = 120; sl = 0.1
yy, xx = np.mgrid[0:M, 0:M]
r = np.hypot(xx-c0, yy-c0); zc = -sl*r               # flows radially outward
fields = {'gradient': grad_field(zc), 'MFD p=1': mfd_field(zc, 1), 'MFD p=2': mfd_field(zc, 2)}
az0 = np.deg2rad(np.arange(0, 360, 1.0)); r0, r1 = 30.0, 110.0
def trace(vx, vy, step=0.25):
    px = c0 + r0*np.cos(az0); py = c0 + r0*np.sin(az0)
    alive = np.ones(az0.size, bool)
    for _ in range(int((r1-r0)/step*2)):
        a = sim.bilin(vx, px, py); b = sim.bilin(vy, px, py); m = np.hypot(a, b); m[m < 1e-12] = np.inf
        px = np.where(alive, px + step*a/m, px); py = np.where(alive, py + step*b/m, py)
        alive &= np.hypot(px-c0, py-c0) < r1
        if not alive.any(): break
    return wrap(np.arctan2(py-c0, px-c0) - az0)
drift = {k: trace(*f) for k, f in fields.items()}
# D8 pointer following from nearest cell
best = d8_dir(zc); drift8 = []
for a in az0:
    cr = int(round(c0 + r0*np.sin(a))); cc = int(round(c0 + r0*np.cos(a)))
    while np.hypot(cr-c0, cc-c0) < r1 and best[cr, cc] >= 0:
        dr, dc = nb[best[cr, cc]]; cr += dr; cc += dc
    drift8.append(wrap(np.arctan2(cr-c0, cc-c0) - a))
drift['D8'] = np.array(drift8)
print("\nCONE: azimuthal drift of a path from r=30 to r=110 (true radial path = 0), 360 starts")
for k, d in drift.items():
    dd = np.rad2deg(d); arc = 110*np.abs(d).max()
    print(f"  {k:9s} max|drift| {np.abs(dd).max():6.2f} deg  rms {np.sqrt((dd**2).mean()):5.2f} deg  (worst lateral miss at r=110: {arc:5.1f} cells)")

# ---------- figure ----------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, v in err.items(): ax[0].plot(np.rad2deg(phis), np.rad2deg(v), label=k)
ax[0].set_xlabel('true aspect (deg)'); ax[0].set_ylabel('heading error (deg)'); ax[0].set_title('tilted plane'); ax[0].legend()
for k, d in drift.items(): ax[1].plot(np.rad2deg(az0), np.rad2deg(d), label=k)
ax[1].set_xlabel('start azimuth (deg)'); ax[1].set_ylabel('azimuthal drift r=30→110 (deg)'); ax[1].set_title('cone, outward flow'); ax[1].legend()
plt.tight_layout(); plt.savefig(os.path.join(_BENCH, "bias_test.png"), dpi=110)
