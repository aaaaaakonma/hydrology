import numpy as np, time
from scipy import ndimage as ndi

# ------------------------------------------------------------ terrain: bowl with one notch in the rim
N = 257; c = 128; R = 100.0; RF = 10.0
H_FLOOR, H_SPILL, H_RIM, W_NOTCH = 0.0, 20.0, 45.0, 0.12
def make_terrain():
    Y, X = np.mgrid[0:N, 0:N].astype(float)
    dx, dy = X-c, Y-c; r = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    zrim = H_RIM - (H_RIM-H_SPILL)*np.exp(-(th/W_NOTCH)**2)        # crest height by angle; lowest at th=0
    s = np.clip((r-RF)/(R-RF), 0, 1)
    z_in = H_FLOOR + (zrim-H_FLOOR)*s**2                           # paraboloid bowl, flat floor for r<RF
    z_out = zrim - 0.5*(r-R)                                       # outside the crest everything drains away
    return np.where(r <= R, z_in, z_out), r
z, r = make_terrain()
inside = r < R

# ------------------------------------------------------------ area-elevation curve of the closed basin from the DEM
hs = np.arange(H_FLOOR, H_SPILL+12.0001, 0.05)
A = np.zeros_like(hs)
for i, h in enumerate(hs):
    lab, _ = ndi.label((z <= h+1e-9) & inside)
    A[i] = (lab == lab[c, c]).sum()
V = np.concatenate([[0], np.cumsum(0.5*(A[1:]+A[:-1])*np.diff(hs))])   # V(h): volume above the floor
A_spill = np.interp(H_SPILL, hs, A); A_flat = A[0]
print(f"A(floor)={A_flat:.0f}  A(spill)={A_spill:.0f}  V(spill)={np.interp(H_SPILL, hs, V):.0f}")

# ------------------------------------------------------------ catchment from frozen droplets (plain gradient, no inertia, no pit-fill)
def droplets(step=0.25, maxsteps=6000, seed=0):
    gy, gx = np.gradient(z)
    def bil(F, x, y):
        x0 = np.clip(np.floor(x).astype(int), 0, N-2); y0 = np.clip(np.floor(y).astype(int), 0, N-2)
        fx = x-x0; fy = y-y0
        return F[y0,x0]*(1-fx)*(1-fy)+F[y0,x0+1]*fx*(1-fy)+F[y0+1,x0]*(1-fx)*fy+F[y0+1,x0+1]*fx*fy
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N]
    px = np.clip((xx+rng.uniform(-.5,.5,(N,N))).ravel(), 0, N-1); py = np.clip((yy+rng.uniform(-.5,.5,(N,N))).ravel(), 0, N-1)
    ids = np.arange(px.size); fate = np.zeros(px.size, np.int8)   # 1 lake, 2 exited, 3 capped/stalled
    for t in range(maxsteps+1):
        zz = bil(z, px, py); rr = np.hypot(px-c, py-c)
        lake = (rr < R) & (zz <= H_SPILL)
        out = (px <= 0.5) | (px >= N-1.5) | (py <= 0.5) | (py >= N-1.5)
        done = lake | out
        fate[ids[lake]] = 1; fate[ids[out & ~lake]] = 2
        k = ~done; ids, px, py = ids[k], px[k], py[k]
        if ids.size == 0 or t == maxsteps: break
        a = bil(gx, px, py); b = bil(gy, px, py); m = np.hypot(a, b); st = m < 1e-12; m[st] = np.inf
        px = px - step*a/m; py = py - step*b/m
    fate[ids] = 3
    return fate
t0 = time.time(); fate = droplets()
A_catch_drop = float((fate == 1).sum()); A_catch_truth = float(inside.sum())
print(f"droplets: died in lake {A_catch_drop:.0f}, exited {(fate==2).sum()}, capped {(fate==3).sum()}  ({time.time()-t0:.0f}s)")
print(f"A_catch: droplets {A_catch_drop:.0f} vs cells inside crest {A_catch_truth:.0f}  ratio {A_catch_drop/A_catch_truth:.4f}")
A_CATCH = A_catch_truth       # ODE uses the exact count; the droplet number is reported separately

# ------------------------------------------------------------ lake model: dV/dt = m*P*A_catch - E*A(h) - Qout(h)
Vspill = np.interp(H_SPILL, hs, V)
def h_of_V(v): return np.interp(v, V, hs)
def A_of_V(v): return np.interp(h_of_V(v), hs, A)
CW = 16000.0                                  # weir coefficient: Qout = CW*(h-h_spill)^1.5
def qout(h): return CW*max(h-H_SPILL, 0.0)**1.5
def simulate(k, T, dt=0.01, rain=lambda t: 1.0, V0=0.0, tau=8.0):
    n = int(T/dt); Vv = V0
    ts = np.arange(n)*dt; Vt = np.zeros(n); Qin = np.zeros(n); Ev = np.zeros(n); Qo = np.zeros(n)
    for i in range(n):
        h = h_of_V(Vv); a = np.interp(h, hs, A)
        q_in = rain(ts[i])*A_CATCH; q_o = qout(h)
        e = min(k*a, max(Vv/dt + q_in - q_o, 0.0))     # can't evaporate more than exists (dry-floor regime)
        Vv += dt*(q_in - e - q_o)
        Vt[i], Qin[i], Ev[i], Qo[i] = Vv, q_in, e, q_o
    sh = int(tau/dt); Qdown = np.concatenate([np.zeros(sh), Qo[:-sh]]) if sh else Qo
    return ts, Vt, Qin, Ev, Qo, Qdown
def predict(k):
    k_dry, k_spill = A_CATCH/A_flat, A_CATCH/A_spill
    if k >= k_dry: return 'dry', H_FLOOR, 0.0
    if k >= k_spill:
        ha = hs[hs <= H_SPILL]; f = k*A[:len(ha)] - A_CATCH
        return 'partial', float(np.interp(0, f, ha)), 0.0
    return 'spilling', H_SPILL, A_CATCH - k*A_spill
print(f"\npredicted thresholds: dry above k={A_CATCH/A_flat:.1f}, spilling below k={A_CATCH/A_spill:.2f}")

if __name__ == '__main__':
    print("\n k      regime    predicted h   ODE h (t=400)   predicted Qout   ODE Qout")
    sweep = []
    for k in [1.0, 1.5, 2.5, 3, 5, 10, 30, 60, 90, 110, 150]:
        reg, hp, qp = predict(k)
        ts, Vt, Qin, Ev, Qo, Qd = simulate(k, 400, dt=0.02)
        hf = h_of_V(Vt[-1]); qf = Qo[-1]
        sweep.append((k, reg, hp, hf, qp, qf))
        print(f"{k:6.1f}  {reg:8s}  {hp:9.3f}   {hf:9.3f}       {qp:10.0f}      {qf:10.0f}")
    import pickle; pickle.dump(dict(sweep=sweep, hs=hs, A=A, V=V, fate=fate, z=z, A_catch=A_CATCH, A_drop=A_catch_drop), open('res.pkl','wb'))
