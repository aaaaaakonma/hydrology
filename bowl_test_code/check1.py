import numpy as np
from scipy.optimize import brentq
from bowl import *
# (a) dry boundary: is the h=0.000 at k=60,90 a time-step artifact? vary dt, look at the mean of the last stretch, not one sample
for k in (60.0, 90.0):
    for dt in (0.02, 0.005, 0.001):
        ts, Vt, Qin, Ev, Qo, Qd = simulate(k, 40, dt=dt)
        hh = np.array([h_of_V(v) for v in Vt[-int(5/dt):]])
        print(f"k={k:.0f} dt={dt}: h last-5-time-units mean {hh.mean():.4f}  min {hh.min():.4f} max {hh.max():.4f}  (predicted {predict(k)[1]:.4f})")
# (b) spilling: weir head puts the level above the spill height, so lake area (and evaporation) is larger than A(h_spill)
print()
for k in (1.0, 1.5):
    f = lambda h: CW*max(h-H_SPILL,0)**1.5 + k*np.interp(h, hs, A) - A_CATCH
    hsol = brentq(f, H_SPILL, H_SPILL+11.9)
    print(f"k={k}: simple formula Qout={A_CATCH-k*A_spill:.0f} | with weir head h={hsol:.3f} Qout={qout(hsol):.0f}")
    ts, Vt, *_r = simulate(k, 400, dt=0.02); Qo = _r[3]
    print(f"      ODE: h={h_of_V(Vt[-1]):.3f} Qout={Qo[-1]:.0f}")
