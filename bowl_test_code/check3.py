import numpy as np
from bowl import *
K = 2.5; MULT = 4.0; T0 = 20.0
V0 = float(np.interp(predict(K)[1], hs, V))
print("storm duration -> peak outflow / peak storm inflow, centroid lag (outflow vs excess inflow), spilled volume / excess rain volume")
for D in (0.25, 0.5, 1.0, 2.0, 5.0, 15.0):
    storm = lambda t, D=D: MULT if T0 <= t < T0+D else 1.0
    ts, Vt, Qin, Ev, Qo, Qd = simulate(K, 140, dt=0.005, rain=storm, V0=V0)
    dt = ts[1]-ts[0]; ex_in = np.maximum(Qin - A_CATCH, 0)
    spilled = Qo.sum()*dt; excess = ex_in.sum()*dt
    cen_in = (ts*ex_in).sum()/ex_in.sum(); cen_out = (ts*Qo).sum()/max(Qo.sum(), 1e-9) if Qo.sum() > 0 else float('nan')
    print(f" D={D:5.2f}: peak out/in {Qo.max()/Qin.max():.3f} | peak level {h_of_V(Vt).max():.2f} | lag {cen_out-cen_in:6.2f} | spilled {spilled:9.0f} = {spilled/excess:.2f} of excess rain volume")
