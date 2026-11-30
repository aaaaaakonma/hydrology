import numpy as np
from scipy.integrate import solve_ivp
from bowl import *
K=2.5; MULT=4.0; T0,T1=20.0,35.0; T=80.0
storm = lambda t: MULT if T0<=t<T1 else 1.0
V0 = float(np.interp(predict(K)[1], hs, V))
def rhs(t, y):
    h = h_of_V(y[0]); return [storm(t)*A_CATCH - K*np.interp(h, hs, A) - qout(h)]
y=[V0]; tt=[]; yy=[]
for a,b in [(0,T0),(T0,T1),(T1,T)]:
    s = solve_ivp(rhs,(a,b),y,method='LSODA',rtol=1e-10,atol=1e-7,t_eval=np.linspace(a,b,int((b-a)*100)+1)); y=[s.y[0,-1]]; tt.append(s.t); yy.append(s.y[0])
tt=np.concatenate(tt); yy=np.concatenate(yy); ref = h_of_V(yy)
print("Euler step size -> max |dh| vs LSODA, and level at t=33.5")
for dt in (0.02, 0.01, 0.005, 0.0025, 0.00125):
    ts, Vt, *_ = simulate(K, T, dt=dt, rain=storm, V0=V0)
    ht = h_of_V(Vt); r = h_of_V(np.interp(ts, tt, yy))
    print(f"  dt={dt:<8} max|dh|={np.abs(ht-r).max():.5f}   h(33.5)={ht[int(33.5/dt)]:.4f}  (LSODA {h_of_V(np.interp(33.5,tt,yy)):.4f})")
