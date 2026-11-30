import numpy as np, pickle
from scipy.integrate import solve_ivp
from bowl import *

K = 2.5; MULT = 4.0; T0, T1 = 20.0, 35.0; TAU = 8.0; T = 250.0
storm = lambda t: MULT if T0 <= t < T1 else 1.0
reg, h_eq, _ = predict(K); V0 = float(np.interp(h_eq, hs, V))
print(f"start: regime={reg}, equilibrium level {h_eq:.3f} (spill at {H_SPILL}); storm x{MULT:.0f} rain for t in [{T0},{T1})")
ts, Vt, Qin, Ev, Qo, Qd = simulate(K, T, dt=0.01, rain=storm, V0=V0, tau=TAU)
ht = h_of_V(Vt); dt = 0.01

# --- independent check: scipy LSODA on the same ODE (storm edges as breakpoints)
def rhs(t, y):
    h = h_of_V(y[0]); return [storm(t)*A_CATCH - K*np.interp(h, hs, A) - qout(h)]
segs = [(0, T0), (T0, T1), (T1, T)]; y = [V0]; tt = [np.array([0.0])]; yy = [np.array([V0])]
for a, b in segs:
    s = solve_ivp(rhs, (a, b), y, method='LSODA', rtol=1e-9, atol=1e-6, t_eval=np.linspace(a, b, int((b-a)*100)+1)); y = [s.y[0, -1]]; tt.append(s.t); yy.append(s.y[0])
tt = np.concatenate(tt); yy = np.concatenate(yy)
href = h_of_V(np.interp(ts, tt, yy))
print(f"independent solver (LSODA) vs my Euler: max |dh| = {np.abs(href-ht).max():.5f}   (lake level range {ht.min():.2f}..{ht.max():.2f})")

# --- mass closure (true by construction for my integrator; reported for completeness)
inflow = Qin.sum()*dt; evap = Ev.sum()*dt; outf = Qo.sum()*dt
print(f"mass: in {inflow:.4g}  evap {evap:.4g}  out {outf:.4g}  dV {Vt[-1]-V0:.4g}  closure error {inflow-evap-outf-(Vt[-1]-V0):.2e}")

# --- hydrograph metrics
spill_on = ht > H_SPILL
t_on = ts[spill_on][0]; t_off = ts[spill_on][-1]
ip_in, ip_out = np.argmax(Qin), np.argmax(Qo)
print(f"lake crosses spill at t={t_on:.2f}, peak level {ht.max():.2f} at t={ts[np.argmax(ht)]:.2f}, back below spill at t={t_off:.2f}")
print(f"inflow peak {Qin.max():.0f} (storm excess over baseline {Qin.max()-A_CATCH:.0f}); outflow peak {Qo.max():.0f} at t={ts[ip_out]:.2f}  -> peak ratio out/in {Qo.max()/Qin.max():.3f}, lag {ts[ip_out]-T0:.2f} after storm start")
act = ts[Qd > 1.0]; print(f"downstream spline active from t={act[0]:.2f} to t={act[-1]:.2f}  (delay {TAU})")
rec = ts[(ts > T1) & (np.abs(ht-h_eq) < 0.05)][0]; print(f"level back within 0.05 of equilibrium at t={rec:.1f}  ({rec-T1:.1f} after storm end)")
pickle.dump(dict(ts=ts, ht=ht, Qin=Qin, Ev=Ev, Qo=Qo, Qd=Qd, h_eq=h_eq), open('storm.pkl','wb'))
