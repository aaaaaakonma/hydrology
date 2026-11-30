import numpy as np, pickle, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from bowl import *
S = pickle.load(open('storm.pkl','rb'))
def predict_w(k):
    reg, hp, qp = predict(k)
    if reg != 'spilling': return reg, hp, qp
    f = lambda h: CW*max(h-H_SPILL,0)**1.5 + k*np.interp(h, hs, A) - A_CATCH
    h = brentq(f, H_SPILL, H_SPILL+11.9); return reg, h, qout(h)
ks = [0.5, 1.0, 1.5, 2.5, 3, 5, 10, 30, 60, 90, 110, 150]; ode = []
for k in ks:
    dt, T = (0.001, 40) if k >= 50 else (0.02, 400)
    _, Vt, *_ = simulate(k, T, dt=dt); ode.append(float(np.mean([h_of_V(v) for v in Vt[-int(5/dt):]])))
pred = [predict_w(k)[1] for k in ks]
print("max |predicted - ODE| level over the sweep:", max(abs(a-b) for a, b in zip(pred, ode)))

fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
ls = matplotlib.colors.LightSource(315, 45); ax[0].imshow(ls.hillshade(z, vert_exag=3), cmap='gray', vmin=.3, vmax=1.05)
fa = np.where(fate.reshape(N, N) == 1, 1.0, np.nan); ax[0].imshow(fa, cmap='Blues', vmin=0, vmax=2.2, alpha=0.35)
for h, col in [(2.5,'#9ecae1'),(6.5,'#6baed6'),(12.3,'#3182bd'),(15.2,'#08519c'),(20,'#d62728')]:
    ax[0].contour((z <= h) & inside, levels=[0.5], colors=col, linewidths=1.4)
ax[0].set_title('droplet catchment (blue) + lake extents; red = spill level'); ax[0].axis('off'); ax[0].title.set_fontsize(9)
a1 = ax[1]; a1.plot(hs, A, color='#1f77b4', label='A(h) lake area'); a1.set_xlabel('lake level h'); a1.set_ylabel('area (cells)')
a2 = a1.twinx(); a2.plot(hs, V, color='#ff7f0e', label='V(h)'); a2.set_ylabel('volume')
a1.axvline(H_SPILL, color='r', ls='--'); a1.axhline(A_CATCH/1.99, color='gray', ls=':'); a1.set_title('area/volume–elevation from the DEM (flat playa floor gives A(0)=317)', fontsize=9)
a1.legend(loc='upper left'); a2.legend(loc='lower right')
b = ax[2]; kk = np.array(ks)
b.axvspan(0.4, A_CATCH/A_spill, color='#d62728', alpha=.12); b.axvspan(A_CATCH/A_spill, A_CATCH/A_flat, color='#1f77b4', alpha=.10); b.axvspan(A_CATCH/A_flat, 200, color='#bbbbbb', alpha=.3)
b.plot(kk, pred, 'k-', label='derived: kA(h)=A_catch (weir-corrected when spilling)'); b.plot(kk, ode, 'o', mfc='none', ms=9, color='tab:orange', label='ODE steady state')
b.set_xscale('log'); b.set_yscale('symlog', linthresh=0.01); b.set_xlim(0.4, 200); b.set_ylim(0, 30); b.set_xlabel('aridity k = evaporation / rainfall'); b.set_ylabel('equilibrium level h'); b.legend(fontsize=8, loc='upper right')
b.text(0.45, 9, 'spilling', color='#d62728'); b.text(4, 0.03, 'partial lake'); b.text(110, 3, 'dry')
b.set_title('equilibrium level vs aridity', fontsize=9); plt.tight_layout(); plt.savefig('fig_bowl.png', dpi=75); plt.close()

ts = S['ts']; fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
ax[0].plot(ts, S['Qin'], label='rain inflow  Q_in'); ax[0].plot(ts, S['Ev'], label='evaporation'); ax[0].legend(); ax[0].set_ylabel('area-rate')
ax[1].plot(ts, S['Qo'], label='spill outflow (lake)'); ax[1].plot(ts, S['Qd'], '--', label='downstream spline, delayed 8'); ax[1].legend(); ax[1].set_ylabel('area-rate')
ax[2].plot(ts, S['ht'], color='k'); ax[2].axhline(H_SPILL, color='r', ls='--', label='spill height'); ax[2].axhline(S['h_eq'], color='gray', ls=':', label='pre-storm equilibrium'); ax[2].legend(); ax[2].set_ylabel('lake level'); ax[2].set_xlabel('time'); ax[2].set_xlim(0, 100)
ax[0].set_title('storm x4 for t in [20,35): lake rises, spills, attenuates the peak, relaxes'); plt.tight_layout(); plt.savefig('fig_storm.png', dpi=75); plt.close()
