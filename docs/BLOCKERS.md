# Blockers Log (Per [GEMINI.md](../GEMINI.md) Rule #6)

## Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs

### Status: **STOPPED after 3 failed approaches (`[RUN]`)**

### Problem Statement
`mfd_field(zf, p=2)` achieves `99.2%–100.0%` outlet reach and `98.8%–99.3%` D8 agreement on pit-filled real DEMs (`jacksboro`, `ot_badlands`, `ot_meander`, `canyon_az`, `meander_ms`, `fan_nv`), and `0.000°` angular error on planes at `p=1`, **but** exhibits `1.6568°` max error (`0.3745°` rms) at `p=1` and `0.9282°` max error (`0.5568°` rms) at `p=2` on a smooth radial cone ($z = 200 - r$, $r \in [10, 50]$) due to $1$ vs $\sqrt{2}$ neighbor chord lengths.

---

### The 3 Failed Approaches & Evidence

1. **Attempt 1 — Decoupled `Horn 3×3` + $(\hat{g} \cdot \hat{u}_i)_+^p$ ([test5_horn_decoupled.py](../benchmarks/test5_horn_decoupled.py))**
   - **Result `[RUN]`:** Cone max error dropped to `0.0303°` (`rms = 0.0050°`) at `p=1`, and `p=1` was shown to be algebraically identical to `Horn 3×3` itself (`max diff = 2.54e-14°`).
   - **Failure mode:** On pit-filled real DEMs (`zf`, `eps=1e-3`), exit rates collapsed to **`6.1%` (`jacksboro`), `4.8%` (`ot_badlands`), `12.8%` (`ot_meander`)**. Linear stencils average `+10 m` uphill canyon walls with `1e-3 m` pit-fill ramps, bouncing droplets across walls until step cap.

2. **Attempt 2 — Equal-Radius `r = 1` Bilinear `mfd_field` ([test6_r1_mfd_field.py](../benchmarks/test6_r1_mfd_field.py))**
   - **Result `[RUN]`:** Cone error stayed high (`1.3723°` at `p=1`, `0.7784°` at `p=2`).
   - **Failure mode:** Bilinear diagonal interpolation at `(±1/√2, ±1/√2)` introduces its own curvature bias on cones AND blends steep `+10 m` cardinal valley walls into diagonal pit-fill paths (`priority_flood_eps` is 8-connected), creating `1.95%–8.98%` `wsum == 0` dead cells (`15.0%–25.3%` pure exit; even with 8-neighbor fallback, worse than `mfd_field p=2` on all 3 DEMs).

3. **Attempt 3 — Hybrid `Horn 3×3` (when downhill & `dot > 0.5` with `MFD`) + `mfd_field p=2` Fallback ([test7_hybrid_horn_mfd.py](../benchmarks/test7_hybrid_horn_mfd.py))**
   - **Result `[RUN]`:** Cone hit `0.0303°` (`100%` `Horn`), **but** real-DEM exit dropped to **`96.6%` (`jacksboro`), `88.7%` (`ot_badlands`), `74.9%` (`ot_meander`)**, `V-crease (5:1)` stalled at `34.5%` exit, and `ot_meander` DAG exit collapsed from `95.43%` to **`53.88%`** (`cycles = 0.056%`).
   - **Failure mode:** `dot(Horn, MFD) > 0.5` still allows opposing banks to point `45°` inward toward the same channel centerline, creating multi-sub-cell **limit-cycle oscillations** that never trigger zero-velocity stagnation (`m < 1e-6`) or single-cell dwell checks.

---

### Underlying Formulation Diagnosis (Why Patches Fail)
- **Monotone upwind rectification vs. signed central differentiation:**
  `mfd_field(zf, p)` only samples strictly downhill neighbors (`max(zf - sh, 0)`), giving a discrete **downhill Lyapunov invariant** (`zf` decreases along the graph, blocking channel-wall bounce). Any signed linear stencil (`Horn 3×3`, `np.gradient`) mixes uphill banks with downhill beds, breaking monotonicity on narrow channels and filled flats (`1e-3` vs `10`). Any bilinear sub-cell elevation sample on a diagonal mixes adjacent cardinal banks into diagonal channels.
- **Implication going forward:**
  - Accept `mfd_field(zf, p=2)`'s `~0.93°` max (`0.56°` rms) curved-surface error as the price of strict downhill stability on arbitrary real DEMs—against `+17.93°` for `4× D8`, the remaining gain is not worth the real-DEM reliability cost, and `mfd_field(zf, p=2)` already hits `99.2%–100.0%` per-droplet exit (`99.99%` on `ot_meander` per-droplet with `elev_progress` D8 fallback, and `100.000%` `reaches_edge` / `0` dead-ends on the `ot_meander` DAG with the `sec4_repeat` D8 fallback).
  - Alternatively, if curved-hillslope isotropy `< 0.1°` is ever truly needed, do **not** mix `Horn` and `mfd_field` on a raw elevation gate; test a **strictly continuous upwind / triangle-facet gradient** (such as Tarboton's `D-inf` continuous facet angle $\theta$ per cell—which uses 8 triangular facets with no cross-wall mixing and no $\sqrt{2}$ chord asymmetry!) or keep `mfd_field(zf, p=2)` directly.
