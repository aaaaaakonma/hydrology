# McDonald & Cordonnier (2026) — Insights & Graftable Mechanisms for Droplet Hydrology

Synthesis of [2026_siggraph_geomorphological_transport.pdf](2026_siggraph_geomorphological_transport.pdf), `geotransport/` (`97e89350`), and `soillib/` (`9b9e0871`), grounded against our current solver state in [FUTURE_WORK.md](FUTURE_WORK.md) and [BLOCKERS.md](BLOCKERS.md).

Provenance follows [GEMINI.md](../GEMINI.md): claims from the paper/code are cited directly; grafts 1–5 in §3 have since been **implemented and verified** in the main eroder ([hybrid_eroder.py](../droplet_hydrology/hybrid_eroder.py); see [HYBRID-RESULT.md](HYBRID-RESULT.md)), while [coupled_eroder.py](../droplet_hydrology/coupled_eroder.py) is retained as the legacy fixed-step baseline.

---

## 1. Where the Two Approaches Complement Each Other

| Capability | McDonald & Cordonnier (`geotransport` / `soillib`) | Our Droplet Hydrology Pipeline |
|---|---|---|
| **Core strength** | Quasi-static stochastic particle quadrature ($\nabla \cdot (\phi \mathbf{v}) = S - R\phi$) + momentum-conserving fluvial/debris erosion | Topological pit-filling (`priority_flood_eps`), depression trees, lake-infill/evaporation (`death_infill_solver.py`), and DAG/centerline extraction |
| **Outputs** | Eulerian fields: `z` (`layers`), `h_f` (`waterHeight`), `h_s` (`mass`), `v_f` (`velocity`), `h_d`, `v_d` | Streamline DAG, discharge $Q$, lake equilibrium levels, sediment infill |
| **Known gaps** | No lakes/pools (§7.3); no centerline/width/DAG extraction; uniform spawning (lists better sampling as future work, §8); `soillib` has bugs in `__normalize_fluvial` | Fixed `step=0.25` px residence-time bias; grid-dependent `inertia` constant; `mfd_field(zf, p=2)` ~0.93° cone error ([BLOCKERS.md](BLOCKERS.md)) |

---

## 2. Core Algorithmic Insights (Paper + Code)

1. **Quasi-static superposition & attenuation (`§5–§6`, Eq. 13–20, `geotransport/path.cu`):**
   - Instead of tracking transient water packets, they solve $\nabla \cdot (\phi \mathbf{v}) = S - R\phi$ by integrating source $S$ and exponential decay $R$ along streamlines: $M_i \leftarrow M_i \exp(-\Delta x\, R / \|\mathbf{v}\|)$.
   - Particles are stateless per step: spawned uniformly, traced until OOB / $M_i < \epsilon$ / `maxage`, accumulated into Eulerian fields, and discarded.
2. **Momentum-conserving erosion (`§4.2`, Eq. 12, `soillib/erosion.cu`):**
   - Depth-averaged momentum $\nabla \cdot (\mathbf{v}\mathbf{v}) = -g\nabla z + \frac{\mu}{\rho}\Delta\mathbf{v} - \frac{\mathbf{v}}{\|\mathbf{v}\|}\frac{\tau}{\rho h}$ transports $\mathbf{v}_f$ directly, producing meanders, braids, and deltas (`§7.3` Fig. 5) and relaxing strict depression routing (`§7.4`)—though lakes/pools are still unmodeled (`§7.3`).
3. **Temporal EMA filtering (`§6`, Eq. 23):**
   - $\phi(t+\Delta t) \leftarrow \beta \phi(t+\Delta t) + (1-\beta)\phi(t)$ with $\beta = 0.1$ suppresses Monte Carlo noise at low sampling ratios ($N/K = 0.125$).

---

## 3. Grafted Mechanisms Implemented in `hybrid_eroder.py` (Verified in [HYBRID-RESULT.md](HYBRID-RESULT.md))

1. **Cell-wall midpoint ray-stepper (`__stepsize` in `geotransport/path.cu` L27–49):**
   - **What:** Given continuous position `pos` and unit direction `d`, compute forward ray intersections `tx, ty` with the current cell's integer walls, clamp to $\sqrt{2}$, and step `0.5 * (tx + ty)`.
   - **Why:** Replaces our fixed `step=0.25` px (`sim.py`, `coupled_eroder.py`), eliminating fixed-step residence-time overcounting and diagonal/axisymmetric step bias without skipping cells.
2. **Entry-only accumulation + deterministic spawn source + anisotropic flux normalization (`geotransport/path.cu` L107–116, L162–168):**
   - **What:** Accumulate `S * att` only on cell transitions (`nind != ind`), add `source[n] * A` deterministically, and normalize by `|v.x * dy| + |v.y * dx|`.
   - **Why:** Eliminates spawn-cell noise/zero-hit holes and converts raw crossing counts into physical water depth $h_f$ / flux.
3. **Sample-count-invariant importance factor (`Q = A * N_cells / N_samples`, `soillib/erosion.cu` L50–54):**
   - **What:** Weight each particle by `(A * N_cells) / N_samples`.
   - **Why:** Decouples particle budget $N_{\text{samples}}$ from grid size $H \times W$ (enabling sub-1 particle/cell per erosion step or multi-pass EMA) while preserving absolute $Q$, $h_f$, and $h_s$ magnitudes.
4. **Physical semi-implicit momentum + depth-dependent Darcy-Weisbach friction (`soillib/erosion.cu` L119–136):**
   - **What:** `speed = (speed + dL * accel) / (1 + dL * (tau + nu))` with `att_v *= exp(-dL * 0.125 * fD / (eps + h_f))`.
   - **Why:** Scales persistence length with physical meter step `dL` and water depth $h_f$ instead of a grid-dependent `inertia` constant.
5. **Coupled steady-state `(v_f, h_f)` fixed-point (`geotransport/example/analytic_error_plot.py` L27–43):**
   - **What:** Maintain Eulerian `v_f` and `h_f` across passes (or iterate Darcy-Weisbach steady velocity $|v| \sim (8 g h_f S / f_D)^{1/3}$).
   - **Why:** Gives local shear stress $(0.125 f_D \rho |v_f|^2 S)^\alpha$ without needing an uncoupled D8/MFD $Q$ surrogate.

---

## 4. Pitfalls & Bugs in `soillib` to Avoid

- **Do not copy `soillib/erosion.cu` L165–166 / L372–373:** `__normalize_fluvial` and `__normalize_debris` hardcode `v = vec2(1.0, 0.0)` (`//!< Velocity [m/s] (FIX)`), breaking anisotropic flux normalization. (`geotransport/path.cu` L162–168 does it correctly.)
- **Do not copy `soillib/erosion_map.cu` L170:** `__grad` calls un-interpolated per-cell one-sided `__glocal` (bilinear interpolation is commented out). Keep our `mfd_field(zf, p=2)` for strict downhill stability on real DEMs ([BLOCKERS.md](BLOCKERS.md)).
- **Do not drop our lake/depression solver:** `soillib` clamps net transfer (`erosion.cu` L527–528) to avoid pits and does not model lakes (`§7.3`). Keep our `priority_flood_eps` + `death_infill_solver.py` lake hydrology.
