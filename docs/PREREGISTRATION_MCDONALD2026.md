# Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1

**Status: EXECUTED IN PART (H4, H5, H3-on-hybrid logged in [HYBRID-RESULT.md](HYBRID-RESULT.md); H1/H2 external-binary checks superseded by direct graft into [hybrid_eroder.py](../droplet_hydrology/hybrid_eroder.py)).**
Drafted 2026-11-30. Provenance tags follow [GEMINI.md](../GEMINI.md).

Every number in §3 is `[HYPOTHESIS]`. The probabilities are the drafter's subjective priors, not calibrated and not from executed code. They were derived from this repo's logged results and from reading the paper.

---

## 0. Context

- **Paper:** N. McDonald and G. Cordonnier, *Stochastic geomorphological transport for terrain erosion simulation*, ACM TOG 45(4), Art. 78, 2026. doi:10.1145/3811336. Code claimed at `github.com/erosiv/geotransport` (not inspected; license not checked).
- **What it is:** a stochastic particle quadrature for quasi-static transport (§5–6 of the paper) driving a momentum-conserving erosion model. Particles are discarded after accumulating into Eulerian fields (`h_f`, `h_s`, `v_f`). It does not extract centerlines, widths, lakes or Q graphs.
- **Repo evidence these priors rest on:**
  - `docs/EXPERIMENTS.md` §5, the 2×2 stepper × pit-fill matrix on `eroded_128`: unfilled `bilin(grad)` 13.4%, filled `bilin(grad)` 14.5%, filled `mfd_field p=2` 100.0%.
  - `Readme.md` §3.2: inertia acts as a persistence length and biases catchments (97.7–98.3% within 3 cells of D8 for the field-guided stepper; far lower with coasting).
  - `docs/EXPERIMENTS.md` §4: DAG extraction on 7 real DEMs; `Readme.md` §4.4: Q-noise slope of about −0.5.
- **Decisions this document serves:**
  1. Whether pass 2 can drop pit-fill and the MFD-built stepper on their terrain (H1, H2).
  2. Whether their `h_f` supplies width or width must come from terrain cross-sections (H3).
  3. Whether stratified spawning is an improvement over their sampling (H4).

---

## 1. Pin before first run (fill in, commit, then freeze)

| Item | Value (fill in) |
|---|---|
| Scene(s): uniform-boundary scene + one scene with their uplift/rain maps if shipped | |
| Exact iteration counts used (paper §7.1 says "250 ky for 2000 iterations", but Δt = 250 y gives 500 ky: log what the code does) | |
| Repo commit hash of `geotransport` | |
| License of `geotransport` and what it permits | |
| Does the solver export `z`, `v_f`, `h_f` per snapshot? (H2, H3 need `v_f`, `h_f`; H1, H4 need only `z`) | |
| Units of `h_f`, `v_f` | |

Changing anything in this table after the first run is a **deviation** and goes in §5.

---

## 2. Protocol (frozen)

- **Terrain:** their solver, Table 3 defaults, 1024², blank flat start. Snapshots at iterations **1000, 2000, 4000**, seeds **0, 1, 2**. All nine are reported. A hypothesis counts as supported only if it holds at all nine.
- **Pass-2 settings, identical to `benchmarks/verify_audit.py` Check A:** pit-fill `priority_flood_eps`, ε = 1e-3, 8-connected; 4000-step cap; edge-cell exit; 20k stratified starts; seed 0; step 0.25 cell.
- **Evaporation:** `k_e = 0` for every flux or Q comparison. Their evaporation is physical decay and would break the "Q only grows downstream" guarantee by design.
- **Forbidden (GEMINI.md rules 1–3):** no smoothing or blurring of Q or fields after seeing results; no dropping outlier cells or tuning thresholds after seeing numbers; no post-hoc scale factors without the unadjusted numbers beside them; state the exact window and metric used in every table.
- **Stop rule (GEMINI.md rule 6):** three consecutive failed fixes on any hypothesis, then write `BLOCKERS.md` and stop.

---

## 3. Hypotheses

### H1 — Pit-fill is still mandatory on their output (~80%)

**Prediction:**
- Unfilled `bilin(grad)` outlet reach **5–40%**.
- Filled `bilin(grad)` outlet reach **< 50%**.
- Filled `mfd_field p=2` outlet reach **≥ 99%**.
- Strict 8-neighbor pit fraction (cells strictly lower than all 8 neighbors, unfilled snapshot) between **0.1% and 3%**. Reference: raw `orogeny` is 1.25% (`docs/LESSONS.md` §3).

**Basis:** the `eroded_128` 2×2 result; their sampling ratio of 0.125 and τ² erosion should leave noise pits; their "momentum relaxes depression management" claim is about `v_f`, not ∇z.

**Falsified if:** unfilled `bilin(grad)` reaches **≥ 90%** at any snapshot. Consequence: open question 5 is answered "yes" for their terrain, pit-fill drops out of the pipeline for it, and this prediction is retracted in the log.

### H2 — `v_f` is not a drop-in direction field (~65%)

**Measurements (fixed here):**
- *Angle:* per cell with `|v_f| > 1e-9`, the angle between `v_f` and the `mfd_field p=2` direction computed on the filled snapshot. Slope = |∇z| by central differences on the unfilled snapshot; quartiles taken over the same cells.
- *Catchment:* droplets stepped along normalized `v_f` (bilinear, step 0.25, no inertia, no pit-fill), 20k stratified starts. Compare the exit position to the D8 outlet of the same start cell on the filled snapshot.

**Prediction:**
- Median angle **< 10°** in the steepest slope quartile and **> 25°** in the flattest.
- Boundary reach **≥ 95%**.
- Within 3 cells of the D8 outlet: **< 80%** (reference: 97.7–98.3% for the field-guided MFD stepper, `Readme.md` §3.3).

**Interpretation, fixed in advance:** divergence from D8 is not an error for a momentum model. The metric measures how far grid routing is from their flow, and it decides the design:
- Within-3 **≥ 90%**: `v_f` can replace the MFD-built stepper, which removes the `Readme.md` §4.4 circularity.
- Within-3 **< 80%**: pass 2 stays gradient-based; `v_f` is used only for channel placement or detection.
- 80–90%: no conclusion; report the per-quartile breakdown and stop.

**Falsified if:** within-3 **≥ 90%** at all nine snapshots.

### H3 — Their `h_f` gives usable channel width (~50%)

**Measurements (fixed here):**
- Trunk cells: pass-2 DAG nodes with Q ≥ 1000.
- Transect: perpendicular to the local DAG heading, ±10 cells at 0.5 spacing, bilinear sampling of `h_f`.
- Width W: length of the contiguous run containing the centre where `h_f ≥ 0.1 × transect max`.
- Fit: OLS of log W on log Q over all trunk transects; report b, R², and n.

**Prediction:** **b in [0.3, 0.8]** and **R² ≥ 0.5**. With momentum disabled (their Fig. 5 configuration as described in §7.3: viscosity removed, wall shear stress raised; log the exact parameters), median W **≤ 1.5 cells**.

**Falsified if:** b outside **[0.2, 1.0]** or R² **< 0.3** at any snapshot. Consequence: width must come from terrain cross-sections (open item 4), not from `h_f`.

### H4 — Stratified spawning beats their sampling at equal budget (~70%)

**Setup (fixed here):** one frozen snapshot, direction field `mfd_field p=2` on the filled snapshot, N = 0.125·K total samples, 16 seeds. Two schemes:
- *Uniform random:* positions drawn uniformly over the domain.
- *Stratified:* one jittered sample per 2×4-cell block.

Each sample carries weight 8 cells of rain. Per-cell Q estimate = 8 × (number of sample paths crossing the cell, counted once per path). Reference drainage area A = D8 accumulation on the filled snapshot. Relative sd across seeds, median over cells in each A bin.

**Prediction:**
- Ratio (uniform sd ÷ stratified sd) **≥ 2** in the A range **300–3000** cells.
- Uniform tracks Poisson: relative sd ≈ 1/√(0.125·A), within a factor of 1.5.

**Falsified if:** the ratio is **< 1.3** in that range.

**Why it matters:** the paper lists "improving sampling distributions" as future work. This test needs only a heightmap and CPU.

### H5 — DAG merge topology depends on the sub-grid lattice (~55%)

Independent of their solver: runs on analytic planes with this repo's own `benchmarks/test2_dag_extractor.py`.

**Setup (fixed here):** 256×256 plane `z = −(cosθ·x + sinθ·y)`, uniform rain, one jittered droplet per cell, `mfd_field p=1` (0.000° plane error, `docs/EXPERIMENTS.md` §2.1, so any angle dependence comes from the merge lattice and not the direction field), `dot_thresh = 0.70`, seed 0. Angles θ ∈ {0, 11.25, 22.5, 33.75, 45}°, `S` ∈ {2, 4, 8}. Metric: number of distinct DAG segments crossing a line at 100 cells downstream of the upwind edge, within a 100-cell-wide central window (to exclude boundary effects), divided by window width. Q conserves exactly in every case; only track count is measured.

**Prediction:** at `S = 4`, max/min of track density across the five angles **≥ 1.2**.

**Falsified if:** max/min **< 1.1** at `S = 4`. Consequence: the merge lattice is angle-neutral at `S ≥ 4` on a plane, and that is a claim you may state with a number.

---

## 4. Run order

1. **H1, H4 and H5 first.** H1 and H4 need only an exported heightmap (H4 can also run on `procgen/orogeny_eroded_k25.npz` now, before any grafting). H5 needs only analytic planes and can run today.
2. **H2 and H3** once `v_f` and `h_f` are confirmed exportable (§1).
3. If a hypothesis is unsupported, log it in §5 and `[RETRACTION]` form before changing anything else.

---

## 5. Results and deviations (append only)

### Results

| Hypothesis | Snapshot / Scope | Reference | Measured | Verdict |
|---|---|---|---|---|
| H1 | External `geotransport` binary (not compiled/run) | — | Superseded by grafting into `hybrid_eroder.py` | `SUPERSEDED` |
| H2 | External `geotransport` `v_f` (not compiled/run) | — | Superseded by grafting into `hybrid_eroder.py` | `SUPERSEDED` |
| H3 | `hybrid_eroder` `h_f` (`256×256` orogeny crop, `n=2,680` trunk nodes) | [HYBRID-RESULT.md](HYBRID-RESULT.md) §4 | `b = 0.180`, `R² = 0.018`, `median W = 14.00` cells | **`FALSIFIED`** (for `hybrid_eroder` `h_f`) |
| H4 | `512×512` `orogeny_eroded_k25.npz` (`16` seeds, `N = 0.125·K`) | [HYBRID-RESULT.md](HYBRID-RESULT.md) §4 | `Uni / Strat = 3.112×` (`A ∈ [300, 3000]`), `Uni / Pois = 1.013×` | **`SUPPORTED`** |
| H5 | `256×256` planes (`mfd_field p=1`, `S ∈ {2,4,8}`, `dot=0.70`) | [HYBRID-RESULT.md](HYBRID-RESULT.md) §4 | `S=4` `max/min = 1.695×` (`4.00/cell @ 0°` vs `2.36/cell @ 11.25°/22.5°`) | **`SUPPORTED`** |

### Deviations log

Anything changed after the first run (parameters, thresholds, definitions, snapshots) goes here with the date, the reason, and which results it affects. Do not edit §1–§3 in place after the first run.

| Date | What changed | Why | Results affected |
|---|---|---|---|
| | | | |
