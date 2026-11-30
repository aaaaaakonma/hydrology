# Droplet hydrology solver — findings, open questions, quirks

Hand-off document. It is meant to be read cold by a new conversation or a new assistant. Everything the project has established, retracted, or left open is in here.

**Provenance tags used throughout**

| Tag | Meaning |
|---|---|
| `[RUN]` | Computed in the most recent session; code is in `droplet_extraction_code.zip` / `bowl_test_code.zip`. |
| `[EARLIER]` | Reported in an earlier session. Files from that session (`droplet_proof.py`, `droplet_hydrology_proof.md`, result `.txt` files) are **not** available any more. Numbers are as stated in the conversation and were not re-run. |
| `[USER]` | Results the user got from their own sim. Never independently reproduced. |
| `[REASON]` | Reasoning or recollection only. **Not tested. Treat as hypothesis.** |

Nothing here is peer-reviewed. Several of the numbers were tuned after seeing results; those are flagged.

---

## 1. The idea, and the current design

**Origin.** The user runs a droplet-based erosion sim for terrain rendering. Their intuition: droplet paths are continuous curves, so they could give *continuous* rivers (not grid-locked), with discharge, width and depth, and the early "chaotic network search → converged equilibrium" transition could be used as a measurable event.

**Current design (user's decision): a two-pass system.**
1. **Pass 1** — the existing erosion sim runs to equilibrium (terrain is modified).
2. **Pass 2** — terrain is **frozen**; droplets are only a *measurement*. Rain is stratified (one jittered droplet per cell, weight = 1 cell of area), so a droplet count is directly a discharge in "cells of drainage area".
3. Droplet paths are rasterised on a sub-grid, skeletonised into centerlines, and Q is measured along them.
4. Planned downstream layers: splines → width/depth → monotone water surface → lakes as storage nodes → meanders/oxbows as a separate model.

**The pitch in one line:** a heightmap → sub-cell spline centerlines with discharge that only grows downstream, free of the 45° grid bias, for 3D rendering. Whether that is novel or better than the obvious baselines is **unproven** (see §7, §8).

---

## 2. Status at a glance

| Question | Status |
|---|---|
| Do droplet counts converge to drainage area? | Yes on clean analytic terrain `[EARLIER]`; matches MFD/D8 within a few % on Jacksboro `[RUN]` (but see circularity caveat, §4.4) |
| Is plain gradient descent enough on real DEMs? | **No** — fails on filled real DEMs `[RUN]`. Works on smooth synthetic bowl `[RUN]` |
| Is inertia an acceptable fix? | **No** — it biases catchments badly `[RUN]` |
| Does a routing-field-guided droplet work? | Yes: 100 % reach outlets, 98 % agree with D8 outlets `[RUN]` — but it depends on the grid routing |
| Do bundles extract into connected centerlines with monotone Q? | Yes on one DEM, with hand-picked thresholds `[RUN]` |
| Is the 45° bias actually removed? | **Never measured** |
| Width / depth from cross-sections | **Not tested** |
| Lake + storm ODE on the bowl | Works as designed `[RUN]`; one synthetic bowl only |
| Nested/merging lakes, real terrain coupling | **Not tested** |
| Realtime feasibility, GPU | Reasoning only `[REASON]` |
| Novelty / "paper-worthy" | **Unresolved**; core idea has prior art (§8) |

---

## 3. Findings from the latest session `[RUN]`

### 3.1 Test data and setup
- DEM: `matplotlib.cbook.get_sample_data('jacksboro_fault_dem.npz')`, 344×403, `int16`, 236–1076 m, spacing 0.000833°.
- Network access was disabled; OpenTopography/AWS tiles could not be fetched. Only this one real DEM was used.
- Pit-fill: priority-flood with ε = 1e-3 per cell, 8-connected; 8,758 cells raised (6.3 %). All edge cells are outlets.

### 3.2 Stepping rule: inertia is a persistence length, and it biases catchments
Normalized-gradient stepping, 3,000 random droplets, share reaching a border outlet:

| step (cells) | inertia 0 | 0.5 | 0.8 |
|---|---|---|---|
| 1.0 | 4.1 % | 25.7 % | 92.8 % |
| 0.5 | 4.1 % | 9.4 % | 82.7 % |
| 0.25 | 4.1 % | 6.6 % | 56.7 % |

- The controlling quantity is a **persistence length L ≈ step / (1 − inertia)**, not inertia alone. L = 5 cells reaches 97–98 % regardless of step; L = 10 reaches ≈ 100 %.
- Cause (hypothesis, consistent with data): in narrow filled channels the along-channel ramp is ~1e-3 per cell while the walls are ~10 per cell. A normalized step zig-zags between walls and barely progresses; momentum carries it through.
- **Cost:** droplets coast across divides. Exit position vs the D8 outlet for the same start cell (4,000 droplets, step 0.5):

| L (cells) | reached | median |Δ| along border (cells) | p90 | within 3 cells of D8 outlet |
|---|---|---|---|---|
| 2 | 93.2 % | 0.8 | 104.5 | 75.9 % |
| 3 | 98.7 % | 9.1 | 217.1 | 42.8 % |
| 5 | 100 % | 72.9 | 307.2 | 15.5 % |
| 10 | 100 % | 99.6 | 449.6 | 7.6 % |
| 20 | 100 % | 140.7 | 567.5 | 4.6 % |

So the earlier "median Q ratio ≈ 1.0 on big catchments" check `[EARLIER]` could not see this catchment error.

### 3.3 Routing-field-guided droplets (the stepper actually used)
- Build a per-cell direction vector from the filled DEM: weights `max(slope,0)^p` to lower neighbours (MFD-style), averaged to a vector. Bilinearly interpolate it, renormalize, step 0.25 cells. **No inertia.**
- 4,000-droplet test: p = 1 → 67.6 % finish, p = 2 → 84.0 % finish; of those that finish, **97.7 % / 98.3 % exit within 3 cells of the D8 outlet.**
- The unfinished ones were a boundary artifact: 642 stuck droplets, all on the left edge, in 5 distinct cells, ping-ponging because edge cells have no downhill neighbour. Fix: treat a droplet that reaches an edge cell as exited.
- Full run (p = 2, step 0.25, one jittered droplet per cell = 138,632 droplets): **100 % reach an outlet**, 0 capped, 0 stalled, < 20 s in plain numpy.
- **This is no longer a pure "continuous heightmap" solver.** The direction comes from grid routing on the filled DEM; only positions and outputs are continuous.

### 3.4 Occupancy and extraction
- Occupancy on a 4× sub-grid (1376×1612). A droplet is counted once each time it *enters* a different sub-cell; step 0.25 = one sub-cell, so paths are 8-connected. A path that re-enters a sub-cell later is counted again (not quantified, probably minor).
- **Paths coalesce exactly.** A deterministic field makes droplets merge onto the *same* track. The trunk is a single sub-cell wide with counts ≈ 43,500; neighbouring sub-cells have almost nothing. Consequence: you get centerlines and Q, but **no width information at all** from the droplets.
- Pipeline: hysteresis threshold on raw occupancy (low 12, high 48, σ = 0) → skeletonize → prune spurs (8 px, branch tips regrown) → per-pixel flow direction from a 7×7 pooled sum of droplet headings → downstream pointer = best-aligned skeleton neighbour (radius 1, then up to 3 to bridge small breaks) → Q from a cross-section integral → keep Q ≥ 100.
- Q measurement: integrate occupancy across the channel, ±10 sub-px at 0.5 spacing, on a **σ = 1 blurred** copy, gated to samples whose nearest skeleton pixel is within 5 px.

**Final results (σ = 0, prune 8, radius 3, Q blur 1.0, Q ≥ 100):**

| Metric | Value |
|---|---|
| Skeleton pixels draining to a border outlet | 99.2 % |
| Connected components | 102 |
| Interior dead-ends | 75 (66 at Q 100–300; 9 with Q > 1000) |
| Links where Q drops > 10 % going downstream | 0.8 % |
| Links where Q drops > 30 % | 0.1 % |

These final values come from my own end-of-task summary (raw log: `extract_final.log` in the code zip). The tool output was cleared from context before this file was written, so **re-run `extract.py 12 48 100 0.0 8 3 1.0` before quoting them elsewhere.**

Intermediate steps that explain the quirks (all `[RUN]`):
- σ = 1 smoothing before skeletonizing made spurs that *borrowed* the trunk's Q through the gating, producing ~700 fake "dead-ends with huge Q". Not broken rivers.
- Of the dead-ends left at σ = 0, most were pointer-rule failures (a skeleton pixel existed 2–3 px ahead). Radius-3 search fixed most.
- At σ = 0, pointer radius 3, **before** the Q blur: 96.4 % reached the border, 361 interior dead-ends (350 at Q 100–300), 381 components.
- **Q-monotonicity violations were an integrator artifact.** With no blur on the integration copy, about 16 % of links dropped > 10 % even at Q > 10,000, while raw trunk counts were stable to ~1 %. Bilinear sampling of a 1-px spike does not conserve mass at arbitrary angles. Blurring σ = 1 brought violations to ~1 %.
  **This blur was chosen after seeing the problem.** The independent check below is what stops it being a pure fudge.

### 3.5 Accuracy of Q along the skeleton `[RUN]`
Median ratio (p10–p90 where available), reference accumulations computed on the same filled DEM:

| Q bin | Q / MFD (Freeman 1.1) | Q / D8 |
|---|---|---|
| 100–300 | 1.02 [0.72, 1.48] | 0.99 [0.79, 1.17] |
| 300–1000 | 0.98 [0.77, 1.16] | 0.97 [0.82, 1.05] |
| 1000–3000 | 0.97 [0.76, 1.10] | 0.96 [0.79, 1.02] |
| 3000–10000 | 0.98 [0.84, 1.28] | 0.97 [0.85, 1.01] |
| ≥ 10000 | 1.00 [0.91, 1.81] | 0.98 [0.89, 1.01] |

Also: Q ≈ raw-count at the trunk (median 1.00 for ≥ 3,000), but p90 of that ratio is enormous because the skeleton pixel is sometimes 1–2 px off the true 1-px track.

### 3.6 Renders
`render_full.png` (full network, line width ∝ √Q over hillshade) and `render_crop.png` (D8 cells vs droplet centerlines for Q ≥ 100). The droplet lines are smooth continuous bends; D8 is a staircase.
- Width ∝ √Q in the render is a **drawing choice**, not a measurement.
- Ruler-straight segments appear across the two flat filled depressions. They are present in D8 as well. They are an artifact of the ε-ramp in the pit-fill, not a droplet property.

### 3.7 Lake / storm model on a synthetic bowl `[RUN]`
**Bowl:** 257×257, rim radius 100, paraboloid interior, flat playa floor radius 10, one Gaussian notch in the crest (lowest rim at 20, crest 45), outside slopes away at 0.5 per cell. Cell area 1.
- A(floor) = 317, A(spill = 20) = 15,800, V(spill) = 174,062 (area–elevation read from the DEM by flood-fill of the closed basin).
- **Droplet catchment, plain gradient, no inertia, no pit-fill:** all 65,536 droplets terminated (0 capped); 31,599 died in the lake vs 31,397 cells inside the crest (+0.64 %). Smooth analytic surface = easy case.
- **Lake model:** `dV/dt = m·A_catch − k·A(h) − Q_out(h)`, k = evaporation / rainfall (dimensionless aridity), `Q_out = CW·(h − h_spill)^1.5` with CW = 16,000 (arbitrary).
- **Regimes:** dry for k ≥ A_catch/A_floor = 99.0; spilling for k < A_catch/A(spill) = 1.99; partial lake between.
- **Equilibrium vs ODE:** derived level `k·A(h) = A_catch` matches the ODE steady state to ~1e-13 across k = 0.5…150 (when spilling, the derived level includes the weir head). This is the same model solved two ways: it verifies algebra and code, **not** physics.

| k | regime | level h | Q_out |
|---|---|---|---|
| 1.0 | spilling | 20.955 | 14,942 |
| 1.5 | spilling | 20.581 | 7,083 |
| 2.5 | partial | 15.236 | 0 |
| 3 | partial | 12.260 | 0 |
| 5 | partial | 6.478 | 0 |
| 10 | partial | 2.510 | 0 |
| 30 | partial | 0.367 | 0 |
| 60 | partial | 0.0475 | 0 |
| 90 | partial | 0.0073 | 0 |
| ≥ 110 | dry | 0 | 0 |

**Storm test** (start at k = 2.5 equilibrium h = 15.236; rain × 4 for t ∈ [20, 35); downstream spline = pure delay of 8):
- Lake crosses spill at t = 20.75, peaks at h = 22.95, back below spill at 36.82; within 0.05 of equilibrium at t = 74.1.
- Downstream spline active from t = 28.76 to 44.82 (= spill interval + delay).
- Independent solver (`solve_ivp` LSODA) agrees at the peak to 4 decimals. Pointwise max difference is first-order in the step (0.075 at dt = 0.01, halves with dt) and comes from the sharp storm edges.
- Mass closure error 2.4e-9, but this is **true by construction** in my integrator, not evidence.

**Attenuation depends on storm duration** (peak outflow / peak inflow):

| storm duration D | peak level | out/in | share of excess rain spilled |
|---|---|---|---|
| 0.25 | 17.00 | 0 (absorbed) | 0 |
| 0.5 | 18.57 | 0 (absorbed) | 0 |
| 1.0 | 21.17 | 0.162 | 10 % |
| 2.0 | 22.78 | 0.591 | 46 % |
| 5.0 | 22.95 | 0.646 | 70 % |
| 15.0 | 22.95 | 0.646 | 81 % |

Long storms plateau (outflow = inflow − evaporation; 0.646 = (Q_in − E)/Q_in). Rule of thumb for this bowl: it absorbs about (V_spill − V_now) ÷ excess inflow rate before spilling.

---

## 4. Findings from the earlier session

### 4.1 Early design discussion `[EARLIER]` (an outside AI's proposal, then my critique)
Proposal: droplets for hillslopes and incision; path bundles give river identity and Q; splines give geometry; pass-to-pass differences are a "clock" for regimes (search → competition → graded → equilibrium); extract width from `w = a·Q^0.5`; depth from perpendicular cross-sections; braid index from thread count; meander migration by matching splines pass to pass.

My critiques (still stand):
- **Pass difference gives identity and activity, not geometry.** Depth/width come from the mean flow and the actual terrain cross-section.
- **Width inconsistency:** width from `aQ^0.5` and depth from cross-sections can disagree, so the water surface clips banks or floats. Measure both from the cross-section and use the power law only as a prior, or carve to the prescribed width.
- **Braiding does not "fall out for free."** Braids are aggradational (sediment supply > capacity); a sim that only incises toward grade won't produce them without a real deposition regime on low slopes.
- **Meander calibration from probe-noise jitter is calibrating to noise.** A graded droplet sim only deepens. Use a standard kinematic meander model as a separate layer.
- **Fréchet matching is brittle** at bifurcations/confluences.
- **A monotone water surface** (flat across each cross-section, never rising downstream) matters more to the render than meanders.
- Jargon density in that reply overstated its depth; some claims were shaky.

### 4.2 `[USER]` results from the user's own sim (all treated as **unresolved**)
- Mass balance: of 65,536 rain cells, 36,997.7 reached the ocean and 28,538.3 (43.5 %) died in pits or hit the cap (discrepancy 0.000, true by construction).
- Valley cross-section 10 cells from the mouth: Σ droplets = 1,757.7 vs Σ MFD = 10,820.3 (ratio 0.162). The "83.8 % trapped upstream" explanation was **never tested**.
- Analytic V-funnel, 64×64: droplets/D8 errors vs true area at three columns (droplets 56 %, 23 %, 13 % low; D8 73 %, 43 %, 27 % low). A near-constant 450–510 cell deficit suggested a definition or readout problem. The "2× more accurate than D8" claim does not follow (both undercount; MFD absent).
- Diagonal-corner stamping unit test: tests a convention, not correctness.

### 4.3 `[EARLIER]` clean-solver results (from `droplet_proof.py`, now lost)
- Pure steepest descent, no lifetime limit: matched the analytic smooth valley and sharp V to ~0.3 % at every section; no constant offset.
- A step cap reproduced the user's symptom: inertia 0.3 with a 30-step cap killed 80 % of droplets, 100-step cap 61 %; at the cap-100 section the flux was 711 vs true 4,295 (16.6 % — user saw 16.2 %). A 1,000-step cap recovered everything.
- Sharp V crease with a flat bed: 65 % of droplets hit a 10,000-step cap even with no inertia (bouncing across the crease).
- Flux-across-a-line is the fair way to compare methods; reading a single cell is unfair to grid methods.
- On the V: D8 5–30 % high, MFD within ~1 %; on the U: MFD ~8 % low in a narrow window.

### 4.4 `[EARLIER]` real-DEM results (pysheds DEM and Jacksboro), inertia 0.5, 100k droplets, filled
- Reached an outlet: 99.3 % / 92.9 %.
- Median Q ratio to MFD, bins ≥ 1000 cells: 1.00–1.02 / 1.00–1.11.
- Per-cell Spearman vs MFD: droplets 0.31–0.56 / 0.47–0.61; D8 0.10–0.62 / 0.34–0.72. The pre-registered ≥ 0.95 bar was unreachable and was my mistake.
- Noise slope vs droplets/cell: −0.52 / −0.53 (theory −0.5); ≈ 1.4 % at ≥ 1000 droplets/cell.
- Raw, unfilled DEM: ~98 % of droplets never reach an outlet (65 % stall on exactly flat ground, 33 % hit the cap). Integer elevations → huge flats. **Pit-fill is mandatory on real DEMs.**
- The "blurred" per-cell table (ratios 1.2–1.4) was chosen after seeing results and should be discounted.

**Circularity caveat (not previously flagged):** the final stepper in §3.3 is built from MFD-style weights on the filled DEM. Agreement of Q with MFD and D8 on that DEM is therefore partly expected by construction. It shows the pipeline is consistent with grid routing; it does not show the droplets are more accurate than grid routing.

---

## 5. Retractions and corrections log
Statements I made earlier that turned out wrong or overstated. Do not rely on the originals.

| Original claim | Status |
|---|---|
| "Start with pure steepest descent, no inertia" | Wrong on real filled DEMs (87–96 % stuck in the earlier run; ~96 % in this one) |
| "Inertia 0.5 fixes it" | A patch. It's a persistence length and it destroys catchment fidelity (§3.2) |
| Diagonal-fill hypothesis for stalls | Wrong; 4-connected fill changed almost nothing |
| Per-cell Spearman ≥ 0.95 as a pass bar | Unreachable; D8 vs MFD scatter equally |
| "Median Q ≈ MFD means the method works" | Misses catchment error; also partly circular (§4.4) |
| "Dry or salt-flat regime" for lakes | Only exists with a finite flat floor; a continuous bowl always keeps a small lake |
| Spill outflow = `A_catch − k·A(h_spill)` | Ignored weir head; 4–8 % off in the bowl. Use the weir fixed point |
| "Lake gives flood attenuation for free" | Only for storms short relative to the lake's response time |
| Printed storm "lag 13.49" and "peak ratio 0.646" | Lag was an argmax on a plateau (artifact). Ratio is just (inflow−evap)/inflow at saturation |
| Early dead-end counts (~700, many with huge Q) | Skeleton spurs borrowing trunk Q through the gating, not broken rivers |
| Q-monotonicity violations of ~16 % | Integrator artifact (bilinear on a 1-px spike), not droplet noise |
| ODE level `0.000` at k = 60, 90 | Explicit-Euler stiffness at the dry end; converges to predicted with a smaller step |

---

## 6. Quirks and gotchas

**Solver / data**
- Pit-fill ε-ramps are numerically tiny (≈ 1e-3/cell) against channel walls (≈ 10/cell). Any normalized-step follower stalls there. This is the root of most real-DEM trouble.
- Flats and filled depressions produce straight "ruler" paths; the routing across them is arbitrary (equally so for D8).
- Edge cells have no downhill neighbour; a field-guided droplet ping-pongs there unless edge cells count as exits.
- Paths coalesce to a single sub-cell on trunks. Counts there ≈ flux exactly, so raw counts are a better Q than any cross-section integral at trunks; the integral is needed where flow is spread.
- Skeleton pixels can sit 1–2 px off the true 1-px track; Q gating (5 px) can then borrow neighbouring flow near confluences or spurs.
- Heading estimates from pooled sums are unreliable at junctions; the downstream pointer rule is sensitive to this.
- The one-droplet-per-cell stratified spawn gives Q directly in cell units. At 1,000+ droplets per cell of drainage the noise is ~1 %; headwaters are noisy.
- Thresholds (12 / 48 / Q ≥ 100 / spur 8 / radius 3 / blur 1) were chosen on **one** DEM and were not tuned systematically.

**Lake model**
- Evaporation ∝ lake area ⇒ no true dry state without a flat floor.
- Explicit Euler is stiff at the dry boundary and first-order at storm edges. Use an implicit or semi-implicit update for anything real.
- Weir coefficient, time units and the delay-line "spline" are arbitrary.
- Overflow *reduces* downstream Q (evaporation), so the "Q only grows downstream" guarantee breaks across lakes unless it is explicitly handled.

**Process / environment (this assistant's sandbox)**
- Network was disabled; numba not installed; numpy/scipy/skimage/matplotlib available.
- `pkill -f <name>` and `pgrep -f` can match their own shell and kill it; long jobs should be launched with `nohup … &` and polled.
- The user observed earlier runs "stuck" for 8 minutes; flat-V runs where droplets never reach an outlet each burn the full step cap, so cap × droplet count must be bounded.
- Tool outputs get cleared from context; keep logs on disk.

---

## 7. Open questions (roughly in priority order)

1. **Is the 45° bias removed?** Never measured. Needs orientation error on analytic cones/planes (rose diagram) vs D8, MFD, D-infinity, Lea/DEMON, and upsampled D8/MFD. The field-guided stepper inherits MFD weighting, so it may keep some bias.
2. **Does it beat the obvious baseline?** Upsample the DEM 4×, run D8/MFD, fit splines. This is the baseline a reviewer will name first. Not run.
3. **Centerline position and catchment accuracy against ground truth**, not against MFD (which the stepper is built from).
4. **Width and depth.** Droplets give zero width. Test cross-section sampling of the *terrain* along the splines (thalweg, bank break, bankfull depth), and compare to `w = aQ^0.5`. Resolve the width-inconsistency issue (§4.1).
5. **Can plain gradient stepping work on droplet-*eroded* terrain?** Hypothesis: eroded channels are concave with real slope, so no routing field and no persistence length are needed. Needs a real heightmap from the user's sim (or an honest synthetic one).
6. **Does the user's sim modify the heightmap while droplets run?** Phase 0 of the proof doc was designed to answer this; never answered. Moot if the two-pass design is kept, but the pass-1 sim's rules (step cap, kill threshold, inertia) were the likely cause of the 43.5 % loss.
7. **The user's 43.5 % loss and 16.2 % cross-section ratio** are unexplained. Best-supported hypothesis: lifetime/step-cap rules (the clean solver reproduces 16.6 % with a cap-100). A spawn/death histogram would settle it.
8. **Unexplained from the earlier session:** 7 % of Jacksboro droplets hitting the step cap at inertia 0.5; more stalls at higher inertia on pysheds (36 % at 0.9). Possibly obsolete now.
9. **Nested and merging lakes:** ordering, depression hierarchy, merging over shared saddles, and mass/Q bookkeeping. This is the hard part of the lake layer.
10. **Confluence water-surface consistency:** extraction guarantees Q adds up, not that water levels match at junctions.
11. **Flats, lakes and floodplains are 2-D;** a 1-D spline model only covers the in-channel part. Braids are likewise out of scope.
12. **Timescale coupling** of storm dynamics to terrain evolution (morphological acceleration), spill-point incision, breach behaviour, and sediment infill from droplet death. Parked as "hard".
13. **Runtime-edit story:** re-tracing only the affected catchment and incrementally updating the graph. Not designed.
14. **Performance:** CPU numba/Rust and GPU versions are untested. Estimates in §9 are reasoning only.
15. **Novelty and venue.** Not established (§8). Whether any real-time or engine literature covers the combined system has **not been searched**.
16. **Robustness:** only one steep DEM. Nothing on flat, braided, meandering, or arid terrain; no parameter sensitivity study.

---

## 8. Prior art found (web search, titles/claims as seen in search snippets)
- **Lea (1992)**, rolling-ball / aspect-driven kinematic routing: continuous direction, no dispersion.
- **DEMON (Costa-Cabral & Burges, 1994)**, extends Lea with flow tubes.
- **Tarboton (1997), D-infinity:** written partly because Lea/DEMON could give counter-intuitive directions; reduces grid bias.
- **Orlandini et al. (2003)**, path-based methods for nondispersive drainage directions on grid DEMs.
- A review commented that Lea and Costa-Cabral/Burges compute along non-grid-bound pathways but present results as grid networks. That presentation gap is the one slot this project occupies.
- **Peytavie et al. 2019, *Procedural Riverscapes*** (graphics): derives a river network from a heightfield via slope/drainage analysis and carves beds. I did not read how its network extraction compares.
- **Génevaux et al. 2013** (hydrology-based procedural terrain) appeared in results; not examined.
- `[REASON]` Cordonnier et al. on routing through depressions (linear-complexity) — recalled, **not verified**.
- Particle tracking / Monte Carlo transport is standard in groundwater and sediment work `[REASON]`.

**Honest read:** continuous-path routing is not new. What may be new is the combination: frozen terrain + weighted stratified spawns + paths as the output + skeleton → spline with Q + lake storage nodes. That depends entirely on the benchmark in §9.

---

## 9. Plan and parked ideas

**Next steps (suggested order)**
1. **Analytic benchmark** (cheap, decisive): orientation-bias rose diagrams; catchment-area error vs analytic truth; centerline position error vs upsampled-D8 + spline fit; D-inf and Lea/DEMON as extra baselines; runtime.
2. **Cross-section width/depth** along the extracted splines on the same DEM.
3. **Cascade-of-lakes test:** 2–3 bowls in series plus one pair merging over a saddle. Check ordering and mass balance.
4. **Plain-gradient on eroded terrain** (needs the user's heightmap).
5. Couple the lake nodes to the extracted network; add monotone water surface and junction rules.
6. Real-time/engine literature search before using any "bleeding edge" language.

**Parked ideas**
- Probe noise (random correlated storm multiplier per pass) to keep paths exploring at grade; pass differences then measure "reorganization sensitivity".
- Knickpoint tracking from the incision-rate front along matched centerlines.
- Regime classification A–D per branch (search → competition → graded → equilibrium).
- Oxbow detection: neck width < ~2w, loop survives as an unmatched zero-occupancy curve → standing water → crescent lake. Meanders via a standard kinematic model on the splines.
- Evaporation-balance lake equilibrium and dynamic storm model as an event layer (cheap enough for realtime by reasoning; not timed).
- GPU: droplets are independent on frozen terrain; read-only field in a texture; integer atomics for occupancy; persistent threads for variable path lengths; warp-level aggregation for trunk contention; 4× sub-grid memory (≈ 1 GB int32 at 4k×4k). `[REASON]` only.
- Sediment per droplet → lake infill rate / lake lifetime.
- Drawing width ∝ √Q is for visualisation only until width is measured.

**Ground rules for a weaker assistant** (from the original proof doc, still sensible): fix pass/fail criteria before running; forbidden shortcuts = smoothing Q before comparing, dropping outlier cells, raising N until it passes, fitting a scale factor, comparing different arrays; **three failed approaches → write `BLOCKERS.md` and stop**; don't state a cause without a test (label it a hypothesis); log what is verified vs assumed.

---

## 10. File inventory and reproduction

In `/mnt/user-data/outputs/` at time of writing:

| File | Contents |
|---|---|
| `droplet_extraction_code.zip` | `sim.py` (DEM load, pit-fill, inertia solver), `ref.py` (D8 pointers, helpers), `diag4.py` (`mfd_field`), `sim2.py` (field-guided solver with occupancy + headings), `extract.py`, `final.py`, `qtable.py`, `extract_final.log` |
| `bowl_test_code.zip` | `bowl.py`, `check1.py` (dry-boundary + weir fixed point), `check2.py` (Euler convergence), `check3.py` (storm duration), `storm.py`, `figs.py` |
| `render_full.png`, `render_crop.png` | Network renders |
| `fig_bowl.png`, `fig_storm.png` | Bowl equilibrium sweep and storm hydrograph |
| `droplet_hydrology_findings.md` | This file |

**Not available any more:** `droplet_hydrology_proof.md`, `droplet_proof.py`, `run_funnel.py`, `run_flat.py`, `results_*.txt` (earlier session).

**Reproduce the extraction run:** unpack the zip; `python3 sim2.py` (writes `occ_field.npz`); `python3 extract.py 12 48 100 0.0 8 3 1.0`; `python3 final.py`. Argument order for `extract.py`: LOW HIGH QMIN SIGMA PRUNE RADIUS QBLUR.
**Reproduce the bowl:** `python3 bowl.py`, `python3 storm.py`, `python3 check1.py`, `python3 check3.py`, `python3 figs.py`.