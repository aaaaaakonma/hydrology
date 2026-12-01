# Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned

This document records pre-registered hypotheses, exact `[RUN]` verification results, falsified claims (`[RETRACTION]`), and architectural takeaways from testing the original prototype codebase (`bowl_test_code/` and `droplet_extraction_code__1_/`) and the benchmark suite in [benchmarks/](../benchmarks/). It follows the provenance and rigor standards in [GEMINI.md](../GEMINI.md). (Historical references to `Readme.md` in §1 below refer to the original baseline hand-off document prior to its rewrite as the project README.)

---

## 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)

### 1.1 Environment & Reproducibility `[RUN]`
- **Bowl suite** (`bowl.py`, `storm.py`, `check1.py`, `check2.py`, `check3.py`, `figs.py`): all 6 scripts exited `0` in an isolated scratch directory and reproduced the original hand-off §3.7 (`A(floor)=317`, `A(spill)=15800`, `V(spill)=174062`, `31,599` lake droplets vs `31,397` interior cells = `1.0064`, `0` capped, `max |predicted - ODE| = 3.6948e-13`; `storm.py` closure error `4.53e-09`; `check2.py` Euler `max|dh|` halving from `0.14948` at `dt=0.02` to `0.00938` at `dt=0.00125`).
- **Droplet field tests** (`diag4.py`, `sim2.py`): exited `0` and matched the original hand-off (`diag4.py`: `p=1.0` reached `0.676` / `within3=0.977`, `p=2.0` reached `0.840` / `within3=0.983`; `sim2.py`: `344×403 = 138,632` cells, `8,758` filled (`6.32%`), `[1.0, 0.0, 0.0]` outlet/cap/stall in `33s`, `occ.max() = 43,496`).
- **Not run:** `extract.py`, `final.py`, `qtable.py` (`ModuleNotFoundError: No module named 'skimage'` in base Python 3.13); audited by inspection alongside `extract_final.log`.

### 1.2 Code Audit Findings (Verified by Inspection & Targeted Runs)
1. **Undocumented `max3x3` window in `final.py`:** `final.py` divides `Q` by `ndi.maximum_filter(mfd, 3)` and `ndi.maximum_filter(d8, 3)`, which was omitted from the original hand-off §3.5's table header. Near confluences, comparing a tributary pixel against an adjacent trunk's `3×3` max depresses `p10`; on `Q ≥ 10,000`, coalesced droplets vs dispersed MFD inflate `p90` (`1.81`).
2. **Default parameter mismatch in `extract.py`:** `SIGMA` defaults to `0.5` when run with no CLI args, whereas the logged reproduction requires passing `0.0` explicitly (`extract.py 12 48 100 0.0 8 3 1.0`).
3. **Periodic border wrap in `extract.py` diagnostics:** `nbc` uses `np.roll`, wrapping opposite DEM edges together in the printed `endpoints`/`junction px` summary (does not affect the saved graph).
4. **Edge-spawn droplets excluded from `occ` in `sim2.py`:** `at_edge` droplets exit before `pend = [last.copy()]`, omitting ~1.5k border cells from `occ`.
5. **Bowl droplet count typo in `Readme.md`:** `N = 257` gives `66,049` droplets (`31,599 + 34,450`), not `65,536`. The `+0.64%` overcount vs `inside.sum()` comes from central-difference `np.gradient` across the sharp ridge at `r = R`.
6. **Cause of dry-end explicit Euler stiffness in `bowl.py`:** Because `z_in ~ (r - RF)^2`, `A(h) - A_flat ~ sqrt(h)` so `dA/dV` blows up near `h = 0`, bounded only by the `dh = 0.05` lookup spacing (`k * dA/dV ~ 900` at `k = 90`, forcing `dt < ~0.0022` for explicit Euler).

---

## 2. Orientation Bias & Readout Artifact Verification

### 2.1 `mfd_field` Analytic Plane & Cone Check `[RUN]`
Tested `diag4.mfd_field` across $\theta \in [0^\circ, 45^\circ]$ on plane $z = -(\cos\theta\,x + \sin\theta\,y)$ and cone $z = 200 - r$ ($r \in [10, 50]$):
- **Plane `max|err|`:** `p=1.0` → **`0.000000°`**; `p=1.1` → `0.333263°`; `p=2.0` → **`0.787317°`**.
- **Cone `max|err|` (`rms`):** `p=1.0` → `1.6568°` (`0.3745°`); `p=2.0` → `0.9282°` (`0.5568°`).
- **Mechanism correction `[RETRACTION]`:** The note claiming `p=1` is exact because *"the antipodal terms cancel"* is slightly misstated—`np.maximum(slope, 0)` zeros out all uphill neighbors, so no opposing antipodal pair is active. Instead, for any $\theta \notin 45^\circ\mathbb{Z}$, the downhill half-plane contains one vector from each of the 4 antipodal pairs $\{\pm\mathbf{e}_1,\dots,\pm\mathbf{e}_4\}$; since $(-\mathbf{e}_k)(-\mathbf{e}_k)^T = \mathbf{e}_k\mathbf{e}_k^T$, the half-sum second moment is identically $\frac{1}{2}\cdot 4I = 2I$, giving $\sum_{\text{down}}(\mathbf{u}\cdot\mathbf{e}_k)\mathbf{e}_k = 2\mathbf{u}$. On curved terrain (the cone), diagonal chords of length $\sqrt{2}$ sample curvature differently from cardinal chords of length `1`, reintroducing `~1°–1.7°` error.

### 2.2 Hidden 45° Bias in `occ` + `extract.py` `Q` Readout `[RUN]`
Tested `1,000` straight-line droplets (`step=0.25`, `S=4`, `c != last` stamping, `gaussian_filter(occ, 1.0)`, `0.5`-spaced normal integral):

| Angle | `coalesced` `Q_meas` (ratio) | `jittered_1px` `Q_meas` (ratio) |
|---|---|---|
| `0.0°` | `1000.0` (`1.000`) | `1000.0` (`1.000`) |
| `15.0°` | `1002.3` (`1.002`) | `970.6` (`0.971`) |
| `22.5°` | `1070.3` (`1.070`) | `933.7` (`0.934`) |
| `30.0°` | `892.6` (`0.893`) | `915.2` (`0.915`) |
| `45.0°` | **`706.9` (`0.707`)** | `923.0` (`0.923`) |

**Lesson:** Even with an unbiased `mfd_field` stepper, `c != last` sub-cell stamping + `sigma=1.0` cross-section integration introduces a **-29.3% undercount at 45°** (`1000 / √2`) on coalesced tracks (and `-7.7%` on uncoalesced tracks due to simultaneous `x`/`y` crossings), plus `0.71×–1.07×` staircase oscillation along curves.

---

## 3. Experiment 1 — Analytic Baseline Shootout (`benchmarks/test1_analytic_shootout.py`)

### Pre-Registered Hypotheses
1. `4×` upsampled `D8` will still lock to `0°/45°` facets on smooth slopes.
2. Droplets will beat `MFD` (`30–45` cells) and `D-inf` (`12–18` cells on `1×` plane) on point-source non-dispersion.
3. On uniform-rain curved valleys, `4× D-inf` will match `mfd_field` within `~0.1–0.2` cells; on steep (`20:1`) off-axis V-creases, `bilin(grad)` will bounce/stall while `mfd_field` exhibits `~0.2–0.4` cell crease zig-zag.

### Results `[RUN]`
**Part A — Point-source dispersion (`22.5°` plane at `L=100`, cone $z=200-r$ at `r=65`):**

| Method | Plane `width90` | Plane `angle_err` | Cone `spread90` | Cone `mean_err` |
|---|---|---|---|---|
| `1× D8` | `0.00` cells | `-2.61°` | `0.00°` | `+17.89°` |
| `4× D8` | `0.00` cells | `+2.15°` | `0.03°` | **`+17.93°`** |
| `1× MFD (p=1.1)` | `24.69` cells | `+0.22°` | `40.07°` (`45.45` cells) | `-0.75°` |
| `1× D-inf` | `14.31` cells | `+4.06°` | `19.11°` (`21.68` cells) | `+5.93°` |
| `4× D-inf` | `6.83` cells | `+4.03°` | `9.71°` (`11.02` cells) | `+6.94°` |
| `bilin(grad)` | `0.00` cells | `+0.00°` | `0.00°` | `-0.04°` |
| `mfd_field p=1` | `0.00` cells | `+0.00°` | `0.00°` | `-0.44°` |
| `mfd_field p=2` | `0.00` cells | `+0.00°` | `0.00°` | `-0.08°` |

**Part B — Uniform-rain off-axis curved valley (`22.5°`, `mean_err / rmse` in coarse cells):**

| Method | `U-valley (5:1)` | `V-crease (5:1)` | `V-crease (20:1)` |
|---|---|---|---|
| `1× D8` | `1.219 / 1.574` | `0.747 / 2.925` | `1.283 / 4.919` |
| `1× MFD` | `1.075 / 1.199` | `0.308 / 0.488` | `0.322 / 0.503` |
| `1× D-inf` | `1.160 / 1.335` | `0.381 / 0.650` | `0.470 / 0.847` |
| `4× D8` | `1.205 / 1.551` | `0.256 / 0.332` | `0.377 / 0.781` |
| `4× D-inf` | `1.101 / 1.236` | `0.272 / 0.387` | `0.339 / 0.510` |
| `bilin(grad)` | `1.091 / 1.183` (`100%` exit) | **`0.069 / 0.083`** (`100%` exit) | STALLED (`19.9%` exit) |
| `mfd_field p=1` | `1.087 / 1.195` (`100%` exit) | **STALLED** (`end_s=38.1`, `32.1%` exit) | STALLED (`3.6%` exit) |
| `mfd_field p=2` | `1.072 / 1.163` (`100%` exit) | **STALLED** (`end_s=38.5`, `32.1%` exit) | STALLED (`3.9%` exit) |

### Verification & Retractions
- **Confirmed:** `4× D8` stays facet-locked (`+17.93°` on cone); on smooth `U-valley`, `4× D-inf` matches `mfd_field` (`1.101` vs `1.072`).
- **Geometric non-dispersion caveat:** On point sources (`width90 = 0.00` cells) and divergent cones/fans (`spread90 = 0.00°` vs `40.07°` for `1× MFD` and `9.71°` for `4× D-inf`), single-thread non-dispersion is a **design requirement of a 1D vector DAG** (to extract sharp channel centerlines without grid diffusion), **not** a physical realism win over MFD—real alluvial fans distribute flow.
- **Test 1A plane row cannot measure `mfd_field` orientation bias `[RUN]`:** `22.5°` (like `0°` and `45°`) is a mirror-symmetry axis of the 8-neighbor stencil, so transverse weights cancel identically for any `p` (`+0.000°` in Test 1A). A $\theta$-sweep on the Test 1A plane (`benchmarks/verify_audit.py` Check B, `L=100`, `seed=0`) confirms `mfd_field p=2` gives `+0.000°` at `0°`, `22.5°`, `45°`, while peaking at **`-0.773°`** (`11.25°`) and **`+0.773°`** (`33.75°`), matching §2.1's `0.787°` max plane scan (vs `1× D8` `±15.07°`, `1× MFD` `-0.17°..+0.50°`, `1× D-inf` `0.00°..+4.06°`, `mfd_field p=1` `0.000°`). §2.1 is therefore the real orientation-bias evidence.
- **`[RETRACTION]` Hypothesis on `mfd_field` crease stability:** Predicted `mfd_field` would survive `5:1` V-creases while `bilin(grad)` would fail first. In fact, on an unfilled `5:1` off-axis V-crease, `mfd_field` stalled (`wsum == 0` when all 8 grid neighbors sat on the V-walls), whereas central-difference `bilin(grad)` exited `100%` with `0.069` cell error (`4×` better than `4× D8`/`4× D-inf`). At `20:1`, all three droplet steppers stalled without pit-fill.

---

## 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)

### Pre-Registered Hypotheses
1. Replacing `occ -> skeletonize -> sigma=1` with direct sub-cell DAG merging (`S=4`, `dot > 0.7`) on `mfd_field(zf, p=2)` will drop dead-ends `75 → 0`, cycles `0.05% → 0.00%`, and `Q<0.9` monotonicity drops `0.81% → 0.00%`.
2. Runtime on Jacksboro will drop from `~33s` to `~5–10s`, with `D8` outlet agreement `≥ 97%`.
3. On OpenTopography `COP30` float DEMs (`360×360`), DAG extraction will run in `< 3s` with `0` dead-ends and `≥ 97%` `D8` agreement.

### Results `[RUN]`

| DEM | Source / Regime | Time | `cycles` | `reaches_edge` | `dead_int (all / Q≥100)` | `mono<0.9` | `D8_agree≤3` *(consistency)* | `Q/D8 (1×1)` (`Q≥3000`) |
|---|---|---|---|---|---|---|---|---|
| `jacksboro` (`344×403`) | `cbook` steep ridge | `2.33s` | `0.000%` | `100.00%` | `0 / 0` | `0.000%` | `99.18%` | `1.00` |
| `canyon_az` (`256×256`) | Terrarium canyon | `1.13s` | `0.001%` | `100.00%` | `0 / 0` | `0.001%` | `99.10%` | `0.99` |
| `meander_ms` (`256×256`) | Terrarium floodplain | `1.00s` | `0.002%` | `99.99%` | `0 / 0` | `0.001%` | `98.75%` | `1.00` |
| `fan_nv` (`256×256`) | Terrarium arid fan | `1.13s` | `0.000%` | `100.00%` | `0 / 0` | `0.000%` | `97.71%` | `0.99–1.00` |
| `ot_badlands` (`360×360`) | `COP30` dendritic | `2.29s` | `0.001%` | `100.00%` | `0 / 0` | `0.001%` | `98.77%` | `1.00` |
| `ot_canyon` (`360×360`) | `COP30` Grand Canyon | `2.76s` | `0.000%` | `100.00%` | `0 / 0` | `0.000%` | `99.49%` | `0.98–0.99` |
| `ot_meander` (`360×360`) | `COP30` Miss. River | `10.16s` | `0.008%` | **`95.43%`** | **`2` (`Q=[2,145]`) / `1`** | `0.004%` | `98.98%` | `1.00` |

- **Merge-parameter sensitivity (`benchmarks/verify_audit.py` Check D `[RUN]`, `seed=0`):** Swept `dot_thresh ∈ {0.50, 0.70, 0.85}` at `S=4` and `S ∈ {2, 4, 8}` at `dot_thresh=0.70` across `6` DEMs (`jacksboro`, `canyon_az`, `meander_ms`, `fan_nv`, `ot_badlands`, `ot_canyon`):
  - `dot_thresh` (`0.50 / 0.70 / 0.85` at `S=4`) is invariant across all 6 DEMs (`0/0` dead-ends, `99.99%–100.00%` edge reach, `D8_agree<=3` within `0.01%`).
  - `S=2` is too coarse: `canyon_az` `reaches_edge` drops to `92.29%` (`cycles=0.005%`) and `ot_badlands` `D8_agree<=3` drops to `96.93%`.
  - `S=8` matches or slightly improves `S=4` (`99.97%–100.00%` edge reach, `0/0` dead-ends, `97.69%–99.60%` `D8_agree<=3`) at `~1.7×–1.9×` node count and `~1.4×–2.5×` runtime (`1.82s–4.86s`).
- **`ot_meander` DAG Fallback Verification (`benchmarks/verify_audit.py` Check C `[RUN]`, `S=4`, `dot=0.70`, `seed=0`):**
  - `baseline` (no fallback): `14.30s`, `cycles=0.0078%`, `reaches_edge=95.430%`, `dead_int(all)=2` (`Q=[2.0, 145.0]`), `dead_int(Q>=100)=1`, `D8_agree<=3=98.98%`.
  - `elev_progress` D8 fallback (`hypot(vx,vy) < 1e-9` or `z_next >= z_cur - 1e-12`): reaches `99.99%` exit per droplet (`20k`, `maxsteps=4000`), **but on the DAG** still leaves `cycles=0.0104%`, `reaches_edge=99.930%`, `dead_int(all)=1` (`Q=[1.0]`), `dead_int(Q>=100)=0` (`16.79s`, `D8_agree<=3=99.10%`).
  - `sec4_repeat` D8 fallback (`hypot(vx,vy) < 1e-9` or sub-cell repeat within last 8 sub-cells): **`4.71s`**, **`cycles=0.0000%`**, **`reaches_edge=100.000%`**, **`dead_int(all)=0`**, **`dead_int(Q>=100)=0`**, **`mono<0.9=0.0000%`**, `D8_agree<=3=99.00%`.

### Verification & Lessons
- **Confirmed on 6 of 7 DEMs (and `14×` faster than `sim2.py`):** On Jacksboro, runtime dropped `33s → 2.33s`, dead-ends `75 → 0`, monotonicity drops `0.81% → 0.000%`.
- **Metric caveats:**
  - `D8_agree<=3` measures consistency with the `D8` baseline on `zf` (absence of gross cross-divide drift), **not** independent ground-truth accuracy.
  - `dead_int (Q>=100)` hides small-Q interior terminals (such as `ot_meander`'s `Q=2` dead-end, where `40,983` nodes drained into the 2 terminals while upstream cycle nodes blocked Kahn's `Q` propagation). Always report `dead_int (all)` alongside `dead_int (Q>=100)`.
  - On `fan_nv` (`[3000, 10000)`), `Q/MFD(3×3) = 2.40` while `Q/D8(1×1) = 0.99`, reflecting the DAG's single-thread concentration vs MFD dispersion on divergent fans (a design requirement of a vector centerline DAG, not physical fan accuracy).
- **Verified fix on `ot_meander` `[RUN]`:** On the wide radar-flattened Mississippi River surface in `COP30`, opposing `mfd_field` vectors on adjacent filled cells produced bilinear stagnation (`m < 1e-9`) and loops (`40,983` nodes reaching `2` interior terminals + `3,422` cycle nodes). Adding the §4 sub-cell repeat + stagnation D8 fallback (`sec4_repeat`) cures all loops and dead-ends (`100.000%` `reaches_edge`, `0` dead-ends, `0.0000%` cycles in `4.71s`), outperforming the `elev_progress` fallback on the DAG.

---

## 5. Experiment 3 — Plain Continuous Gradient on Eroded & Float DEMs (`benchmarks/test3_eroded_terrain.py` & `verify_audit.py` Check A)

### Pre-Registered Hypothesis
Plain `bilin(grad)` (no `mfd_field`, no `priority_flood`, no inertia) on a synthetic droplet-eroded float heightmap will beat raw `int16` DEMs (`4.1%` → `70–90%`), but still lose `10–30%` to micro-pits/oscillations; float real DEMs will also remain far below `99%`.

### Results `[RUN]`
**Part 1 — Original `test3_eroded_terrain.py` (`unfilled`, `maxsteps=2000`, strict domain-border exit):**

| Terrain (unfilled, `maxsteps=2000`) | `outlet %` | `cap %` (trapped/oscillating) | `stall %` |
|---|---|---|---|
| `eroded_raw` (`128×128`, 150k erosion droplets) | **`11.1%`** | **`88.9%`** | `0.0%` |
| `jacksboro_raw` (`int16`) | `4.1%` | `94.2%` | `1.7%` |
| `canyon_az_raw` (Terrarium float) | `12.2%` | `87.8%` | `0.0%` |
| `meander_ms_raw` (Terrarium float) | `2.9%` | `97.1%` | `0.0%` |
| `fan_nv_raw` (Terrarium float) | `19.3%` | `80.1%` | `0.6%` |
| `ot_badlands_raw` (`COP30` float) | `2.8%` | `96.7%` | `0.5%` |
| `ot_canyon_raw` (`COP30` float) | `5.8%` | `94.1%` | `0.1%` |
| `ot_meander_raw` (`COP30` float) | `1.5%` | `85.4%` | `13.1%` |

**Part 2 — Unconfounded 2×2 Stepper × Pit-Fill Matrix (`benchmarks/verify_audit.py` Check A `[RUN]`, identical `maxsteps=4000`, edge-cell exit, 20k stratified cells, `seed=0`):**

| Terrain | `unfilled` `bilin(grad)` | `unfilled` `Horn 3×3` | `unfilled` `mfd_field p=2` | `filled` `bilin(grad)` | `filled` `Horn 3×3` | `filled` `mfd_field p=2` |
|---|---|---|---|---|---|---|
| `eroded_128` | `13.4%` | `18.6%` | `13.2%` | `14.5%` | `25.7%` | **`100.0%`** |
| `jacksboro` | `4.7%` | `5.5%` | `4.7%` | `5.0%` | `6.1%` | **`100.0%`** |
| `ot_badlands` | `4.0%` | `4.3%` | `4.0%` | `4.4%` | `4.8%` | **`99.9%`** |
| `ot_meander` | `2.9%` | `3.0%` | `2.8%` | `6.4%` | `12.8%` | **`99.2%`** |

*(Unfilled `mfd_field p=1` matched `p=2` within `0.1%`: `13.6%, 4.7%, 4.1%, 2.8%`; filled `mfd_field p=1` reached `100.0%, 100.0%, 98.4%, 98.8%`.)*

### Verification, `[RETRACTION]` & Separated Lesson
- **`[RETRACTION]` Eroded-terrain magnitude hypothesis falsified:** Predicted `bilin(grad)` on droplet-eroded float terrain would reach `70–90%` outlet (`10–30%` loss). In fact it reached only **`11.1%`** (`88.9%` loss) in `test3` (`13.4%` under the `4000`-step edge-cell protocol). Only the secondary sub-claim—that unfilled float real DEMs stay far below `99%` (`1.5%–19.3%`)—was confirmed.
- **Unconfounded lesson (separating pit-filling from linear-stencil oscillation):** Comparing `test3` (unfilled) against `test5` (filled) was previously confounded by both protocol (`maxsteps=2000` vs `4000`) and missing `mfd_field` on unfilled DEMs. The unconfounded 2×2 matrix above proves **both components are independently required**:
  1. Without pit-filling, `mfd_field p=2` fails as badly as `bilin(grad)` (`2.8%–13.2%` exit)—real pits/flats trap every stepper.
  2. With pit-filling, linear stencils (`bilin(grad)`, `Horn 3×3`) still fail (`4.4%–25.7%` exit) because they mix uphill channel walls with `1e-3` pit-fill ramps and oscillate across channels.
  *(Still pending: testing the user's actual Pass-1 erosion heightmap if its rules prevent deposition pits.)*

---

## 6. Experiment 4 — 3-Bowl Cascade + Saddle Merge (`benchmarks/test4_bowl_cascade.py` & `verify_audit.py` Check E)

### Pre-Registered Hypotheses
1. Flood-fill on the `261×261` DEM recovers `h_saddle ≈ 18.0`, `h_spill_12 ≈ 24.0`, `h_spill_3 ≈ 12.0`; droplet catchments match `D8` within `≤ 1.5%` with `0` stalled droplets.
2. Sub-stepped RK2 ODE matches `brentq` steady states to `< 1e-3` across all regimes (including one-way saddle spill).
3. A storm pulse drives `separate → saddle spill → merge M12 → outer spill into B3 → B3 spill → post-storm un-merge` with mass closure `< 1e-6`, `solve_ivp` peak agreement `< 0.01`, and cascade peak attenuation (`B3_out/total_in < M12_out/M12_in`).

### Results `[RUN]`
- **Thresholds & Catchments:** `h_saddle = 17.80`, `h_spill_12 = 24.05`, `h_spill_3 = 12.00`. Catchments vs D8: `B1 = 8173 vs 8205 (0.39%)`, `B2 = 6683 vs 6679 (0.06%)`, **`B3 = 6925 vs 5876 (17.85%)`**, `stalled = 19`.
- **Scenario A (`k = 0.5 .. 30.0` steady sweep):** `max|dh| <= 3.38e-13` across all 7 aridity values (`merged+spilling` at `0.5, 1.5`; **`B2->B1_saddle_spill`** at `k=3.0` with `h=(16.95, 17.84, 6.06)`; `separate` at `5.5..30.0` down to `h3 = 0.04` with `max|dh| = 7.46e-14`).
- **Scenario B (`k = 8.0`, `5.5×` storm `t ∈ [10, 35)`):**
  - Initial eq `(11.658, 13.341, 1.381)` → `B2->B1` saddle spill `[10.29, 10.43]` → merged `M12` `[10.44, 36.18]` → `M12` outer spill `[12.34, 35.10]` → `B3` outlet spill `[11.89, 35.13]` → un-merge at `t = 36.180` (`|dh| = 0.02580` across one `dt = 0.005` step).
  - **Mass closure:** `rel_err = 4.37e-15` (`in = 5.935e6`, `evap = 5.620e6`, `out = 3.158e5`).
  - **`solve_ivp` (`RK45`) verification:** `peak H12 = 24.751 (diff = 0.0000)`, `peak H3 = 12.921 (diff = 0.0000)`.
  - **Well-posed B3 cascade attenuation check (`verify_audit.py` Check E `[RUN]`):**
    - Standard cascade (`eq`): `Q12_max = 9,391.5`, `q_in3_local_max = 38,087.5`, `B3_total_in_max = 47,479.0`, `Q3_max = 14,137.7`, giving **`B3_out / B3_total_in_max = 0.298`**.
    - Isolated `B3` (no `M12` spill): `Q3_max = 5,549.7` (`B3_out / B3_local_in_max = 0.146`); upstream `M12` spill adds **`+8,588.1` (`2.55×`)** to `B3`'s peak outflow.
    - Empty `B3` control (`V3(0) = 0`, testing "B3 filled first"): `B3` still reaches spill at **`t = 11.89`** before `M12` spills at `t = 12.34` and hits the identical `Q3_max = 14,137.7` (`0.298`), because `B3`'s smaller buffer volume saturates under its own `38,087.5` local storm inflow before `M12` overtops. (Even a short `D = 4` storm from `V3(0) = 0` yields `Q3_max = 13,866.5`, `0.293`.)
    - *(Original ill-posed print: `M12_out / M12_in = 0.115` vs `B3_out / total_in = 0.118`.)*

### Verification & Failures Caught
- **ODE & Merge Hierarchy Passed:** Exact steady-state, dynamic storm merge/un-merge, and `4.37e-15` mass closure across all topological transitions, with `n_sub = 20` completely curing the `k = 30.0` dry-end stiffness.
- **Two Pre-Registered Criteria Failed (and Explained):**
  1. **`B3` catchment mismatch (`17.85%`) & `19` stalls:** `B3`'s sharp perimeter ridge (`+1.18/cell` inside vs `-0.45/cell` outside) caused central-difference `np.gradient` to pull the divide outward by ~1.5–2 cells relative to `D8`, capturing `+1,049` extra rim/flank cells.
  2. **Ill-posed attenuation criterion (`0.118` vs `0.115`):** Comparing `Q3_max / (M12_in + B3_local_in)` against `Q12_max / M12_in` mixed different denominators. Under the well-posed comparison (with vs without upstream `M12` spill, and `Q3_max / B3_total_in_max = 0.298`), `B3` still shows higher relative outflow (`0.298` vs `M12`'s `0.115`, and `+8,588.1` over isolated `B3`) because its smaller basin fills under local rain (`t = 11.89`) before `M12` spills (`t = 12.34`)—verified `[RUN]` even from `V3(0) = 0`.

---

## 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)

### Pre-Registered Hypotheses
1. Decoupled $(\hat{g}\cdot\hat{u}_i)_+^1$ is algebraically identical to $\hat{g}$ (`< 1e-12°` difference).
2. On cone $z = 200 - r$ ($r \in [10, 50]$), Horn 3×3 (and decoupled `p=1`) eliminates chord asymmetry and drops `max|err|` below `0.25°`, while decoupled `p=2` re-adds `~0.79°` ripple.
3. On unfilled `V-crease (5:1)`, Horn 3×3 exits `100%` with `rmse < 0.15` cells.
4. On pit-filled real DEMs (`jacksboro`, `ot_badlands`, `ot_meander`), Horn 3×3 / decoupled will fail (`< 30%` exit) because linear stencils mix `+10 m` uphill walls with `1e-3 m` pit-fill ramps instead of rectifying uphill neighbors like `mfd_field`.

### Results `[RUN]`
- **Identity & Cone ($r \in [10, 50]$):**
  - Plane `max|err|`: `Horn 3×3` = `0.000000°`, `Decoupled p=1` = `0.000000°`, `Decoupled p=2` = `0.787317°`.
  - Cone identity `max|Decoupled p=1 - Horn 3×3|` = **`2.54e-14°`**.
  - Cone `max|err|` (`rms`): `np.gradient` = `0.0613°` (`0.0101°`); **`Horn 3×3` = `0.0303°` (`0.0050°`)**; `Decoupled p=1` = `0.0303°` (`0.0050°`); `Decoupled p=2` = `0.8022°` (`0.5654°`); `mfd_field p=1` = `1.6568°` (`0.3745°`).
- **Unfilled Off-Axis `V-crease` (`22.5°`):**
  - `5:1`: `Horn 3×3` **`rmse = 0.084` (`100.0%` exit)**; `Decoupled p=2` `rmse = 0.168` (`100.0%` exit); `mfd_field p=2` `STALLED` (`32.1%` exit).
  - `20:1`: all stalled (`Horn 3×3` `34.5%` exit, `mfd_field p=2` `3.9%` exit).
- **Pit-Filled Real DEMs (`priority_flood_eps`, `maxsteps = 4000`, 20k stratified cells):**

| DEM | `Horn 3×3` exit% | `Decoupled p=2` exit% | `mfd_field p=2` exit% (`D8_agree≤3`) |
|---|---|---|---|
| `jacksboro` | **`6.1%`** (`93.9%` cap) | **`6.1%`** (`93.9%` cap) | **`100.0%`** (`99.3%`) |
| `ot_badlands` | **`4.8%`** (`95.2%` cap) | **`4.8%`** (`95.2%` cap) | **`99.9%`** (`98.8%`) |
| `ot_meander` | **`12.8%`** (`87.2%` cap) | **`12.7%`** (`87.3%` cap) | **`99.2%`** (`99.0%`) |

### Lesson
Decoupling $(\hat{g}\cdot\hat{u}_i)_+^p$ from Horn 3×3 confirms the cone accuracy gain (`1.66° → 0.0303°`, 55× better than `mfd_field p=1`), **but** is algebraically redundant at `p=1` (`≡ Horn`), degrades accuracy at `p=2`, and fails catastrophically on pit-filled real DEMs (`4.8%–12.8%` exit) for the fundamental reason that linear stencils cannot ignore steep uphill channel walls.

---

## 8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)

### Pre-Registered Hypotheses
1. On planes, `mfd_r1 p=1` remains exact (`< 1e-12°`).
2. On cone $z = 200 - r$ ($r \in [10, 50]$), equal-radius sampling drops `max|err|` from `1.66°` to `< 0.50°`.
3. On unfilled `V-crease (5:1)`, `mfd_r1` still stalls (`< 100%` exit).
4. On pit-filled real DEMs, pure `mfd_r1` hits `wsum == 0` stalls on `1–10%` of cells where the only downhill `zf` neighbor is diagonal between steeper cardinal walls (`> 10%` non-exit).

### Results `[RUN]`
- **Plane & Cone:**
  - Plane `max|err|`: `mfd_r1 p=1.0` = `0.000000°`, `p=2.0` = `0.787317°`.
  - Cone ($r \in [10, 50]$) `max|err|` (`rms`): `mfd_r1 p=1` = **`1.3723°` (`0.3223°`)** vs `mfd_field p=1` `1.6568°` (`0.3745°`); `mfd_r1 p=2` = `0.7784°` (`0.5497°`) vs `mfd_field p=2` `0.9282°` (`0.5568°`).
- **Unfilled `V-crease (5:1)`:** `mfd_r1 p=1 / p=2` exited only `31.8% / 32.1%` (`0.21%` zero-weight cells).
- **Pit-Filled Real DEMs (`priority_flood_eps`, `maxsteps = 4000`, 20k stratified cells):**

| DEM | `zero_cells` (`wsum=0`) | `mfd_r1 p=1/2` pure exit% | `mfd_r1 p=1/2` (+8-nbr fb) exit% | `mfd_field p=2` exit% |
|---|---|---|---|---|
| `jacksboro` | **`1.95%`** | `17.1% / 18.0%` | `100.0% / 90.5%` | **`100.0%`** (`99.3%` D8) |
| `ot_badlands` | **`5.66%`** | `15.0% / 20.7%` | `95.7% / 99.5%` | **`99.9%`** (`98.8%` D8) |
| `ot_meander` | **`8.98%`** | `24.0% / 25.3%` | `96.9% / 97.8%` | **`99.2%`** (`99.0%` D8) |

### Verification & `[RETRACTION]`
- **`[RETRACTION]` Option (a) rejected:** My `< 0.50°` cone prediction was wrong—bilinear interpolation at `(±1/√2, ±1/√2)` introduces its own curvature error (`1.37°` at `p=1`, nowhere near `Horn 3×3`'s `0.0303°`). Worse, sampling bilinearly on diagonals contaminates diagonal pit-fill paths with adjacent cardinal valley walls, producing `1.95%–8.98%` `wsum == 0` cells (`15–25%` exit pure) and degrading exit rates below `mfd_field p=2` even with an 8-neighbor fallback.

---

## 9. Experiment 7 — Hybrid `Horn 3×3` + `mfd_field` Fallback (`benchmarks/test7_hybrid_horn_mfd.py`)

### Pre-Registered Hypotheses
1. On plane and cone ($r \in [10, 50]$), both `gate1` (`0.5`- and `1.0`-step downhill on `zf`) and `gate2` (`gate1` + `dot(Horn, MFD) > 0.5`) select `Horn 3×3` on `100%` of cells (`0.000000°` plane, `0.0303°` max cone).
2. On unfilled `V-crease (5:1)`, `gate1` exits `100%` with `rmse < 0.12` cells.
3. On pit-filled real DEMs (`jacksboro`, `ot_badlands`, `ot_meander`), `gate1` alone may oscillate across narrow channels (`< 95%` exit), while `gate2` reaches `>= 99.5%` exit and `>= 98.5%` D8 agreement.
4. Adding 1-step D8 fallback on stagnation/loops lifts `ot_meander` DAG exit from `95.43%` to `>= 99.9%`.

### Results `[RUN]`
- **Plane & Cone:** `gate1` and `gate2` both selected `Horn` on `100.0%` of cone cells (`0.000000°` plane, `0.0303°` max / `0.0050°` rms cone).
- **Unfilled `V-crease` (`22.5°`):**
  - `5:1`: `hybrid (gate1/gate2)` used `Horn` on `99.2%` of cells, **STALLED** at `end_s = 38.4` (`34.5%` uniform exit) because the `0.8%` crease cells fell back to `mfd_field = 0`.
  - `20:1`: `STALLED` (`8.4%` exit).
- **Pit-Filled Real DEMs (`zf`, `maxsteps = 4000`, 20k stratified cells):**

| DEM | `hybrid gate1` exit% | `hybrid gate2` exit% | `hybrid gate2+D8fb` exit% | `mfd_field p=2` exit% |
|---|---|---|---|---|
| `jacksboro` | `89.3%` (`horn=92.0%`) | `96.6%` (`horn=91.6%`) | `96.6%` (`3.4%` cap) | **`100.0%`** (`99.3%` D8) |
| `ot_badlands` | `85.6%` (`horn=81.3%`) | `88.7%` (`horn=80.4%`) | `88.7%` (`11.3%` cap) | **`99.9%`** (`98.8%` D8) |
| `ot_meander` | `62.9%` (`horn=72.0%`) | `74.9%` (`horn=68.9%`) | `74.9%` (`25.1%` cap) | **`99.2%`** (`99.0%` D8) |

- **`ot_meander` DAG with `hybrid(gate2)+D8fb`:** `reaches_edge = 53.88%`, `cycles = 0.056%`, `dead_int(Q>=100) = 4`, `fb_steps = 3`.
- **Control checks on `ot_meander` (`mfd_field p=2` + D8 fallback):**
  - Per-droplet (`verify_audit.py` Check C `[RUN]`, `elev_progress` D8fb, `20k`, `maxsteps=4000`): `exit = 99.99%`, `cap = 0.01%` (matches prior `99.96%` control).
  - Full DAG (`verify_audit.py` Check C `[RUN]`): `elev_progress` hits `reaches_edge = 99.930%` (`cycles = 0.0104%`, `dead_int(all) = 1` with `Q=[1.0]`), whereas `sec4_repeat` hits **`reaches_edge = 100.000%` (`cycles = 0.0000%`, `dead_int(all) = 0`)**.

### Failure Mode & Blocker Trigger (`GEMINI.md` Rule #6)
- **Hypotheses 2, 3, and 4 failed.** `dot(Horn, MFD) > 0.5` did not prevent opposing channel banks from pointing inward toward the same centerline (`45°` inward still satisfies `dot > 0.5`).
- **Trajectory-trace diagnosis `[RUN]` (`verify_audit.py` Check F):** Among the `5,430 / 21,600` (`25.1%`) capped droplets on `ot_meander`, **`96.8%` never reach `age > 12`** (`max_age_seen` median `1`, `p95 = 3`, median sub-cell transitions `c != alast = 3,988`), and direct trajectory traces confirm closed 4- to 7-sub-cell **limit-cycle oscillations** (e.g., period-4 orbit `(314.411, 12.464) → (314.161, 12.468) → (314.038, 12.685) → (314.288, 12.682) → ...`). Because `c != alast` kept resetting `age = 0`, the DAG dwell fallback (`fb_steps = 3`) missed them and trapped `46.12%` of DAG nodes.
- Because three consecutive attempts (`test5` Decoupled `Horn`, `test6` `r=1` bilinear `mfd_field`, `test7` Hybrid `Horn` + `mfd_field`) failed to improve curved-terrain accuracy without breaking real-DEM reliability, this line of patches is stopped and documented in [BLOCKERS.md](BLOCKERS.md) (against `+17.93°` for `4× D8`, `mfd_field p=2`'s `~0.8–0.9°` cone error is not worth the real-DEM reliability cost).

---

## 10. Overall Synthesis & Next Steps

1. **Direct DAG merging supersedes rasterize-and-skeletonize:** Keep `test2_dag_extractor.py`'s sub-cell polyline merging (`14×` faster, `0` dead-ends on 6/7 DEMs, exact monotone `Q`, no `-29.3%` $45^\circ$ `occ` readout bias), and add the `sec4_repeat` D8 fallback (stagnation + sub-cell repeat), which is verified `[RUN]` on `ot_meander` DAG (`100.000%` `reaches_edge`, `0` dead-ends across all `Q`, `0.0000%` cycles in `4.71s`).
2. **Both pit-filling AND upwind rectification are mandatory:** Unconfounded 2×2 tests show pit-filling alone leaves linear stencils at `4.4%–25.7%` exit, and `mfd_field` alone on unfilled DEMs stalls at `2.8%–13.2%` exit. Only `priority_flood_eps + mfd_field` reaches `99.2%–100.0%`.
3. **Where the real differentiator sits:** A single-thread vector DAG avoids grid dispersion on divergent fans/cones (a geometric requirement for centerline extraction, though real fans distribute flow) and pairs cleanly with `test4`-style hierarchical depression-tree storage nodes (`A(h)/V(h)` + merge/un-merge). *(Note: `D8_agree<=3` measures consistency with the `D8` baseline, not ground-truth accuracy.)*
4. **Remaining unverified pieces:**
   - Terrain cross-section width/depth extraction along the DAG splines vs `w = aQ^0.5`.
   - Running `test3` on a heightmap exported from the user's actual Pass-1 erosion sim.
   - Dynamic storms on real DEMs and Phase-4 geomorphic sediment infill (delta/bed aggradation, lake lifetime).

---

## 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)

### Pre-Registered Hypotheses
1. With zero hardcoded bounding boxes, `build_depression_tree` recovers `test4`'s thresholds (`h_saddle ≈ 17.80`, `h_spill_12 ≈ 24.05`, `h_spill_3 ≈ 12.00`) within `0.10` and matches `priority_flood(..., eps=0)` total fill volume within `< 1e-6`.
2. Across all 7 real DEMs, the sum of root-basin `V_exact_spill` matches `priority_flood(z, eps=0)` fill volume within `< 1e-6` (geometry capacity check at the $k=0$ ceiling).
3. Under pure `k = 2.0`, leaf-level pit-death accounting without micro-pit separation will swallow `> 30%` of hillslope runoff in tiny noise pits.

### Results `[RUN]`
- **Check 1 (`test4` cascade, `1.532s`):** `total_nodes=4`, `leaves=3`, `merges=1`, `roots=2`; recovered `h_saddle = 17.77`, `h_spill_12 = 24.04`, `h_spill_3 = 12.00`; `tree_vol = 92230.1891` vs `priority_flood(eps=0) = 92230.1891` (**`rel_err = 2.11e-14`**).
- **Check 2 (7 real DEMs, open-terrace BFS + ascending Union-Find, `0.0%` raw stalls):**

| DEM | Time (`tree+trace`) | `leaves` | `roots` | `vol_err` vs `PF(eps=0)` | Raw `out / leaf / stall` | `leaf_V` (`p50 / p95 / max`) | `swallowed @ k=2.0` (`@ k=0.5`) |
|---|---|---|---|---|---|---|---|
| `jacksboro` | `2.94s + 2.20s` | `1383` | `939` | `2.77e-13` | `6.1% / 93.9% / 0.0%` | `3.00 / 22.0 / 142` | `0.0%` (`0.0%`) |
| `canyon_az` | `1.25s + 1.26s` | `250` | `188` | `4.50e-13` | `9.5% / 90.5% / 0.0%` | `0.82 / 11.2 / 37` | `0.0%` (`0.0%`) |
| `meander_ms` | `1.54s + 1.02s` | `1673` | `1050` | `5.02e-13` | `3.2% / 96.8% / 0.0%` | `0.06 / 1.1 / 21` | `0.2%` (`0.0%`) |
| `fan_nv` | `1.22s + 3.84s` | `123` | `115` | `1.19e-13` | `17.5% / 82.5% / 0.0%` | `0.53 / 12.9 / 46` | `0.0%` (`0.0%`) |
| `ot_badlands` | `3.05s + 1.35s` | `5396` | `4980` | `1.08e-12` | `2.5% / 97.5% / 0.0%` | `0.13 / 0.9 / 39` | `0.4%` (`0.0%`) |
| `ot_canyon` | `2.51s + 2.95s` | `345` | `245` | `2.18e-13` | `6.2% / 93.8% / 0.0%` | `0.81 / 19.8 / 4148` | `0.0%` (`0.0%`) |
| `ot_meander` | `3.96s + 1.30s` | `8216` | `3913` | `2.10e-13` | `7.9% / 92.0% / 0.0%` | `0.30 / 3.3 / 756` | `1.4%` (`0.0%`) |

### Verification & `[RETRACTION]`
- **Hypotheses 1 & 2 confirmed (`1e-12`–`1e-14` exactness):** An initial bug (`vol_err = 10.9%` on `jacksboro`) where pixels at `z == h_end` were excluded from child `A_spill` before parent integration was caught and fixed in `_build_node_curves`.
- **`[RETRACTION]` Hypothesis 3 falsified at `k = 2.0`:** Leaf-level pit swallowing at `k = 2.0` was only `0.0%–1.4%` (not `>30%`), because most hillslope noise leaves receive enough local drainage (`A_local > 2 * A_spill`) to overflow at `k = 2.0`. The sharp micro-pit arid cliff appears instead at higher aridity (`k = 5.0` on `ot_badlands`, verified in §12).

---

## 12. Experiment 9 — Death Semantics, Death-Informed Infill & Attenuated DAG (`benchmarks/death_infill_solver.py`, `benchmarks/test9_death_informed_hydrology.py`)

### Pre-Registered Hypotheses
1. **Analytic paraboloid bowl (`201×201`, $A(h) = 78.4\pi h$ for $h \le 10$):** Death-informed equilibrium $h_{\text{eq}}$ matches closed-form truth within `<= 0.15`, `Q_out_dag` within `<= 2%`, `FATE_STALL == 0`, and DAG mass closure `< 1e-12`.
2. **Automatic `test4` cascade:** Matches `test4_bowl_cascade.predict_steady` across `k ∈ [0.5, 30.0]` within `<= 0.15` `max|dh|`.
3. **Real DEMs (`fan_nv`, `jacksboro`, `ot_badlands`; `ot_meander` deferred due to wide-floodplain runtime):** Monotonically decreasing `Q_out_dag` and `fill_vol` with increasing $k$, plus $O(M^{-0.5})$ Bernoulli particle-death convergence.

### Results `[RUN]`
- **Check 1 (Analytic Paraboloid Basin, `Catchment: analytic=3217.0, droplet=3326.0 (+3.39%), stalls=0`):**
  - `k = 0.50`: `h_true=10.000, h_eq=10.000` (`|dh|=0.000`), `Q_out_dag=39175.1` vs `Q_out_true=39169.5` (infinite-water `priority_flood`: `40401.0`), `closure_err=0.00e+00`, `spilling`.
  - `k = 1.00`: `h_true=10.000, h_eq=10.000` (`|dh|=0.000`), `Q_out_dag=37949.2` vs `Q_out_true=37938.0`, `closure_err=0.00e+00`, `spilling`.
  - `k = 2.00 / 4.00 / 8.00 / 20.00` (`eq_lake`): `|dh| = 0.225 / 0.072 / 0.017 / 0.002` (from `+3.39%` crest over-capture), `Q_out_dag=37074.0` vs `Q_out_true=37184.0` (`-0.30%`), `closure_err=0.00e+00`, `stalls=0`.
- **Check 2 (Automatic `test4` 3-Bowl Cascade, `CW=16000.0`):**
  - Auto-discovered `B3=0 (6982 vs 6925)`, `B1=1 (8170 vs 8173)`, `B2=2 (6701 vs 6683)`.
  - `max|dh|` vs `test4_bowl_cascade.predict_steady`: `0.018` (`k=0.5`), `0.034` (`k=1.5`), `0.116` (`k=3.0`, one-way `B2->B1` saddle spill `(17.02, 17.83, 6.17)` vs `(16.95, 17.84, 6.06)`), `0.020` (`k=5.5`), `0.019` (`k=8.0`), `0.018` (`k=15.0`), `0.004` (`k=30.0`).
  - `DAG_Qout` vs `eq_Qout`: `61857.6 vs 61855.0` (`k=0.5`), `49326.0 vs 49323.0` (`k=1.5`), exact `46268.0` for `k >= 3.0`.
- **Check 3 (Real DEMs across `k ∈ {0.25, 1.0, 2.5, 5.0, 10.0}`, all `0.0%` `FATE_STALL` and `0.0000%` `cycles`):**
  - **`fan_nv` (`N=65,536`, `inf_vol=444.5`, `raw eps_V=0` / `eps_V=2.0`):**
    - `Q_out_dag`: `99.2% -> 96.5% -> 90.3% -> 75.1% -> 66.7%` (`raw`); `99.3% -> 97.0% -> 91.6% -> 79.4% -> 68.0%` (`eps_V=2.0`).
    - At `k=10.0`: `27.8%–28.2%` of catchment dies in equilibrium/dry sinks (`30.9%–31.0%` of droplets in `FATE_LAKE_EQ`, `fill_vol = 81.1%` raw / `72.5%` noise-resolved).
  - **`jacksboro` (`N=138,632`, `inf_vol=34,124.0`):**
    - `Q_out_dag`: `96.3% -> 86.0% -> 68.6% -> 47.4% -> 22.4%` (`raw`); `97.1% -> 88.8% -> 74.1% -> 54.0% -> 27.3%` (`eps_V=2.0`).
    - At `k=10.0`: `10.9%` sink death + `66.8%` spilling-lake evap (`raw`), `fill_vol = 96.4%` (`93.5%` at `eps_V=2.0`).
  - **`ot_badlands` (`N=129,600`, `inf_vol=1,819.1`):**
    - `raw (eps_V=0)` (`5,396` leaves): `97.3% -> 89.6% -> 76.7% -> 30.6% -> 19.9%` — arid cliff between `k=2.5` and `k=5.0` where **`51.5%` of droplets die in tiny dry micro-pits**.
    - `noise-resolved (eps_V=2.0)` (`116` leaves): `99.8% -> 99.0% -> 97.5% -> 95.1% -> 90.3%`, `fill_vol = 29.0% -> 26.2%` of raw pit-fill.
- **Check 4 (Bernoulli Stochastic Particle Death Convergence, analytic bowl `k=0.5`, `alpha=0.6311`):**
  - Mean relative error across 10 seeds: `M=1`: `0.862%`, `M=4`: `0.613%`, `M=16`: `0.286%`, `M=64`: `0.144%` (halves per `4×` `M`, consistent with $O(1/\sqrt{M})$).

### Caveats & Lessons
- **Hypothesis 1 partial note:** On the `201×201` analytic bowl at `k=2.0`, `|dh|=0.225` slightly exceeded the `0.15` bar due to `mfd_field`'s `+3.39%` over-capture across the smooth crest (`3,326` vs `3,217`); `Q_out_dag` remained within `0.30%` and `|dh|` fell to `0.002` at `k=20.0`.
- **Flat-playa multiplicative `alpha` bias:** On `fan_nv`, local $\varepsilon$-ramps around filled spilling lakes slightly reroute nearby `-80 m` flat-playa paths into those lakes, increasing `Q_in_dag` over the raw estimate so fixed `alpha = Q_out / Q_in` over-evaporates (`Q_out_dag=63,269` vs `eq_Qout=65,060` at `k=1.0`).
- **Deferred:** `ot_meander` (`37.5%` filled wide floodplain) timed out at `k=2.50` in the full multi-`k` sweep (`task-143`, `0.0%` stalls and `0.0002%` cycles completed through `k=1.00`) and was deferred; caching the invariant hillslope DAG across `k` sweeps is the natural optimization.

---

## 13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`)

### Pre-Registered Hypotheses
1. On `ot_badlands` at arid `k = 5.0` (where steady `raw eps_V=0` loses `51.5%` to dry micro-pits), finite-duration storm tree routing (`m_storm=8.0, D=2.0`) recovers `> 85%` of total storm volume at domain outlets without any `eps_V` volume filter.
2. On `test4`'s cascade (`k = 8.0, m_storm = 5.5`), tree storm ODE matches `scipy.integrate.solve_ivp` (`RK45`) peak outflow within `< 0.5%`, absorbing short storms (`D=0.25 -> 0%` spill) while spilling long storms (`D=5.0`).
3. On `fan_nv` (`k = 10.0`), storm pulse (`m_storm=8.0, D=1.0`) flushes `> 90%` of micro-pits (`V <= 2`) while macro-basins buffer according to `V_spill - V_0`.

### Results `[RUN]` (`22.1s`)
- **Check 1 (`ot_badlands`, `k = 5.0`, steady `eq_Qout = 64.8%` / `DAG_Qout = 30.6%`):**
  - `m=4.0, D=1.0`: `out_vol/in_vol = 90.9%`, `micro(V<=2)` spilled `4803/4864` (`98.7%`), `closure = 1.94e-13`.
  - `m=8.0, D=2.0`: `out_vol/in_vol = 95.4%`, `micro(V<=2)` spilled `4864/4864` (`100.0%`), `closure = 4.74e-13`.
  - `m=12.0, D=2.0`: `out_vol/in_vol = 97.0%`, `micro(V<=2)` spilled `4864/4864` (`100.0%`), `closure = 3.15e-13`.
- **Check 2 (`test4` cascade, `k=8.0, m_storm=5.5`):**
  - `D = 0.25 / 1.00`: `M12_spill = 0.0`, `B3_pk_out = 0.0 vs ivp 0.0 (0.000%)`, `closure <= 1.94e-16`.
  - `D = 2.50`: `M12_spill = 142.9`, `B3_pk_out = 7107.3 vs ivp 7125.0 (0.248%)`, `closure = 6.57e-15`.
  - `D = 5.00`: `M12_spill = 26554.4`, `B3_pk_out = 19891.2 vs ivp 19891.0 (0.001%)`, `closure = 1.95e-14`.
- **Check 3 (`fan_nv`, `k=10.0, m_storm=8.0, D=1.0`):** `out_vol/in_vol = 99.1%`, `micro(V<=2)` spilled `86/86` (`100.0%`), `macro(V>2)` absorbed `0/29` (largest root basin has `V_max = 89.0`, so an `8.0`-unit storm overtops even the `V_max = 89.0` playa), `closure = 9.57e-17`.

---

## 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)

### Pre-Registered Hypotheses
1. **Analytic paraboloid bowl (`201×201`):**
   - Terminal (`k=2.0`): `bed_horizontal` holds `h_eq = h_eq0` until `z_bed = h_eq0`, then rises as playa to `h_spill` at `T_fill = V_spill / S_in` within `< 1%`, `max|dh| < 0.25`, sediment closure `< 1e-9`.
   - Spilling hungry-water (`k=0.5`, `c_brune=1.0`): Brune trapping produces starved `Qs_out(t) < S_in` recovering toward `S_in` as `V_rem -> 0`, matching `solve_ivp` within `< 1% max|dV|/V_spill` and `< 1e-9` closure.
2. **`test4` 3-bowl cascade (`k=1.0`):** Cascading Brune trapping releases hungry water (`peak deficit > 50%`, relaxing to `< 15%`), closure `< 1e-9`.
3. **Real & eroded DEM lifetimes (`fan_nv`, `ot_badlands`, `eroded_128`):** Micro-pit (`V <= 2`) median `T_fill` is orders of magnitude shorter than macro-basins.

### Results `[RUN]` (`33.6s`)
- **Check 1 (Analytic Paraboloid Bowl):**
  - **Regime A (`k=2.0` terminal):** `bed_horizontal` gave `h0 = 6.526` (`true 6.531`), `t_plain = 82.5` (`true 82.1`, **`err = 0.49%`**), **`max|dh| = 0.005`**, `Qs_out(t=0 -> end) = (0.0 -> 150.0)`, **`closure = 0.00e+00`**; `infinite_water` falsely stayed at `h0 = 10.000` (`t_plain = nan`, `Qs_out = 125.9 -> 131.4`).
  - **Regime B (`k=0.5` spilling, `c_brune=1.0`):** `V0 = 12314.8 -> V_end = 7.5`, **`solve_ivp max|dV| = 0.089%`**, `eta = (0.793 -> 0.002)`, `Qs_out = (31.1 -> 149.7) / 150.0`, **`closure = 4.04e-16`**.
- **Check 2 (`test4` cascade, `k=1.0`, `c_brune=1.0`):**
  - Hungry-water downstream deficit: **`t=0: 85.3% -> t=125: 23.6% -> end: 0.1%`**, `trapped = 92213.3`, `passed = 180949.2`, **`closure = 8.52e-16`**.
- **Check 3 (Fill Lifetimes `T_fill = V_spill / (0.01 * A_local)`):**
  - `fan_nv` (`115` roots): `micro(V<=2)` `n=86` median `T_fill = 0.39` vs `max macro = 44.8` (**`114.9×`**).
  - `ot_badlands` (`4,980` roots): `micro(V<=2)` `n=4864` median `T_fill = 0.96` vs `max macro = 106.8` (**`111.6×`**).
  - `eroded_128` (`648` roots): `micro(V<=2)` `n=625` median `T_fill = 0.90` vs `max macro = 28.8` (**`31.9×`**).

### Lesson on Sediment-Driven Terminal-to-Spilling Conversion
- Under horizontal bed aggradation (`bed_horizontal`), a strictly endorheic basin (`Q_in < k * A_spill`) fills from `eq_lake` to a rising `dry` playa and converts to `filled_plain` (alluvial bypass) **rather than** a deep `spilling` lake, because raising the bottom does not shrink the outer rim area `A(h_spill)` below `Q_in / k`. Only basins with `Q_in > k * A_spill` (or channelized fan constriction above `h_eq`) enter the Brune hungry-water spilling regime.

---

## 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)

### Pre-Registered Hypotheses & Architecture
- **Couplings implemented (zero thermal relaxation, uniform rain):**
  1. Sea-level & border `outlet_mask` (`z <= sea_level`) in `depression_tree.py` and `death_infill_solver.py`, plus an $O(n_{\text{nodes}})$ single-pass rewrite of `solve_aridity_equilibrium` (fixing an exponential $O(2^{\text{depth}})$ re-solve triggered at `depth = 132` on `1024×1024` `orogeny_raw.npz`).
  2. Coupled stream-power capacity $C_{\text{cap}} = K_{\text{cap}} Q_{\text{coupled}}^{+0.35} S$ paired with particle-density-compensated bedrock detachment $Q_{\text{coupled}}^{-0.5}$ (yielding net $\sim Q^{0.5} S$ incision without $Q^{1.5}$ trunk runaway) and bilinear `2×2` mass-conserving splatting.
  3. Lake trapping & hungry-water scour: closed lakes (`dry`, `eq_lake`) trap `100%` of sediment as shoreline deltas + horizontal bed infill; spilling lakes trap $\eta_{\text{trap}}$ via Brune residence time, attenuate water by $\alpha = Q_{\text{out}}/Q_{\text{in}}$, and release starved hungry water at `spill_out_rc`.
  4. Coastal deltas deposit at `z <= sea_level` capped at `sea_level`.

### Results `[RUN]`
- **Synthetic Dammed Valley (`test12_coupled_eroder.py`, `96×96`):**
  - **Spilling (`k=0.5`, `100k` particles):** `closure = 6.24e-16`; spillway lip incised `20.466 -> 20.104` (`-0.361 m`) and downstream canyon incised **`mean_dz = -2.932 m`**, whereas the uncoupled Lague/Beyer baseline buried the downstream canyon (`+1.573 m`) and dumped `+3.111 m` in the upstream basin (`vs +0.371 m` coupled).
  - **Arid terminal (`k=25.0`, `100k` particles):** `closure = 3.61e-16`; closed lake trapped `317.2` sediment (`deep_floor mean_dz = +0.6703 m`) in epochs 1–2 before transitioning to spilling.
- **`orogeny_raw.npz` `256×256` Crop (`[384:640, 256:512]`, `k=2.5`, `dx=2.0`, `sea_level=0.0`):**
  - `raw_orogeny`: `roots=667`, `micro(V<=2)=500`, `tot_V=16497.4`, `plain_grad exit=7.8% (stall=0.0%)`, `S=4 DAG Q_out=26757 cyc=0.0013% stalls=18`.
  - `uncoupled_240k` (no relaxation): `roots=724`, `micro(V<=2)=594` (`+18.8%` noise pits), `plain_grad exit=11.7% (stall=0.0%)`, `S=4 DAG Q_out=28281 cyc=0.0011% stalls=488` (`27×` more stalls).
  - `coupled_240k` (`160k` particles, `closure=3.59e-16`): `roots=629`, `micro(V<=2)=457` (`-8.6%`), `tot_V=15783.6`, `plain_grad exit=8.4% (stall=1.2% on flat lake beds)`, `S=4 DAG Q_out=26802 cyc=0.0000% stalls=0`, `max_ocean=0.0000`.
- **Full `1024×1024` `procgen/orogeny_raw.npz` (`run_orogeny_coupled.py`, `k=2.5`, `3` epochs × `240k` = `720k` particles, `1146.5s`):**
  - Epoch progression (`closure <= 3.29e-15`): `lakes(sp=6292->6172->6123, cl=381->376->381)`.
  - `roots: 6561 -> 6422`, `micro(V<=2): 5024 -> 4887`, `tot_V: 170467.4 -> 167161.8`, `max_ocean = 0.0000`.
  - `dz ∈ [-14.330, +5.121] m`; `eroded = 23930.3`, `dep(hill=9985.1, lake=6076.3, coast=708.4)`, `exit = 7160.6`, `closure = 1.25e-15`.
  - Saved `procgen/orogeny_eroded_k25.npz` and `procgen/orogeny_eroded_preview.png`.

### Failures Caught & Fixed Along the Way
- **Initial $Q^{1.5}$ trunk runaway & V-crease overshoot (`[RETRACTION]` of naive `m_q=+0.5` capacity):** Multiplying per-particle capacity by $Q^{+0.5}$ without detachment compensation yielded $Q^{1.5}$ trunk erosion (`-49 m` abyss on `dammed_valley`); inversely scaling capacity by $Q^{-0.35}$ starved main rivers (`+1.56 m` burial). Separating capacity ($Q^{+0.35}$) from detachment rate ($Q^{-0.5}$) and guarding `baselevel` resolved both.
- **Exponential merge-tree recursion:** `orogeny_raw.npz` has merge-tree depths up to `132`, causing `solve_aridity_equilibrium` to blow up when sibling spill re-evaluated subtrees recursively; fixed to strict $O(n_{\text{nodes}})$ (`0.50s` on `1024×1024`).

---

## 16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`)

### Audit of Existing `1024×1024` Eroded Output (`procgen/orogeny_eroded_k25.npz`) `[RUN]`
- **1-px `Q_grid` misalignment & deposition/erosion asymmetry:** `16,203` land cells had `Q < 10` within `3×3` of `Q >= 1000`. Because particles steered on `bilin(np.gradient(z))` while `dep_amt` was unscaled (`dep_rate=0.15`) vs `er_amt` scaled by `Q^-0.5`, `177` land cells formed `> +2 m` plugs (`65.5%` within `5×5` of `Q >= 100`, up to `+5.12 m` at `(948, 741)`), `788` cells had `dz < -2 m` (down to `-14.33 m` at `(677, 484)` where `Q=1.0` sat near `Q=11,110`), and on `Q >= 1000` trunks (`11,753` cells) more cells aggraded (`36.2%`) than eroded (`34.2%`, `p50 = 0.0000`).
- **Baselevel overshoot & flat beds:** `4` initial land cells eroded below `sea_level` (`min = -0.0586 m`) due to pre-`np.add.at` headroom clamping; `equal_8nbr_flats` rose `2 -> 2,434` while `strict_8nbr_pits` fell `13,128 -> 12,561`, sampled `plain_grad (30k)` moved `10.61% -> 11.18%` (`stall: 0.00% -> 1.09%`), and `71.6%` (`8,420 / 11,753`) of `Q >= 1000` cells remained inside `z_eff` fill.

### Pre-Registered A/B/C Iteration on `dammed_valley` & `orogeny_raw.npz` `256×256` Crop `[RUN]`
- **`[RETRACTION]` `Q_widen + sym_dep` alone (`varA`, keeping `3×3` inlet-delta bumps):**
  - On `256×256` crop (`160k` particles, `k=2.5`), `varA` only dropped total `>1 m` plugs `492 -> 454` (`-7.7%`), worsened `roots` (`629 -> 683`) and `micro(V<=2)` (`457 -> 527`), caused `96` `S=4` DAG stalls, and on `dammed_valley` (`k=25.0`) flipped `deep_floor` to `-0.8058 m` erosion.
  - **Root cause diagnosed:** Separating free-flowing terrain from lake masks showed `varB` (`varA` + flight/baselevel fixes) eliminated **`100%` of free non-lake plugs `> 1 m` (`8 -> 0` at epoch 1; `> 0.5 m: 45 -> 2`)**, while the remaining `> 1 m` cells were inside `spill_mask_id >= 0` (`12,895` cells) where `_deposit_lake_pool`'s `3×3` inlet-delta bumps built localized mounds up to `h_cap`, splitting basins into extra sub-pits (`roots: 1 -> 29 -> 54` on `dammed_valley`).
- **Combined fix (`varC_bedlake`, landed in `benchmarks/coupled_eroder.py`):**
  1. `3×3` `maximum_filter(Q_grid)` over land cells (`outlet_mask` preserved).
  2. Symmetric `q_e = Q_er` scaling on `dep_amt` matching `er_amt`.
  3. Removal of premature `step >= 60` (`1%` survivor) early break + exact per-cell `baselevel` headroom scaling before `np.add.at`.
  4. Bottom-up horizontal lake bed infill in `_deposit_lake_pool` (removing `3×3` inlet-delta fragmentation mounds).

### Post-Edit Verification (`benchmarks/test12_coupled_eroder.py`, `383.8s`) `[RUN]`
- **Dammed valley (`96×96`):**
  - Spilling (`k=0.5`): `closure = 1.09e-15`, `dlip = -0.364 m`, downstream canyon `mean_dz = -3.944 m` (vs `+1.573 m` uncoupled).
  - Arid (`k=25.0`): `closure = 8.03e-16`, `deep_floor mean_dz = +2.9634 m`, `lake_dep = 362.0`.
- **`orogeny_raw.npz` `256×256` crop (`k=2.5`, `160k` particles; `max_particle_steps=160`):**
  - `coupled_240k`: `closure = 1.60e-15`, `roots = 598` (`-10.3%` vs raw `667`; previously `629`), `micro(V<=2) = 451` (previously `457`), `tot_V = 14,708.6` (`-10.8%` vs raw `16,497.4`; previously `15,783.6`), `max_ocean = 0.0000`, `plain_grad exit = 8.2%` (`stall = 11.8%` on flat horizontal lake beds), `S=4 DAG cyc = 0.0009%`, `stalls = 3`.
  - In the matched `varC_bedlake` scratch benchmark (`eff_max_steps = 600`): free non-lake plugs dropped `94 -> 0` (`> 1 m`) and `297 -> 4` (`> 0.5 m`), free `Q >= 500` trunk median `dz` deepened `-0.0176 -> -0.0308 m` (`90%` eroding vs `7%` aggrading, compared to `65% / 34%` baseline), `min_land = 0.0000`. *(Note: `procgen/orogeny_eroded_k25.npz` on disk has not yet been re-generated from the updated eroder.)*

---

## 17. Experiment 13+ — Hybrid McDonald-Grafted Eroder Promotion (`droplet_hydrology/hybrid_eroder.py`)

See [HYBRID-RESULT.md](HYBRID-RESULT.md) for the full audit, bug fixes, and pre-registered benchmarks (`ab_mcdonald.py`, H3/H4/H5, and `256×256` `orogeny_raw.npz` shootout). `hybrid_eroder.py` (`droplet_hydrology.run_eroder` / `run_hybrid_eroder`) is now elevated as the **main eroder**, superseding the fixed-step `coupled_eroder.py` baseline (`1.88×` faster, `0` free plugs `> 1 m`, deeper trunk incision `-0.0167 m` vs `-0.0092 m`, `1.75e-13` mass closure).

---

## 18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`)

### Pre-Registered Hypotheses
1. On 16-angle tilted planes (`0°..337.5°`), `D4` / `D8` (`1×` and `4×`) exhibit strong facet locking (`Max|AngErr| >= 15°`), `D-inf` reduces error (`~3–7°`) with `Spread90 >= 2.5 px`, `MFD(1.1)` keeps `Max|AngErr| <= 1.5°` with `Spread90 >= 4 px`, and isotropic DAG merging (`V2_iso_dist`) achieves `Spread90 = 0.00 px`, `Max|AngErr| < 1.0°`, and `OutCV < 0.06` (`>= 10×` lower than the square-cell merge `baseline`).
2. Ported `build_death_attenuated_dag` (`V2_iso_dist`, shuffled spawn order + `3×3` sub-cell segment distance + Union-Find cycle prevention) achieves `0.0000%` cycles, `>= 99.9%` reach, and `0 / 0` `dead_int (all / Q>=100)` across real DEMs.

### Results `[RUN]` (`py benchmarks/test13_merge_bias.py`)
- **16-Angle Tilted Planes (`101×101` disk `r<=34 -> r>=46`) & Rotated `5:1` V-Valley:**
  - `1x D8`: `Max|AngErr| = 16.16°`, `RMS = 7.70°`, `Max|MeanLat| = 20.16 px`, `MeanSpread90 = 0.00 px`.
  - `4x D8`: `Max|AngErr| = 20.30°`, `RMS = 8.76°`, `Max|MeanLat| = 24.82 px`, `MeanSpread90 = 0.00 px`.
  - `1x / 4x D-inf`: `Max|AngErr| = 4.07°`, `RMS = 2.87°`, `Max|MeanLat| = 5.28 / 5.26 px`, `MeanSpread90 = 6.28 / 3.07 px`.
  - `1x / 4x MFD(1.1)`: `Max|AngErr| = 0.30°`, `RMS = 0.21°`, `Max|MeanLat| = 0.38 px`, `MeanSpread90 = 19.67 / 9.83 px`.
  - `DAG baseline` (square merge): `Max|AngErr| = 0.81°`, `RMS = 0.33°`, `Max|MeanLat| = 1.05 px`, `MeanSpread90 = 0.00 px`; full-disk `OutCV = 0.576` (`270` @ `0°` vs `98` @ `45°` vs `87` @ `22.5°`); V-valley `Worst|Q_Bias| = 0.143 px`, `MeanCorrRMS = 0.024 px`.
  - **`DAG V2_iso_dist` (ported into `death_infill_solver.py`):** `Max|AngErr| = 0.70°`, `RMS = 0.31°`, `Max|MeanLat| = 0.90 px`, `MeanSpread90 = 0.00 px`; full-disk **`OutCV = 0.039`** (`95 / 95 / 89`, **`14.8×` reduction** vs `baseline`, `0.000%` cycles); V-valley **`Worst|Q_Bias| = 0.106 px`, `MeanCorrRMS = 0.000 px`**.
- **Ported `build_death_attenuated_dag` (`k=0.5`, `S=4`, `seed=0`):**
  - `jacksboro` (`12.40 s`, `964,072` nodes), `canyon_az` (`7.47 s`, `500,628` nodes), `meander_ms` (`5.87 s`, `433,163` nodes), `fan_nv` (`14.50 s`, `500,954` nodes): all **`0.0000%` cycles**, **`100.000%` `ReachEdge`**, **`0 / 0` `Dead(all/Q>=100)`**, `Mono<0.9 ∈ [0.0022%, 0.0857%]`.

### Takeaway
- **H5 (`S=4` merge-lattice anisotropy) resolved:** Replacing nearest-sub-cell bucket merging (`OutCV = 0.576`) with shuffled-order isotropic `3×3` sub-cell segment-distance merging (`V2_iso_dist`) eliminated lattice directional bias (`OutCV = 0.039`) while keeping `0.0000%` cycles.

---

## 19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`)

### Pre-Registered Hypotheses
- **H1:** At `k=0`, `build_depression_tree` root `V_exact_spill * dx²` matches Landlab `PriorityFloodFlowRouter` fill volume within `< 1e-9` on `test4` and `< 1e-6` on real DEMs, while `k > 0` aridity equilibrium diverges from Landlab's `k=0` infinite-water assumption (`< 90%` filled volume at `k=10` on `fan_nv`).
- **H2:** On 16-angle planes and radial cone (`r=10 -> 65 @ 22.5°`), `DAG V2_iso` keeps `Spread90 = 0.00 px / 0.00°` and `|AngErr| < 1.5°`, beating Landlab `D8` (`>= 15°`) and `DINF` (`Spread90 >= 8°` on cone).
- **H3:** On 4 real DEMs at `k=0`, `DAG` conserves `Q_out/N ∈ [0.999, 1.001]` with `0` cycles/dead-ends, `r_log10 >= 0.85`, `Med(DAG/LL_D8 3×3) ∈ [0.85, 1.15]`, `Agree <= 3 >= 97%`, and `Med(DAG/LL_MFD) > 1.2` on `fan_nv`.
- **H4:** On `dammed_valley` (`k=25.0`), Landlab `Fastscape`/`SPACE` (`k=0`) still drains/erodes downstream whereas `hybrid_eroder` traps sediment (`deep_floor mean_dz > +1.0 m`, closure `< 1e-12`); on `orogeny_256`, `hybrid_eroder` vs. `SpaceLargeScaleEroder` exposes runtime/plug refinement targets.

### Bug Caught & Fixed Before Full Run (`[RUN]`)
- **Initial `outlet_mask` stall failure exposed by Test 1:** When `outlet_mask = border_mask` was passed to `build_depression_tree` / `compute_hillslope_and_spill_links`, `jacksboro` hit **`1,455` hillslope stalls** (`canyon_az`: `71`, `meander_ms`: `234`, `fan_nv`: `76`; `Q_out(k=0) = 98.939%` on `jacksboro`).
- **Root cause:** `build_depression_tree` treats `outlet_mask` as open sinks (`is_open = True`, `pixel_node = -1`) regardless of border elevation, whereas `build_raw_unfilled_field` and `_d8_open_dir` only checked `z` descent and never routed `ws == 0 & pixel_node < 0` pixels toward `outlet_mask`. Furthermore, an initial BFS fix checking `pixel_leaf < 0` misrouted `4` pixels on `fan_nv` (`(228,2)` merge/flat ping-pong) because internal merged nodes have `pixel_leaf == -1` while `pixel_node >= 0`.
- **Fix landed in [death_infill_solver.py](../droplet_hydrology/death_infill_solver.py):** Added `_outlet_dist_bfs` enforcing strict lexicographic `(z, tie, dist_out)` Lyapunov descent strictly on `pixel_node < 0` cells (`compute_hillslope_and_spill_links` passes `outlet_mask=outlet_mask`) and exposed `droplet_root` in `build_death_attenuated_dag`. Verified **`0` stalls and `100.000%` `Q_out`** across all 4 DEMs even with `outlet_mask = border_mask`.

### Results `[RUN]` (`py benchmarks/test14_landlab_benchmark.py`, `411.1 s`)
- **Test 1 (Depression Volume `k=0` & Aridity `k>0`):**
  - `TreeVol` vs. Landlab `LL_FillVol` matched to **`2.11e-14`** (`test4_cascade`: `92,230.19`), **`2.80e-13`** (`jacksboro`: `34,124.00`), **`4.50e-13`** (`canyon_az`: `1,027.84`), **`5.05e-13`** (`meander_ms`: `1,939.11`), and **`1.76e-13`** (`fan_nv`: `444.53`; `LL_Qout = 99.870%` vs. `DAG 100.000%`).
  - On `orogeny_256` (`dx=2.0`, `z <= 0.0` coastal mask), `TreeVol = 65,989.59` (`Q_out(k=0) = 100.000%`) vs. Landlab `LL_FillVol = 129,840.20` (`LL_Qout = 100.447%`) because RichDEM `PriorityFloodFlowRouter` fills interior ocean bays and ignores interior `BC_NODE_IS_FIXED_VALUE` nodes.
  - At `k = 10.0`, `Vol(k=10)/k0` dropped to `81.092%` (`fan_nv`), `18.404%` (`meander_ms`), `18.370%` (`orogeny_256`), and `2.362%` (`test4_cascade`), confirming H1b.
- **Test 2 (Analytic Routing & Ray-Stepper):**
  - 16-angle planes: `DAG V2_iso` (`0.60°` max / `0.28°` rms / `0.00 px` spread) vs. Landlab `D8` (`16.16° / 7.70°`), `DINF` (`4.07° / 2.87° / 6.28 px`), `MFD` (`0.00° / 0.00° / 15.72 px`).
  - Radial cone (`22.5°`, `r=10 -> 65`): `DAG V2_iso` (`+1.05° / 0.00°`) vs. Landlab `D8` (`+17.96° / 0.00°`), `DINF` (`+6.38° / 18.94°`), `MFD` (`+2.24° / 37.06°`).
  - Rotated `5:1` V-valley: `DAG V2_iso` (`Worst|Q_Bias| = 0.182 px`, `MeanCorrRMS = 0.000 px`) vs. Landlab `PF` (`0.105–0.174 px`, `0.000–0.080 px`).
  - `64×64` planes (`Q/L_exact` at `0° / 22.5° / 45°`): `hybrid_eroder` ray-stepper held **`1.016 / 1.011 / 1.009`** vs. Landlab `FlowDir D8` (`1.016 / 0.660 / 0.721`), `DINF` (`1.016 / 0.926 / 0.721`), and `MFD` (`1.016 / 1.315 / 1.395`).
- **Test 3 (Real-DEM Discharge & Outlets at `k=0.0`, `Q_out/N = 1.0000`, `0.0000%` cyc, `0` dead):**
  - `canyon_az`: `Agree<=3 = 99.07%`, `r_log10 = 0.924 / 0.916 / 0.917`, `Med(DAG/D8) = 0.950`, `Med(DAG/MFD) = 1.008`.
  - `meander_ms`: `Agree<=3 = 98.59%`, `r_log10 = 0.917 / 0.915 / 0.903`, `Med(DAG/D8) = 0.952`, `Med(DAG/MFD) = 0.981`.
  - **`jacksboro` & `fan_nv` partial H3 falsification:** `Agree<=3` vs. Landlab `D8` dropped to **`83.79%`** (`jacksboro`, `r = 0.895`) and **`21.01%`** (`fan_nv`, `r = 0.566 / 0.617 / 0.717`, `Med(DAG/MFD) = 1.168`). A follow-up check confirmed `agree(DAG, zf_D8) = 99.28%` (`jacksboro`) and `91.92%` (`fan_nv`), whereas `agree(zf_D8, LL_D8) = 84.35%` and `20.36%` — showing that `priority_flood_eps` (`eps=1e-3`) vs. RichDEM (`PriorityFloodFlowRouter`) pick different exit corners on `jacksboro` quantization terraces and `fan_nv`'s `-80 m` flat playa.
- **Test 4 (Erosion Shootout):**
  - **Dammed valley (`96×96`):** Landlab `Fastscape (k=0)` and `SPACE (k=0)` incised the lip (`-2.466 m / -1.137 m`), scoured downstream (`-6.011 m / -5.648 m`), and drained/eroded the upstream lake floor (`-6.596 m / -8.846 m`). `hybrid_eroder` trapped lake sediment (`DeepFloor = +1.4178 m` @ `k=0.5`, `+2.6760 m` @ `k=25.0`; closure `6.95e-16` / `2.54e-16`).
  - **`orogeny_256` (`raw`: `660` roots, `TotV = 16,242.4`):** Landlab `SPACE (k=0)` ran in **`35.5 s`** (`578` roots, `TotV = 10,647.4`, `0 / 0` plugs, `Trunk_med = -0.0771 m`, `96.2%` eroding, `MaxOcean = -0.0030`), whereas `hybrid_eroder (k=2.5)` ran in **`74.5 s`** (`604` roots, `TotV = 14,873.0`, `0 / 2` plugs `>1 m / >0.5 m`, `Trunk_med = -0.0348 m`, `95.7%` eroding, `MaxOcean = 0.0000`).

---

## 20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`)

### Pre-Registered Hypotheses & Human-Alteration Predictions
- See [NHD_TEST_PLAN.md](NHD_TEST_PLAN.md) (`H-NHD-1` centerlines, `H-NHD-2` `TotDASqKM`, `H-NHD-3` `NHDWaterbody`, `H-NHD-4` deferred widths; strictly zero stream burning).
- **Pre-run human-alteration hypotheses (`[HYPOTHESIS]`):** Un-culverted road embankments in `30 m` 3DEP would create `Tree_px >> WB_px` false impoundments in both `build_depression_tree` and Landlab; agricultural ditches (`FType=336`) and levees in `2_meander_ms` would degrade all unburned routers identically; `3_arid_ivanpah` highway berms/canals would break `TotDASqKM` scaling (`r_log10 < 0.85`).

### Results `[RUN]` (`py -u benchmarks/test15_nhd_validation.py`, `947.9 s`, `30 m` 3DEP `EPSG:5070`)
- **`1_steep_ky` (`051002040205`, `433×499`, `A_th = 0.643 km²`):**
  - `DAG_V2_iso(k=0)`: **`p50_Rec = 0.55 px`**, `p90_Rec = 19.24 px`, **`Sym_p50 = 0.57 px`** (beating Landlab `D8` `0.67`, `Dinf` `0.68`, `Quinn` `0.76 px`), `F1@1.5p = 0.665`; `TotDASqKM (N=74)` **`r_log10 = 0.953`** at `5×5` (`0.952` at `3×3`, `0.202` at `1×1`, `med = 0.89`, `66%` within `±25%`, vs. Landlab `0.955`).
  - Lakes: `WB_px = 86` vs. `Tree_px = 3,084` (`IoU_Tree = 0.002 == IoU_LL`), `MedSpillDist = 4.56 px` (road fills).
- **`5_reservoir_tn` (`060102051105`, `912×881`, `A_th = 0.004 km²`):**
  - `DAG_V2_iso(k=0)`: **`p50_Rec = 0.18 px`**, `p90_Rec = 0.53 px`, **`Sym_p50 = 2.86 px`**, **`F1@1.5p = 0.379`** (beating Landlab `0.295–0.304`); `TotDASqKM (N=322)` **`r_log10 = 0.935`** at `5×5` (`0.887` at `3×3`, `0.473` at `1×1`, `med = 0.86`, vs. Landlab `0.939–0.942`).
  - **Hydro-flattened reservoir failure diagnosed (`[RUN]`):** `WB_px = 8,835`, `Tree_px = 6,547`, **`IoU_Tree = 0.054` vs. `IoU_LL = 0.428`**. Follow-up diagnostic confirmed **`8,684 / 8,835` (`98.3%`)** of mapped reservoir pixels in 3DEP are **hydro-flattened to constant `z = h_spill` touching the spillway**, causing `_classify_flats` in `depression_tree.py` to mark them `open_terrace_dist > 0` (`pixel_node = -1`, `WB & Tree_lake = 790`, vs. `WB & LL_flooded = 6,460`, `IoU(Tree | WB&tie>0) = 0.605`).
- **`2_meander_ms` (`080302071002`, `473×416`, `A_th = 1.225 km²`):**
  - All 4 routers degraded identically: `Sym_p50 = 4.07 px` (`DAG`) vs `3.97–4.12 px` (`Landlab`), `F1@1.5p = 0.363` vs `0.353–0.356`, `TotDASqKM` `r_log10 = -0.083` (`DAG`) vs `-0.136 / -0.133` (`Landlab`), `WB_px = 699` vs `Tree_px = 18,519` (`IoU = 0.026` both). Confirms human ditch/levee + flat-DEM limits without stream burning.
- **`3_arid_ivanpah` (`160600151300`, `1032×526`, `A_th = 0.191 km²`) & `4_kettle_mn` (`070101050101`, `533×523`, `A_th = 0.055 km²`):**
  - `p50_Rec = 0.74 / 0.59 px` (`DAG`) vs `0.43–0.74 px` (`Landlab`), while small `A_th` caused `p50_Prec = 19.52 / 44.92 px` (Landlab `19.41–47.60 px`); `TotDASqKM` `r_log10 = +0.114 / -0.015` (Landlab `-0.062..+0.002`).
  - Lakes/Playas: `3_arid_ivanpah` `IoU_Tree = 0.699 == IoU_LL` (`WB_px = 73,975`, `Tree_px = 105,791`), `1/3` Playas closed at `k=10` (`MedSpillDist = 24.85 px`); `4_kettle_mn` `IoU_Tree = 0.387 > IoU_LL = 0.377` (`182/203` lakes spilling at `k=2.5`, `MedSpillDist = 69.34 px`).

---

## 21. Experiment 15b — Surface-Lake Detection, Thin-Saddle Culvert Breaching & `_active_mode` Fix (`droplet_hydrology/depression_tree.py`, `benchmarks/test15_nhd_validation.py`)

### Pre-Registered Hypotheses & Ablation Findings
- **H-FIX-1 (Hydro-flattened surface lakes):** Promoting compact constant-`z` `tie > 0` pools (`area >= 25`, `max_tie >= 10`, `n_low <= 0.05 * n_high`, `n_low <= 0.10 * area`) to zero-depth root nodes in [`_detect_surface_lakes`](../droplet_hydrology/depression_tree.py) preserves `test14` `TreeVol` (`0.00` volume added) while lifting `5_reservoir_tn` `IoU_Tree` from `0.054` to `>= 0.44` (beating Landlab `0.428`).
- **H-FIX-2 (Thin-saddle culvert breaching without stream burning):** [`breach_thin_saddles`](../droplet_hydrology/depression_tree.py) (`max_width = 2`, `max_carve_ratio = 0.05`, `min_drop = 0.25`, protecting `flat_floor_id >= 20 px` lakes) drains road-dammed valleys without draining kettle/playa lakes and avoids Landlab `depression_handler='breach'`'s `TotDASqKM` collapse (`r5 = 0.025–0.050`).
- **H-FIX-3 (`_active_mode` closed-state bug):** Counting `"separate"` / `"saddle_borderline"` (`overtop = False`, `Q_out = 0.0`) as closed states in `test15_nhd_validation.py` lifts `3_arid_ivanpah` `Playa_cl@10` from `1/3` to `3/3`.
- **`[RETRACTION]` of aggressive `width=3` breaching and blind `pre_resolve_micropits(5.0)` (`scratch/eval_variants_nhd.py`):** In pre-edit ablations, `max_width=3, max_carve_ratio=0.10, min_drop=0.15` (`483` breaches on `4_kettle_mn`) collapsed `TotDASqKM r5` back from `+0.754` to `-0.014`, and `pre_resolve_micropits(5.0)` filled real small NHD ponds (`Lake_sp@2.5` fell `2/7 -> 0/7` on `1_steep_ky`, `14/14 -> 7/14` on `2_meander_ms`, `190/203 -> 101/203` on `4_kettle_mn`). Both were rejected.

### Post-Edit Results `[RUN]`
- **Regression Check (`test14` Test 1 & Test 3):**
  - `TreeVol` vs. Landlab `LL_FillVol` remained identical (`RelErr = 2.11e-14` `test4_cascade`, `2.80e-13` `jacksboro`, `4.50e-13` `canyon_az`, `5.05e-13` `meander_ms`, `1.76e-13` `fan_nv`), `0` hillslope stalls (including `outlet_mask = border_mask`), `Q_out/N = 1.0000`, `0.0000%` cycles, `Dead = 0`, `Agree<=3 = 83.78% / 99.07% / 98.59% / 21.01%`.
- **Full NHD Suite (`py -u benchmarks/test15_nhd_validation.py`, `1343.7 s`):**
  - **`5_reservoir_tn` (`WB_px = 8,835`):** `IoU_Tree` jumped **`0.054 -> 0.441`** (raw, beating `IoU_LL = 0.428`) and **`0.457`** (`Br2`, beating `IoU_LL = 0.443`), resolving `7/12` lakes (`MedSpillDist = 8.23 px`), with `Sym_p50 = 2.86 / 2.85 px` (`F1@1.5p = 0.379`) and `TotDASqKM r5 = 0.935 / 0.925`.
  - **`4_kettle_mn` (`WB_px = 16,391`):** `breach_thin_saddles` (`165` breaches) jumped `TotDASqKM r5` from **`-0.015 -> +0.755`** (and lifted `LL_onBr2` from `-0.054 -> +0.760`, whereas Landlab `depression_handler='breach'` failed at `-0.036`), lifted `IoU_Tree` **`0.387 -> 0.452`** (beating `IoU_LL = 0.437`), improved `Lake_sp@2.5` (`182/203 -> 188/203`), and improved `H-NHD-1` (`p90_Rec: 3.34 -> 1.04 px`, `F1@1.5p: 0.082 -> 0.113`).
  - **`3_arid_ivanpah` (`WB_px = 73,975`):** `_active_mode` fix confirmed **`3/3` Playas closed at `k=10`** (`4/4` lakes spilling at `k=2.5`), `IoU_Tree = 0.699` preserved under `Br2` (`5` breaches).
  - **`1_steep_ky` & `2_meander_ms` honest limits:** On `1_steep_ky`, `Br2` (`21` breaches) preserved `Sym_p50 = 0.56 px` and `r5 = 0.953`, trimming `Tree_px` `3,084 -> 2,976` (with `~1.7k` `< 20 px` DEM noise pits remaining unbreached by conservative `1–2 px` `max_carve_ratio=0.05` rules). On flat `2_meander_ms` (`28` breaches), `Tree_px` fell `18,519 -> 17,774` (`Lake_sp: 13/14 -> 14/14`) while `Sym_p50` degraded slightly (`4.07 -> 4.77 px`; `LL_onBr2` `4.00 -> 4.79 px`), showing thin-saddle breaching should be used cautiously on ultra-flat ditched floodplains (`slope < 0.001`). Landlab `depression_handler='breach'` failed badly on `1_steep_ky` (`Sym_p50 = 26.70 px`, `r5 = 0.050`) and `2_meander_ms` (`Sym_p50 = 65.04 px`, `r5 = -0.022`).

---

## 22. Consolidated Failures, Insights & Next-Step Hypotheses (`[RUN]` / `[HYPOTHESIS]`)

| Finding / Failure Mode | Provenance | Concrete Next-Step Hypothesis (`[HYPOTHESIS]`) |
|---|---|---|
| **3DEP hydro-flattened reservoirs (`5_reservoir_tn`) recovered by `_detect_surface_lakes`** | `[RUN]` (`test15b` `IoU: 0.054 -> 0.441 / 0.457`) | Fixed in `depression_tree.py` with zero `test14` volume/stall regression; remaining gap vs. `1.0` comes from sloped `tie=1` river arms and residual road/noise pits. |
| **Thin-saddle culvert breaching (`breach_thin_saddles`) rescues `4_kettle_mn` (`r5: -0.015 -> +0.755`)** | `[RUN]` (`test15b` `IoU: 0.387 -> 0.452`) | Gate or skip `breach_thin_saddles` on ultra-flat alluvial floodplains (`2_meander_ms` `Sym_p50: 4.07 -> 4.77 px`); investigate distinguishing `< 20 px` noise pits from real small ponds without filling real ponds. |
| **`hybrid_eroder` (`74.5 s`, `2` plugs `>0.5 m`, `TotV=14,873`) vs. Landlab `SPACE` (`35.5 s`, `0`, `10,647`)** | `[RUN]` (`test14` `orogeny_256`) | Add mass-conserving angle-of-repose talus slumping ($S > S_{\text{repose}}$) + snapshot reuse / vectorized hot loops to match `SPACE` speed and clear residual `>0.5 m` plugs while keeping `~1e-13` closure. |
| **Uniform rain on `3_arid_ivanpah` (`Playa = 3/3`, `TotDASqKM r5 = 0.114`) & `1×1` vs `5×5` centerline offset** | `[RUN]` (`test15` / `test15b`) | Test orographic upland `rain(x, y)` + fan infiltration loss (`loss_per_step`) against NHD `FCode` (`46006` perennial vs `46003`/`46007` intermittent/ephemeral); use `10 m`/`1 m` 3DEP for Stage-2 `H-NHD-4` cross-section widths. |
| **Flat-playa tie-breaking divergence (`agree(zf_D8, LL_D8) = 20.36%` on `fan_nv`)** | `[RUN]` (`test14` Test 3) | Recognize that sub-millimeter tie ramps (`priority_flood_eps` vs. RichDEM) are inherently non-unique on flat playas; evaluate catchment/outlet accuracy on sloped/channeled basins or NHD `WBD` divides rather than flat-playa corner exits. |
