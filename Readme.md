# Droplet Hydrology

Continuous droplet hydrology, topological depression-tree lake equilibrium, isotropic sub-cell vector DAG extraction, and momentum-coupled particle erosion on 2D heightmaps.

**Provenance:** Every quantitative metric below is tagged `[RUN]` and comes directly from executed scripts in this repository (see [GEMINI.md](GEMINI.md) for rigor and provenance standards).

---

## Architecture

The solver in [droplet_hydrology/](droplet_hydrology/) couples three components (`run_hybrid_eroder`, exported as `run_eroder`, is the main eroder and supersedes the removed `coupled_eroder.py` baseline):

| Component | Module(s) | Primary Entry Points | Key Mechanisms |
|---|---|---|---|
| **1. Hybrid Momentum-Coupled Eroder** *(main eroder)* | [hybrid_eroder.py](droplet_hydrology/hybrid_eroder.py) | `run_eroder`, `run_hybrid_eroder`, `solve_quasi_static_transport`, `update_hydrodynamics_step`, `ray_stepsize_pixel_center`, `upwind_downhill_grad` | Grafts McDonald & Cordonnier (2026) quasi-static transport ($\nabla \cdot (\phi\mathbf{v}) = S - R\phi$), cell-wall midpoint ray-stepping, anisotropic flux norm, stratified EMA ($\beta = 0.25$ / `0.1`), and depth-averaged momentum $(\mathbf{v}_f, h_f)$ onto `mfd_field(z_eff, p=2)` + D8 rescue, $3\times 3$ widened `Q`, symmetric $Q^{-0.5}$ erosion/deposition, $2\times 2$ bilinear splatting with baselevel headroom clamp, horizontal closed-lake infill (`_deposit_lake_pool`), and Brune spillway release. |
| **2. Depression Merge/Spill Tree & Aridity Equilibrium** | [depression_tree.py](droplet_hydrology/depression_tree.py), [death_infill_solver.py](droplet_hydrology/death_infill_solver.py) | `build_depression_tree`, `breach_thin_saddles`, `compute_hillslope_and_spill_links`, `solve_aridity_equilibrium`, `build_hydrology_snapshot` | $O(N \log N)$ nested depression contour/spill tree matching `priority_flood(..., eps=0)` volume to $\sim 10^{-13}$–$10^{-14}$ with BFS open-terrace vs. closed-floor + hydro-flattened surface-lake classification (`_classify_flats`, `_detect_surface_lakes`), bounded `1–2 px` culvert breaching (`breach_thin_saddles`), and an $O(n_{\text{nodes}})$ aridity equilibrium solver ($k = E/P$) handling dry playas, partial terminal lakes, spilling lakes, saddle merges, and cascades. |
| **3. Isotropic `S=4` Vector DAG Extractor** | [death_infill_solver.py](droplet_hydrology/death_infill_solver.py), [test2_dag_extractor.py](benchmarks/test2_dag_extractor.py) | `build_death_attenuated_dag`, `FATE_*` constants | Traces stratified jittered droplets on the `S=4` sub-grid along `mfd_field(z_eff, p=2)` with stagnation + 8-step sub-cell repeat D8 fallback (`sec4_repeat`), merges tracks via shuffled-order **isotropic `3×3` sub-cell segment distance** (`V2_iso_dist`, Union-Find cycle-free), propagates $Q$ in Kahn order with lake attenuation $\alpha = Q_{\text{out}}/Q_{\text{in}}$, and classifies per-droplet fates. |

---

## Repository Layout

| Path | Role |
|---|---|
| [droplet_hydrology/__init__.py](droplet_hydrology/__init__.py) | Public package API (`run_eroder`, `run_hybrid_eroder`, `build_depression_tree`, `breach_thin_saddles`, `compute_hillslope_and_spill_links`, `solve_aridity_equilibrium`, `build_death_attenuated_dag`, `build_hydrology_snapshot`, `FATE_*`) |
| [droplet_hydrology/hybrid_eroder.py](droplet_hydrology/hybrid_eroder.py) | Main McDonald-grafted momentum-coupled + lake-coupled eroder and `_deposit_lake_pool` |
| [droplet_hydrology/depression_tree.py](droplet_hydrology/depression_tree.py) | Nested depression merge/spill tree extractor (`build_depression_tree`), flat/surface-lake classifier (`_classify_flats`, `_detect_surface_lakes`), and `breach_thin_saddles` |
| [droplet_hydrology/death_infill_solver.py](droplet_hydrology/death_infill_solver.py) | Aridity equilibrium solver, death-informed infill surface, `build_hydrology_snapshot`, and isotropic `S=4` vector DAG extractor |
| [droplet_hydrology/sediment_infill.py](droplet_hydrology/sediment_infill.py) | Phase-4 lake sediment infill & Brune hungry-water trapping solver (`test11`) |
| [droplet_hydrology/ab_mcdonald.py](droplet_hydrology/ab_mcdonald.py) | Pre-registered A/B suite for ray-stepper directional bias, sample invariance, dammed-valley routing, and `run_hybrid_eroder` |
| [droplet_hydrology/dem_loader.py](droplet_hydrology/dem_loader.py) | Real DEM loaders (`jacksboro`, AWS Terrarium `canyon_az` / `meander_ms` / `fan_nv`, OpenTopography `COP30`) |
| [droplet_hydrology/sim.py](droplet_hydrology/sim.py) | `priority_flood_eps`, `bilin`, and core grid helpers |
| [benchmarks/](benchmarks/) | Verification suites (`test1`–`test15`, `verify_audit.py`, `bias_test.py`) and full `1024×1024` runner ([run_orogeny_coupled.py](benchmarks/run_orogeny_coupled.py)) |
| [procgen/](procgen/) | `1024×1024` procedural orogeny DEM (`orogeny_raw.npz`) and earlier eroded snapshot (`orogeny_eroded_k25.npz`, `orogeny_eroded_preview.png`) |
| [docs/](docs/) | Experiment logs, audit results, pre-registration, McDonald (2026) graft synthesis, blockers, and future work |
| [geotransport/](geotransport/), [soillib/](soillib/) | Reference McDonald & Cordonnier (2026) CUDA/C++ repositories |
| [bowl_test_code/](bowl_test_code/), [droplet_extraction_code__1_/](droplet_extraction_code__1_/), [archive/](archive/) | Original prototype scripts and archived `sim2.py` / zip bundles |

---

## Quickstart

Install in editable mode (`Python >= 3.11`, `numpy`, `scipy`, `matplotlib`; optional `[bench]` for Landlab 2.11 comparison, `[nhd]` for NHDPlus HR validation):

```bash
pip install -e .
pip install -e .[bench]   # optional: enables test14_landlab_benchmark.py
pip install -e .[nhd]     # optional: enables test15_nhd_validation.py
```

### Run the Main Hybrid Eroder + Extract the `S=4` Vector DAG

```python
import numpy as np
from droplet_hydrology import (
    run_eroder,
    build_depression_tree,
    compute_hillslope_and_spill_links,
    solve_aridity_equilibrium,
    build_death_attenuated_dag,
)

# 1. Erode terrain with the main hybrid momentum-coupled eroder
res = run_eroder(
    z0,
    cell_spacing=2.0,
    sea_level=0.0,
    k=2.5,            # aridity E/P
    n_epochs=5,
    batches_per_epoch=8,
    batch_size=4000,
    seed=42,
)
z_eroded = res["z"]
v_f, h_f, q_f = res["v_f"], res["h_f"], res["q_f"]

# 2. Extract the death-informed isotropic S=4 streamline DAG on the eroded surface
outlet_mask = z_eroded <= 0.0
tree = build_depression_tree(z_eroded, outlet_mask=outlet_mask)
routing = compute_hillslope_and_spill_links(z_eroded, tree, seed=0, outlet_mask=outlet_mask)
eq = solve_aridity_equilibrium(tree, routing, k=2.5, rain=1.0)
dag = build_death_attenuated_dag(z_eroded, tree, eq, S=4, dot_thresh=0.70, seed=0, outlet_mask=outlet_mask)
# dag["node_x"], dag["node_y"], dag["node_next"], dag["Q"], dag["Q_outlet_dag"]
```

### Key Benchmark Commands

| Command | Scope & Verification |
|---|---|
| `py benchmarks/test12_coupled_eroder.py` | Hybrid eroder verification (synthetic dammed valley `k=0.5`/`25.0` + `256×256` `orogeny_raw.npz` crop) |
| `py benchmarks/test13_merge_bias.py` | Isotropic DAG merge bias vs. `D8`/`D-inf`/`MFD(1.1)` on 16-angle planes, 5:1 V-valleys, and real DEMs |
| `py benchmarks/test14_landlab_benchmark.py` | Independent Landlab 2.11 shootout (`PriorityFloodFlowRouter`, `FlowAccumulator`, `FastscapeEroder`, `SpaceLargeScaleEroder`) |
| `py benchmarks/test15_nhd_validation.py` | NHDPlus HR ground-truth validation (`NHDFlowline`, `TotDASqKM`, `NHDWaterbody`) across 5 HUC-12 regimes on `30 m` 3DEP |
| `py droplet_hydrology/ab_mcdonald.py` | Ray-stepper directional bias, sample-count invariance, dammed-valley routing, and `run_hybrid_eroder` A/B |
| `py benchmarks/run_orogeny_coupled.py` | Full `1024×1024` `procgen/orogeny_raw.npz` run using `run_hybrid_eroder` |
| `py benchmarks/test2_dag_extractor.py` | Standalone `S=4` DAG extractor across real DEMs (`jacksboro`, Terrarium, `COP30`) |
| `py benchmarks/verify_audit.py` | Unconfounded `2×2` stepper × pit-fill matrix, cone/plane sweep, and `ot_meander` DAG fallbacks |

---

## Verified Metrics (`[RUN]`)

### 1. Main Hybrid Eroder vs. Baselines

#### 1a. `orogeny_raw.npz` `256×256` Crop (`[384:640, 256:512]`, `k = 2.5`, `dx = 2.0`, `sea_level = 0.0`, `160k` particles, `seed = 42`)

*(Current `raw_orogeny`, `uncoupled_160k`, and `hybrid_160k` rows from `py benchmarks/test12_coupled_eroder.py`; historical `coupled` baseline and plug/trunk audit rows from [HYBRID-RESULT.md](docs/HYBRID-RESULT.md) §3.)*

| Metric | `raw_orogeny` | `uncoupled_160k` | `coupled` *(removed baseline)* | `hybrid_160k` *(main eroder)* |
|---|---:|---:|---:|---:|
| Runtime (`5×8×4,000`) | — | `9.5 s` | `118.6 s` | **`63.1 s`** (`1.88×` faster vs `coupled`) |
| Mass closure error | — | — | `1.60e-15` | **`1.75e-13`** |
| Depression roots / micro-pits (`V ≤ 2`) | `667` / `500` | `724` / `594` | `598` / `451` | **`610` / `455`** |
| Total pit volume `tot_V` | `16,497.4` | `14,256.5` | `14,708.6` | `15,112.3` |
| Free non-lake plugs `> 1.0 m` / `> 0.5 m` *(§3)* | — | — | `1` / `29` | **`0` / `3`** |
| Trunk (`Q ≥ 500`) `med_dz` / `% eroding` *(§3)* | — | — | `-0.0092 m` / `82.3%` | **`-0.0167 m` / `86.7%`** |
| `plain_grad` exit / stall | `7.8%` / `0.0%` | `11.7%` / `0.0%` | `8.2%` / `11.8%` | `7.9%` / `10.3%` *(flat lake beds)* |
| `S=4` DAG `Q_out` | `26,778` | `28,493` | `26,284` *(pre-iso)* | **`26,766`** |
| `S=4` DAG `cycles` / `stalls` | `0.0000%` / `0` | `0.0000%` / `0` | `0.0009%` / `3` *(pre-iso)* | **`0.0000%` / `0`** |
| `max_ocean` (coastal safety `≤ 0.0`) | `-0.0030` | `-0.0030` | `0.0000` | **`0.0000`** |

#### 1b. Synthetic Dammed Valley (`96×96`, `5×8×2,500 = 100k` particles, `seed = 42`, `py benchmarks/test12_coupled_eroder.py`)

| Regime | Solver | Closure | Spillway Lip `dlip` | Downstream Canyon `mean_dz` | Upstream Basin / Deep Floor `mean_dz` | Notes |
|---|---|---:|---:|---:|---:|---|
| **Spilling (`k = 0.5`)** | `uncoupled` baseline | — | `-0.397 m` | `+1.573 m` *(buried)* | `+3.111 m` *(dumped)* | No lake/hungry-water coupling |
| **Spilling (`k = 0.5`)** | **`hybrid`** *(main)* | **`6.95e-16`** | **`-0.120 m`** (`20.466 → 20.345`) | **`-3.633 m`** *(incised)* | `+0.477 m` | Hungry-water canyon scour |
| **Arid (`k = 25.0`)** | **`hybrid`** *(main)* | **`2.54e-16`** | `-0.1163 m` | — | **`+2.6760 m`** *(deep floor)* | `lake_dep = 259.9` smooth bed infill |

---

### 2. Ray-Stepper Transport, PDE Check & Stratified Sampling (`ab_mcdonald.py`, PREREG H4)

#### 2a. Analytic Plane Directional Bias (`64×64`, `[16:48, 16:48]`, `seed = 42`) & Dammed-Valley Routing (`py droplet_hydrology/ab_mcdonald.py`)

| Method | `Q / L_exact` (`0° / 22.5° / 45°`) | RMSE (`0° / 22.5° / 45°`) | `CV(Q)` (`0° / 22.5° / 45°`) | Dammed-Valley Routing (`k=0.5`) |
|---|---|---|---|---|
| `A` (`fixed step = 0.25`, no flux norm) | `1.016 / 1.227 / 1.306` (`+30.6% @ 45°`) | `0.50 / 8.83 / 12.22` | `0.293 / 0.307 / 0.304` | `291.2 ms` (`south_row_sum = 3838.1`) |
| **`B1` (`ray-stepper + \|h_x\|+\|h_y\|`)** | **`1.016 / 1.012 / 1.010`** (`+1.0% @ 45°`) | **`0.50 / 2.42 / 2.45`** | `0.293 / 0.301 / 0.300` | **`143.9 ms`** (`south_row_sum = 3728.9`) |

*(Note: `L_exact_0.5 = 31.00 @ 0°`, `33.46 @ 22.5°`, `36.31 @ 45°`. In `ab_mcdonald.py` H4 on the synthetic valley, `run_hybrid_eroder` runs in `3.07 s` with `closure = 2.86e-15`, `mean_dz = -0.1415`, `max_v = 12.08 m/s`, `max_h = 0.492 m`.)*

#### 2b. Exact 1D Transport PDE, Sample-Count Invariance & `2×4` Stratification

| Benchmark | Setup / Scope | Condition / Bin | Measured Result |
|---|---|---|---|
| **1D PDE $\nabla \cdot (\phi\mathbf{v}) = S - R\phi$** *(HYBRID-RESULT §2)* | `32×64`, `v=(2,0)`, `S=1`, col `40` | `R = 0.0 / 0.5 / 2.0 / 5.0` | **`+0.00% / +1.02% / +1.59% / +0.85%`** error *(was `-8.4%` / `-14.3%` before exact cell-avg decay)* |
| **Sample-Count Invariance** *(`ab_mcdonald.py` H2)* | `64×64`, `22.5°`, 5 seeds | `sample_ratio ∈ {0.25, 0.50, 1.00, 2.00}` | Mean $Q$: `33.909 / 33.937 / 33.853 / 33.829` (`0.05%–0.20%` vs `1.0×`; `cell_rel_RMSE = 21.0% → 8.7%`) |
| **Stratified `2×4` vs. Uniform** *(PREREG H4 `SUPPORTED`)* | `512×512` eroded terrain, `N=0.125·K`, 16 seeds | `A ∈ [300, 3000]` (`[1200, 3000]`) | Rel-SD **`3.112×` lower** (`0.1029 → 0.0331`; **`3.731×`** in `[1200, 3000]`), uniform `1.013×` Poisson |

---

### 3. Isotropic `S=4` Vector DAG, Eulerian Baselines & Real DEMs

#### 3a. Tilted Planes & Rotated 5:1 V-Valley vs. Eulerian Grid Baselines (`py benchmarks/test13_merge_bias.py`)

| Method | Plane 16-Angle `Max\|AngErr\|` / `RMS` | Plane `Max\|MeanLat\|` | Plane `MeanSpread90` | 5:1 V-Valley `Worst\|Q_Bias\|` / `MeanCorrRMS` |
|---|---:|---:|---:|---:|
| `1× D8` | `16.16° / 7.70°` | `20.16 px` | `0.00 px` | `0.174 px / 0.000 px` |
| `4× D8` | `20.30° / 8.76°` | `24.82 px` | `0.00 px` | `0.039 px / 0.000 px` |
| `1× D-inf` | `4.07° / 2.87°` | `5.28 px` | `6.28 px` | `0.174 px / 0.000 px` |
| `4× D-inf` | `4.07° / 2.87°` | `5.26 px` | `3.07 px` | `0.039 px / 0.000 px` |
| `1× MFD (1.1)` | `0.30° / 0.21°` | `0.38 px` | `19.67 px` | `0.174 px / 0.003 px` |
| `4× MFD (1.1)` | `0.30° / 0.21°` | `0.38 px` | `9.83 px` | `0.039 px / 0.000 px` |
| `DAG baseline` *(square merge)* | `0.81° / 0.33°` | `1.05 px` | `0.00 px` | `0.143 px / 0.024 px` |
| **`DAG V2_iso`** *(ported)* | **`0.70° / 0.31°`** | **`0.90 px`** | **`0.00 px`** | **`0.106 px / 0.000 px`** |

#### 3b. Full-Disk Plane Merge Anisotropy (`r ≤ 34 → r ≥ 46`, 16 angles, `py benchmarks/test13_merge_bias.py`)

| DAG Merge Variant | `Max\|MeanLat\|` | `MaxRMS_Lat` | `0°` Outlets | `45°` Outlets | `22.5°` Outlets | `OutCV` | `MaxCyc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` *(square sub-cell)* | `0.128 px` | `0.731 px` | `270` | `98` | `87` | `0.576` | `0.000%` |
| `V1_shuffled` | `0.139 px` | `0.736 px` | `270` | `97` | `87` | `0.578` | `0.000%` |
| **`V2_iso_dist`** *(ported into `death_infill_solver.py`)* | `0.104 px` | `0.714 px` | **`95`** | **`95`** | **`89`** | **`0.039`** (`14.8×` lower) | `0.000%` |
| `V3_iso_conv` | `0.090 px` | `0.673 px` | `108` | `109` | `102` | `0.038` | `0.000%` |

#### 3c. Real DEM DAG & Depression-Tree Verification (`test13_merge_bias.py`, `test2`, `verify_audit.py`, `test8`, `test9`)

| Benchmark / DEM | Scope | Time | `Cycles` | `ReachEdge` | `Dead (all / Q≥100)` | `Mono<0.9` | Additional Verified Metrics |
|---|---|---:|---:|---:|---:|---:|---|
| **`test13` `jacksboro` (`344×403`)** | Ported `build_death_attenuated_dag` (`k=0.5`, `S=4`) | `16.79 s` | **`0.0000%`** | **`100.000%`** | **`0 / 0`** | `0.0056%` | `964,051` nodes |
| **`test13` `canyon_az` (`256×256`)** | Ported `build_death_attenuated_dag` (`k=0.5`, `S=4`) | `9.91 s` | **`0.0000%`** | **`100.000%`** | **`0 / 0`** | `0.0022%` | `500,628` nodes |
| **`test13` `meander_ms` (`256×256`)** | Ported `build_death_attenuated_dag` (`k=0.5`, `S=4`) | `6.71 s` | **`0.0000%`** | **`100.000%`** | **`0 / 0`** | `0.0857%` | `433,163` nodes |
| **`test13` `fan_nv` (`256×256`)** | Ported `build_death_attenuated_dag` (`k=0.5`, `S=4`) | `16.44 s` | **`0.0000%`** | **`100.000%`** | **`0 / 0`** | `0.0044%` | `500,954` nodes |
| **`test2` / `verify_audit` `COP30` (`360×360`)** | `ot_badlands`, `ot_canyon`, `ot_meander` (`sec4_repeat`) | `2.29–4.71 s` | **`0.000%`** | **`100.000%`** | **`0 / 0`** | `0.000%–0.001%` | `98.77%–99.49%` `D8_agree ≤ 3` |
| **Depression Tree (`test8`)** | 7 real DEMs + `test4` 3-bowl cascade | `1.22–3.96 s` | — | — | — | — | Volume vs `priority_flood(eps=0)`: `1.19e-13 – 1.08e-12` (`2.11e-14` cascade) |
| **Death-Attenuated Sweep (`test9`)** | `fan_nv`, `jacksboro`, `ot_badlands` (`k ∈ [0.25, 10]`) | — | **`0.0000%`** | — | **`0.0%` `FATE_STALL`** | — | `0.00e+00` DAG mass closure on analytic paraboloid |

---

### 4. Independent Landlab 2.11 Benchmark (`py benchmarks/test14_landlab_benchmark.py`)

#### 4a. Depression Volume (`k = 0`) & Aridity Equilibrium (`k > 0`) vs. Landlab `PriorityFloodFlowRouter`

| Terrain | `dx` | `TreeVol` | Landlab `LL_FillVol` | `RelErr` | Landlab `LL_Qout%` | `Q_out(k=0)` | `Q_out(k=2.5)` | `Q_out(k=10)` | `Vol(k=10)/k0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `test4_cascade` | `1.0` | `92,230.19` | `92,230.19` | **`2.11e-14`** | `100.000%` | `100.000%` | `67.920%` | `67.920%` | `2.362%` |
| `jacksboro` | `1.0` | `34,124.00` | `34,124.00` | **`2.80e-13`** | `100.000%` | `100.000%` | `86.015%` | `45.831%` | `94.875%` |
| `canyon_az` | `1.0` | `1,027.84` | `1,027.84` | **`4.50e-13`** | `100.000%` | `100.000%` | `97.825%` | `91.519%` | `97.116%` |
| `meander_ms` | `1.0` | `1,939.11` | `1,939.11` | **`5.05e-13`** | `100.000%` | `100.000%` | `51.011%` | `5.093%` | `18.404%` |
| `fan_nv` | `1.0` | `444.53` | `444.53` | **`1.76e-13`** | `99.870%` | `100.000%` | `98.184%` | `93.509%` | `81.092%` |
| `orogeny_256` *(coastal `z<=0`)* | `2.0` | `65,989.59` | `129,840.20` *(fills ocean bays)* | `4.92e-01` | `100.447%` | **`100.000%`** | `40.735%` | `9.188%` | `18.370%` |

*(Plus `outlet_mask` stall regression: `0` hillslope stalls across all 4 real DEMs with border `outlet_mask` enabled after adding `_outlet_dist_bfs` in `death_infill_solver.py`.)*

#### 4b. Analytic Routing & Ray-Stepper Quadrature vs. Landlab (`FlowDirectorD8`, `FlowDirectorDINF`, `FlowDirectorMFD`)

| Method | 16-Angle Plane `Max\|AngErr\|` / `RMS` | Plane `MeanSpread90` | Radial Cone `AngErr` / `Spread90` | `64×64` `Q/L_exact` (`0° / 22.5° / 45°`) |
|---|---:|---:|---:|---:|
| `Landlab D8` | `16.16° / 7.70°` | `0.00 px` | `+17.96° / 0.00°` | `1.016 / 0.660 / 0.721` |
| `Landlab DINF` | `4.07° / 2.87°` | `6.28 px` | `+6.38° / 18.94°` | `1.016 / 0.926 / 0.721` |
| `Landlab MFD` | `0.00° / 0.00°` | `15.72 px` | `+2.24° / 37.06°` | `1.016 / 1.315 / 1.395` |
| **`DAG V2_iso (S=4)` / `hybrid ray-step`** | **`0.60° / 0.28°`** (`0.77 px` max lat) | **`0.00 px`** | **`+1.05° / 0.00°`** | **`1.016 / 1.011 / 1.009`** *(ray-step)* |

#### 4c. Real-DEM Discharge & Outlet Agreement vs. Landlab `PriorityFloodFlowRouter` (`k = 0.0`)

| DEM | `Q_out/N` | `Cycles` | `Dead` | `Agree≤3` vs `LL_D8` *(vs `zf_D8`)* | `r_log10` (`D8 / Dinf / Quinn`) | `Med(DAG/D8)` (`3×3`) | `Med(DAG/MFD)` (`3×3`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `jacksboro` | `1.0000` | `0.0000%` | `0` | `83.78%` *(`99.28%`)* | `0.893 / 0.894 / 0.887` | `0.951` | `0.967` |
| `canyon_az` | `1.0000` | `0.0000%` | `0` | `99.07%` *(`99.07%`)* | `0.924 / 0.916 / 0.917` | `0.950` | `1.008` |
| `meander_ms` | `1.0000` | `0.0000%` | `0` | `98.59%` *(`97.87%`)* | `0.917 / 0.915 / 0.903` | `0.952` | `0.981` |
| `fan_nv` | `1.0000` | `0.0000%` | `0` | `21.01%` *(`91.92%`)* | `0.566 / 0.617 / 0.717` | `0.950` | `1.168` |

*(Note: On flat quantization terraces in `jacksboro` and the `-80 m` flat playa in `fan_nv`, `priority_flood_eps` vs. RichDEM's `PriorityFloodFlowRouter` choose different exit corners (`agree(zf_D8, LL_D8) = 84.35%` on `jacksboro`, `20.36%` on `fan_nv`).)*

#### 4d. Coupled Erosion Shootout vs. Landlab `FastscapeEroder` & `SpaceLargeScaleEroder`

| Benchmark / Model | Time | Closure | `SpillLip dlip` / `TotV` | `DownCanyon` / `Trunk_med` | `DeepFloor` / `Plugs (>1m / >0.5m)` | `DAG Q_out` / `MaxOcean` |
|---|---:|---:|---:|---:|---:|---:|
| **Dammed Valley (`96×96`):** `Landlab Fastscape (k=0)` | — | `n/a` | `-2.466 m` | `-6.011 m` | `-6.5964 m` *(drained)* | — |
| **Dammed Valley (`96×96`):** `Landlab SPACE (k=0)` | — | `n/a` | `-1.137 m` | `-5.648 m` | `-8.8463 m` *(drained)* | — |
| **Dammed Valley (`96×96`):** `hybrid_eroder (k=0.5)` | — | `6.95e-16` | `-0.120 m` | `-3.633 m` | **`+1.4178 m`** *(Brune trap)* | — |
| **Dammed Valley (`96×96`):** `hybrid_eroder (k=25.0)` | — | `2.54e-16` | `-0.116 m` | `-1.626 m` | **`+2.6760 m`** *(closed aggrad.)* | — |
| **`orogeny_256`:** `raw_orogeny` | `0.0 s` | — | `TotV = 16,242.4` (`660` roots) | `0.0000 m` (`0.0%`) | `0 / 0` | `26,446` / `-0.0030` |
| **`orogeny_256`:** `Landlab SPACE (k=0)` | **`40.2 s`** | `n/a` | `TotV = 10,647.4` (`578` roots) | **`-0.0771 m`** (`96.2%`) | **`0 / 0`** | `35,785` / `-0.0030` |
| **`orogeny_256`:** **`hybrid_eroder (k=2.5)`** | `81.2 s` | `1.75e-13` *(`test12`)* | `TotV = 14,873.0` (`604` roots) | `-0.0348 m` (`95.7%`) | `0 / 2` | `26,285` / **`0.0000`** |

---

### 5. NHDPlus HR Ground-Truth Validation (`py benchmarks/test15_nhd_validation.py`, `1343.7 s`)

Five USGS `WBDHU12` watersheds co-registered to unburned `30 m` 3DEP DEMs (`EPSG:5070`, `600 m` buffer, zero stream burning) comparing raw `DAG_V2_iso` and thin-saddle breached `DAG_Br2` (`breach_thin_saddles`, `max_width=2`) against Landlab `PriorityFloodFlowRouter` (`D8`, `Dinf`, `Quinn`, `D8_brch` with `depression_handler='breach'`, and `D8_onBr2` on the same breached DEM):

#### 5a. Centerline Localization (`H-NHD-1`) & Cumulative Drainage Area (`H-NHD-2`) vs. `NHDFlowline` / `TotDASqKM`

| Watershed (`HUC-12`, Shape, `A_th`) | Method | `p50_Rec` / `p90_Rec` | `Sym_p50` | `F1@1.5p` / `F1@3.0p` | `TotDASqKM` `r_log10` (`5×5` / `1×1`) | `Med(Q/TotDA)` (`5×5`) |
|---|---|---:|---:|---:|---:|---:|
| **`1_steep_ky`** (`051002040205`, `433×499`, `0.643 km²`) | **`DAG_V2_iso` / `DAG_Br2(21)`** | **`0.55` / `19.24 px`** | **`0.57` / `0.56 px`** | `0.665 / 0.696` | **`0.953`** / `0.202` | `0.89` (`66%` in `±25%`) |
| **`1_steep_ky`** | `LL D8 / Dinf / Quinn` | `0.70 / 0.70 / 0.70 px` | `0.67 / 0.68 / 0.76 px` | `0.672 / 0.672 / 0.627` *(1.5p)* | `0.955 / 0.955 / —` (`0.962` `onBr2`) | `0.93 / 0.91` |
| **`1_steep_ky`** | `LL_D8_brch` *(Landlab breach)* | `52.83 / 101.20 px` | `26.70 px` | `0.026 / 0.039` | `0.050` | `0.08` (`0%`) |
| **`2_meander_ms`** (`080302071002`, `473×416`, `1.225 km²`) | `DAG_V2_iso` / `DAG_Br2(28)` | `3.77` / `5.04 px` | `4.07` / `4.77 px` | `0.363` / `0.357` *(1.5p)* | `-0.083` / `-0.041` | `0.10` (`13%`) |
| **`2_meander_ms`** | `LL D8 / Dinf / Quinn / brch` | `3.50–3.65` (`129.7` `brch`) | `3.97–4.12` (`65.0` `brch`) | `0.353–0.356` (`0.003` `brch`) | `-0.136 / -0.133 / -0.022` | `0.10–0.11` |
| **`3_arid_ivanpah`** (`160600151300`, `1032×526`, `0.191 km²`) | `DAG_V2_iso` / `DAG_Br2(5)` | `0.74 / 2.55 px` | `10.13 px` | `0.118 / 0.214` | `+0.114` / `+0.113` | `0.10` (`4%`) |
| **`3_arid_ivanpah`** | `LL D8 / Dinf / Quinn` | `0.43–0.59 px` | `9.92–11.19 px` | `0.107–0.121` *(1.5p)* | `+0.002 / -0.006` | `0.07` (`3%–5%`) |
| **`4_kettle_mn`** (`070101050101`, `533×523`, `0.055 km²`) | **`DAG_V2_iso` / `DAG_Br2(165)`** | `0.59` → **`0.36 / 1.04 px`** | `22.76 / 22.95 px` | `0.082` → **`0.113 / 0.145`** | `-0.015` → **`+0.755`** | `2.60 / 2.72` |
| **`4_kettle_mn`** | `LL D8 / Dinf / brch / onBr2` | `0.74 / 0.71 / 1.74 / 0.57` | `24.17 / 23.77 / 17.28 / 24.34` | `0.069 / 0.073 / 0.143 / 0.091` | `-0.054 / -0.062 / -0.036 / +0.760` | `2.65 / 2.96` |
| **`5_reservoir_tn`** (`060102051105`, `912×881`, `0.004 km²`) | **`DAG_V2_iso` / `DAG_Br2(96)`** | **`0.18 / 0.53 px`** | **`2.86` / `2.85 px`** | **`0.379 / 0.513`** (`0.514` `Br2`) | **`0.935`** / `0.925` (`0.473` `1×1`) | `0.86` (`63%` in `±25%`) |
| **`5_reservoir_tn`** | `LL D8 / Dinf / Quinn / brch` | `0.42–0.47 px` | `3.15–3.35 px` | `0.295–0.310` *(1.5p)* | `0.939 / 0.942 / 0.025` | `0.88–0.89` |

#### 5b. Lakes & Playas vs. `NHDWaterbody` (`H-NHD-3`)

| Watershed (`mode`) | `WB_px` | `Tree_px` | `IoU_Tree` | `IoU_LL` | `WB ≥ 4 px` | `Playa closed @ k=10` | `Lake spilling @ k=2.5` | `MedSpillDist` | Key Mechanism / Finding |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `1_steep_ky` (`raw` / `Br2`) | `86` | `3,084` / `2,976` | `0.002` / `0.002` | `0.002` / `0.003` | `7` | `—` | `2 / 7` | `4.56 px` | `< 20 px` DEM noise pits + road fills dominate tiny `86 px` ponds in both `Tree` & `Landlab` |
| `2_meander_ms` (`raw` / `Br2`) | `699` | `18,519` / `17,774` | `0.026` / `0.025` | `0.026` / `0.026` | `14` | `—` | `13 / 14` → **`14 / 14`** | `11.70 px` | Flat ag levees/ditches (`FType=336`) dominate unburned `30 m` DEM |
| `3_arid_ivanpah` (`raw` / `Br2`) | `73,975` | `105,791` | **`0.699`** | **`0.699`** | `7` | **`3 / 3`** | **`4 / 4`** | `24.85 px` | `_active_mode` fix confirms `3/3` Playas closed at `k=10` (vs Landlab `k=0`: `0/3`) |
| `4_kettle_mn` (`raw` → `Br2`) | `16,391` | `37,620` → `31,262` | `0.387` → **`0.452`** | `0.377` → `0.437` | `203` | `—` | `182 / 203` → **`188 / 203`** | `69.34` → `69.26 px` | `breach_thin_saddles` drains road-dammed valley surcharge while keeping flat lakes intact |
| `5_reservoir_tn` (`raw` / `Br2`) | `8,835` | `12,246` / `11,295` | **`0.441`** / **`0.457`** | `0.428` / `0.443` | `12` | `—` | `7 / 12` | `8.23 px` | `_detect_surface_lakes` recovers hydro-flattened reservoir (`0.054 → 0.441 / 0.457` > Landlab) |

#### 5c. Wins vs. Conventional Models & Current NHD Modeling Limitations (`[RUN]`)
* **Where `droplet_hydrology` beats conventional Landlab (`D8`, `Dinf`, `Quinn`, `depression_handler='breach'`):**
  1. **Steep & reservoir channel localization:** `DAG_V2_iso` beats Landlab `D8`/`Dinf`/`Quinn` on `1_steep_ky` (`Sym_p50 = 0.56–0.57` vs `0.67–0.76 px`) and `5_reservoir_tn` (`p50_Rec = 0.18` vs `0.42–0.46 px`, `F1@1.5p = 0.379` vs `0.295–0.304`).
  2. **Hydro-flattened & road-culverted waterbodies:** `_detect_surface_lakes` + `breach_thin_saddles` beat Landlab `PriorityFloodFlowRouter` on `5_reservoir_tn` (`IoU = 0.441 / 0.457` vs `0.428 / 0.443`) and `4_kettle_mn` (`IoU = 0.452` vs `0.437`).
  3. **Targeted `1–2 px` breaching vs. global breaching:** `breach_thin_saddles` lifts `4_kettle_mn` `TotDASqKM r_log10` from **`-0.015` to `+0.755`** (and lifts Landlab `D8` on `z_br` to `+0.760`) without breaking steep/reservoir basins (`0.953` / `0.925`), whereas Landlab's `depression_handler='breach'` collapses on `1_steep_ky` (`r5 = 0.050`, `Sym_p50 = 26.70 px`), `2_meander_ms` (`r5 = -0.022`, `Sym_p50 = 65.04 px`), `4_kettle_mn` (`r5 = -0.036`), and `5_reservoir_tn` (`r5 = 0.025`).
  4. **Arid closed-basin separation:** `solve_aridity_equilibrium` (`k = 10`) closes **`3/3` mapped Playas** in `3_arid_ivanpah` while keeping **`4/4` lakes** spilling at `k = 2.5`; Landlab (`k = 0`) predicts `100%` spilling.
* **Current NHD accuracy limits (shared observability ceiling on unburned `30 m` DEMs with uniform `rain = 1.0`):**
  1. **Sub-`30 m` engineered drainage (`2_meander_ms`):** Buried culverts, `FType=336` ag ditches, and low levees are unresolved in `30 m` 3DEP (`Sym_p50 = 4.07 px`, `TotDASqKM r5 = -0.083` for `DAG` vs `3.97–4.12 px`, `-0.136` for Landlab). `breach_thin_saddles` also slightly degrades ultra-flat ditched floodplains (`4.07 → 4.77 px`, `LL_onBr2: 4.00 → 4.79 px`).
  2. **Uniform `rain = 1.0` & zero infiltration on arid fans/headwaters (`3_arid_ivanpah`, `4_kettle_mn`):** Recall is strong (`p50_Rec = 0.36–0.74 px`), but uniform runoff initiates synthetic channels on dry alluvial fans and kettle slopes (`p50_Prec = 19.52–45.55 px`, matching Landlab `19.41–48.12 px`) and yields low `TotDASqKM r5` (`+0.114`) on `3_arid_ivanpah` without orographic `rain(x, y)` + fan infiltration loss.
  3. **`1×1` centerline offset & `< 20 px` noise pits:** `1–2 px` vector-to-DEM offset drops `1×1` `TotDASqKM r_log10` (`0.202` / `0.473` vs `0.953` / `0.935` at `5×5`), and `~1.7k` `< 20 px` DEM noise pits cap `1_steep_ky` `NHDWaterbody` `IoU` at `0.002` (where blind `pre_resolve_micropits(5.0)` was rejected because it filled real small ponds). Higher-res `10 m`/`1 m` 3DEP and spatially varying precipitation/infiltration are scoped in [FUTURE_WORK.md](docs/FUTURE_WORK.md).

---

## Known Limits, Resolved Issues & Falsifications (`[RUN]`)

| Topic | Status | Measured Evidence | Reference |
|---|---|---|---|
| **Smooth-cone directional error (`mfd_field p=2`)** | `ACCEPTED TRADE-OFF (STOPPED)` | `0.9282°` max (`0.5568°` rms) on cones vs. strict downhill Lyapunov stability on real pit-filled DEMs; three `Horn 3×3` / `r=1` patches failed via cross-wall mixing and limit cycles. | [BLOCKERS.md](docs/BLOCKERS.md) |
| **`S=4` DAG merge-lattice anisotropy (`1.695×`, `OutCV = 0.576`)** | **`RESOLVED IN CODE`** | Square-cell merge (`baseline`) had `OutCV = 0.576` (`270` @ `0°` vs `87` @ `22.5°`); ported isotropic `3×3` sub-cell segment merging (`V2_iso_dist`) drops `OutCV` **`14.8×` to `0.039`** (`95 / 95 / 89`). | [death_infill_solver.py](droplet_hydrology/death_infill_solver.py), [test13_merge_bias.py](benchmarks/test13_merge_bias.py) |
| **`outlet_mask` adjacent-flat hillslope stalls** | **`RESOLVED IN CODE`** | Passing border `outlet_mask` stalled `1,455` (`jacksboro`), `71` (`canyon_az`), `234` (`meander_ms`), and `76` (`fan_nv`) droplets; fixed via `(z, tie, dist_out)` Lyapunov `_outlet_dist_bfs` (`0` stalls on all 4 DEMs). | [death_infill_solver.py](droplet_hydrology/death_infill_solver.py), [test14_landlab_benchmark.py](benchmarks/test14_landlab_benchmark.py) |
| **Hydro-flattened 3DEP reservoirs (`_detect_surface_lakes`)** | **`RESOLVED IN CODE`** | Added compact `tie > 0` surface-lake detection in `depression_tree.py`: `5_reservoir_tn` `IoU_Tree` rose **`0.054 → 0.441`** (`0.457` `Br2`, beating Landlab `0.428` / `0.443`) with `0` `test14` volume/stall regressions. | [depression_tree.py](droplet_hydrology/depression_tree.py), [test15_nhd_validation.py](benchmarks/test15_nhd_validation.py) |
| **`hybrid_eroder` vs. Landlab `SPACE` gap** | `OPEN REFINEMENT` | On `orogeny_256`, `hybrid_eroder` (`81.2 s`, `2` plugs `>0.5 m`, `TotV = 14,873.0`) trails Landlab `SPACE` (`40.2 s`, `0` plugs `>0.5 m`, `TotV = 10,647.4` at `k=0`), pointing to runtime & talus/hillslope refinement. | [test14_landlab_benchmark.py](benchmarks/test14_landlab_benchmark.py), [FUTURE_WORK.md](docs/FUTURE_WORK.md) |
| **`hybrid_eroder` `h_f` as hydraulic width** | `FALSIFIED` | On `256×256` `orogeny_raw.npz` (`n = 2,680` `S=4` DAG trunk nodes, `Q ≥ 1000`), `h_f` transect width vs. `Q` gives `b = 0.180`, `R² = 0.018`, `median W = 14.00` cells; width requires terrain cross-sections. | [HYBRID-RESULT.md](docs/HYBRID-RESULT.md) §4 |
| **`procgen/orogeny_eroded_k25.npz` snapshot** | `PENDING REFRESH` | Saved `1024×1024` artifact predates `hybrid_eroder.py`; re-run `py benchmarks/run_orogeny_coupled.py` to refresh. | [FUTURE_WORK.md](docs/FUTURE_WORK.md) §3 |
| **External NHD / NHDPlus HR ground-truth test** | **`EXECUTED (Stage 1b)`** | Validated on 5 HUC-12 basins (`30 m` 3DEP): `DAG` beats Landlab on steep/reservoir centerlines (`0.56–0.57` / `2.85–2.86 px`) and waterbody `IoU` (`0.457` / `0.452`), `breach_thin_saddles` lifts `4_kettle_mn` `r5` (`-0.015 → +0.755`), and `k=10` closes `3/3` Playas; unburned `30 m` `2_meander_ms` (`FType=336`) and uniform rain on `3_arid_ivanpah` remain shared DEM/forcing limits. | [NHD_TEST_PLAN.md](docs/NHD_TEST_PLAN.md), [EXPERIMENTS.md](docs/EXPERIMENTS.md) §21 |

---

## Documentation

| Document | Contents |
|---|---|
| [docs/HYBRID-RESULT.md](docs/HYBRID-RESULT.md) | Main hybrid eroder audit, bug fixes, and pre-registered benchmarks (H3/H4/H5) |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Full experimental record (Experiments 1–15b, §1–§22) |
| [docs/LESSONS.md](docs/LESSONS.md) | Legacy fixed-step erosion audit & lake-delta fragmentation lessons |
| [docs/MCDONALD2026_INSIGHTS.md](docs/MCDONALD2026_INSIGHTS.md) | Synthesis of McDonald & Cordonnier (2026) mechanisms grafted into `hybrid_eroder.py` |
| [docs/PREREGISTRATION_MCDONALD2026.md](docs/PREREGISTRATION_MCDONALD2026.md) | Pre-registered hypotheses & outcomes |
| [docs/BLOCKERS.md](docs/BLOCKERS.md) | Documented `mfd_field` blocker log (Rule 6) |
| [docs/FUTURE_WORK.md](docs/FUTURE_WORK.md) | Deferred extensions (cross-section widths, `1024×1024` refresh, bank slumping, GPU) |
| [docs/NHD_TEST_PLAN.md](docs/NHD_TEST_PLAN.md) | Pre-registered NHD / NHDPlus HR validation plan & Stage 1b `[RUN]` results across 5 HUC-12 regimes |
| [GEMINI.md](GEMINI.md) | Project rigor and provenance rules |
