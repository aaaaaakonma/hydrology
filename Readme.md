# Droplet Hydrology

**Continuous sub-cell droplet routing, topological depression-tree lake equilibrium ($k = E/P$), isotropic vector streamline DAG extraction, and momentum-coupled particle erosion on 2D heightmaps.**

**Provenance:** Every quantitative claim below is tagged `[RUN]` and comes directly from executed scripts in this repository (see [GEMINI.md](GEMINI.md) for pre-registration, anti-circularity, and provenance rules).

---

## Why This Exists & Scope

Standard terrain hydrology tools split across an awkward gap:

- **Eulerian grid routers (`D8`, `D-infinity`, `MFD`)** are fast and topologically clean, but force a trade-off between severe grid-angle locking (`D8`), lateral dispersion across hillslopes and cones (`D-inf`/`MFD`), and an implicit **$k = 0$ infinite-water assumption** (pit-filling every basin to its spill rim regardless of climate aridity).
- **Lagrangian particle & momentum eroders** (e.g., McDonald & Cordonnier 2026, `geotransport` / `soillib`) eliminate fixed-step grid artifacts and capture inertial flow, but do not track nested lake equilibrium levels, evaporative closed basins, or cycle-free vector river networks.

`droplet-hydrology` bridges both approaches in pure Python/NumPy/SciPy:

1. **Topological Depression Tree & Aridity Equilibrium** ([depression_tree.py](droplet_hydrology/depression_tree.py), [death_infill_solver.py](droplet_hydrology/death_infill_solver.py)) — $O(N \log N)$ nested contour merge/spill tree with hydro-flattened surface-lake detection (`_detect_surface_lakes`), optional `1–2 px` culvert breaching (`breach_thin_saddles`), and an $O(n_{\text{nodes}})$ steady-state climate balance ($k = E/P$) separating dry playas, partial terminal lakes, spilling lakes, and merged cascades.
2. **Isotropic `S=4` Vector Streamline DAG** ([death_infill_solver.py](droplet_hydrology/death_infill_solver.py)) — Stratified jittered droplets traced along downhill-monotone `mfd_field(z_eff, p=2)` (with loop-breaking D8 rescue), merged via `3×3` sub-cell segment distance into a cycle-free, zero-dispersion polyline DAG with evaporative lake attenuation ($\alpha = Q_{\text{out}}/Q_{\text{in}}$).
3. **Momentum- & Lake-Coupled Particle Eroder** ([hybrid_eroder.py](droplet_hydrology/hybrid_eroder.py), exported as `run_eroder` / `run_hybrid_eroder`) — Grafts McDonald & Cordonnier (2026) cell-wall midpoint ray-stepping, quasi-static transport ($\nabla \cdot (\phi\mathbf{v}) = S - R\phi$), anisotropic flux normalization, and depth-averaged momentum $(\mathbf{v}_f, h_f)$ onto the lake/aridity solver with Brune sediment trapping, horizontal lake-floor aggradation, and mass closure to $\sim 10^{-13}$–$10^{-16}$.

### What It Is Not (Intended Scope)
- **Not a transient shallow-water (Saint-Venant) flood model:** Solves steady-state geomorphological transport and network drainage, not time-varying storm hydrographs or backwater stages.
- **Not an engineered stormwater, groundwater, or glacial-melt simulator:** Uses steady, spatially uniform precipitation (`rain = 1.0`) and a single global aridity ratio `k = E/P`, without subsurface aquifers, karst seepage, or buried pipe networks.
- **Not a channel-width solver (yet):** `hybrid_eroder` depth `h_f` is falsified as hydraulic channel width (`R² = 0.018`); bankfull width/depth requires explicit terrain cross-sections along DAG trunks ([FUTURE_WORK.md](docs/FUTURE_WORK.md)).

---

## Quickstart

Requires `Python >= 3.11`, `numpy`, `scipy`, `matplotlib` (optional `[bench]` for Landlab 2.11 shootouts, `[nhd]` for USGS 3DEP + NHDPlus HR validation):

```bash
pip install -e .
pip install -e .[bench]   # optional: enables test14_landlab_benchmark.py
pip install -e .[nhd]     # optional: enables test15_nhd_validation.py
```

### Minimal Pipeline (`run_eroder` + Aridity Equilibrium + `S=4` DAG)

```python
import numpy as np
from droplet_hydrology import (
    run_eroder,
    build_depression_tree,
    compute_hillslope_and_spill_links,
    solve_aridity_equilibrium,
    build_death_attenuated_dag,
)

# 1. Erode a 2D heightmap with exact mass-conserving lake & momentum coupling
res = run_eroder(
    z0,
    cell_spacing=2.0,
    sea_level=0.0,
    k=2.5,            # aridity ratio E/P
    n_epochs=5,
    batches_per_epoch=8,
    batch_size=4000,
    seed=42,
)
z_eroded = res["z"]

# 2. Extract depression equilibrium and isotropic S=4 streamline DAG
outlet_mask = z_eroded <= 0.0
tree = build_depression_tree(z_eroded, outlet_mask=outlet_mask)
routing = compute_hillslope_and_spill_links(z_eroded, tree, seed=0, outlet_mask=outlet_mask)
eq = solve_aridity_equilibrium(tree, routing, k=2.5, rain=1.0)
dag = build_death_attenuated_dag(z_eroded, tree, eq, S=4, dot_thresh=0.70, seed=0, outlet_mask=outlet_mask)
# Outputs: dag["node_x"], dag["node_y"], dag["node_next"], dag["Q"], dag["Q_outlet_dag"], dag["droplet_fate"]
```

### Reproducing Benchmarks

| Command | Verification Scope |
|---|---|
| `py benchmarks/run_readme_benchmarks.py --full` | Reproduces core eroder, ray-stepper, PDE, DAG, and depression-tree tables ([README_TABLES.md](benchmarks/README_TABLES.md)) |
| `py droplet_hydrology/ab_mcdonald.py` | Ray-stepper directional bias, sample-count invariance, and dammed-valley routing A/B |
| `py benchmarks/test12_coupled_eroder.py` | Coupled eroder checks on synthetic dammed valley (`k=0.5`/`25.0`) and `256×256` `orogeny_raw.npz` crop |
| `py benchmarks/test13_merge_bias.py` | `S=4` DAG anisotropy and 16-angle plane / 5:1 V-valley / real-DEM comparisons |
| `py benchmarks/test14_landlab_benchmark.py` | Independent Landlab 2.11 shootout (`PriorityFloodFlowRouter`, `FastscapeEroder`, `SpaceLargeScaleEroder`) |
| `py benchmarks/test15_nhd_validation.py` | External USGS NHDPlus HR validation across 5 `WBDHU12` basins on unburned `30 m` 3DEP |
| `py benchmarks/run_orogeny_coupled.py` | Full `1024×1024` procedural orogeny erosion run |

---

## Verified Results (`[RUN]`)

*(Full per-DEM and multi-baseline tables live in [README_TABLES.md](benchmarks/README_TABLES.md), [HYBRID-RESULT.md](docs/HYBRID-RESULT.md), [NHD_TEST_PLAN.md](docs/NHD_TEST_PLAN.md), and [EXPERIMENTS.md](docs/EXPERIMENTS.md).)*

### 1. Analytic & PDE Ground Truth

| Benchmark | Setup | Key Verified Result | Reference |
|---|---|---|---|
| **Directional ray-stepper bias** | `64×64` planes (`0° / 22.5° / 45°`, interior `[16:48, 16:48]`) | Fixed `0.25` step overshoots **`+30.6%`** @ `45°` (`RMSE = 12.22`); ray-stepper + `|hx|+|hy|` cuts error to **`+1.0%`** (`Q/L_exact = 1.016 / 1.012 / 1.010`, `RMSE = 0.50 / 2.42 / 2.45`) | [README_TABLES.md](benchmarks/README_TABLES.md) §2 |
| **1D transport PDE** | `32×64`, `v=(2,0)`, `S=1`, col `40`, `R ∈ {0, 0.5, 2, 5}` | Exact cell-averaged decay matches analytic $\phi(40)$ to **`+0.00% / +1.02% / +1.59% / +0.85%`** | [README_TABLES.md](benchmarks/README_TABLES.md) §2 |
| **Sample-count invariance** | `64×64`, `22.5°`, `sample_ratio ∈ {0.25, 0.5, 1, 2}`, 5 seeds | Mean $Q$ invariant within **`0.05%–0.20%`** (`33.829–33.937`) | [README_TABLES.md](benchmarks/README_TABLES.md) §2 |
| **Stratified `2×4` sampling** | `512×512` eroded terrain, `N=0.125·K`, 16 seeds (`PREREG H4`) | **`3.112×`** lower relative SD (`0.1029 → 0.0331`) in `A ∈ [300, 3000]` (**`3.731×`** in `[1200, 3000]`) vs. uniform random | [HYBRID-RESULT.md](docs/HYBRID-RESULT.md) §4 |
| **Analytic paraboloid equilibrium** | `201×201` bowl (`H_spill=10`), `k ∈ [0.5, 20]` | Closed-form $h_{\text{eq}}$ within `0.000–0.230` (`|dh|=0.010` at `k=20`), **`0.00e+00`** DAG closure, `0` stalls | [README_TABLES.md](benchmarks/README_TABLES.md) §4 |
| **Dammed valley erosion** | `96×96` ridge-dammed V-valley (`100k` particles, `seed=42`) | **Spilling (`k=0.5`):** Brune trap + hungry water incises canyon **`-3.711 m`** (vs. uncoupled `+1.573 m` burial, Landlab `Fastscape`/`SPACE` `-6.011/-5.648 m` draining the lake floor `-6.60/-8.85 m`). **Arid (`k=25`):** aggrades closed floor **`+3.2569 m`** (`lake_dep = 366.0`), closure `4.61e-16`–`1.54e-15` | [README_TABLES.md](benchmarks/README_TABLES.md) §1, [test14](benchmarks/test14_landlab_benchmark.py) |

### 2. Vector DAG & Coupled Erosion vs. Eulerian Baselines and Landlab 2.11

| Benchmark | Baselines Compared | Key Verified Result | Reference |
|---|---|---|---|
| **16-angle tilted planes** | `1×/4× D4`, `D8`, `Rho8`, `D-inf`, `MFD`, `MFD-md`, `MD-inf`, Landlab | `DAG V2_iso` achieves **`0.60°–0.70°`** max angle error (`0.28°–0.31°` RMS) and **`0.00 px`** lateral spread (vs. `D8` `16.16°–20.30°` error, `D-inf` `4.07°` / `3.07–6.28 px` spread, `MFD` `9.83–19.67 px` spread) | [README_TABLES.md](benchmarks/README_TABLES.md) §3, [test14](benchmarks/test14_landlab_benchmark.py) |
| **Full-disk merge isotropy** | Square-cell `baseline` DAG (`r ≤ 34 → r ≥ 46`, 16 angles) | Isotropic `3×3` sub-cell segment merging (`V2_iso_dist`) cuts outlet count CV **`14.8×`** (`0.576 → 0.039`; `95 / 95 / 89` outlets at `0° / 45° / 22.5°`) with `0.000%` cycles | [README_TABLES.md](benchmarks/README_TABLES.md) §3 |
| **Divergent radial cone** | `z = 200 - r`, source at `r=10, 22.5° → r=66` | `DAG V2_iso`: **`-0.17°`** (`+1.05°` vs Landlab setup) with **`0.00°`** spread & `PeakFrac = 1.000` (vs. `4× D8` `+17.98°`, `D-inf` `11.13–21.63 px` spread, `MFD` `23.89–45.82 px` spread) | [README_TABLES.md](benchmarks/README_TABLES.md) §3, [test14](benchmarks/test14_landlab_benchmark.py) |
| **Depression volume (`k = 0`)** | `priority_flood(..., eps=0)` & Landlab `PriorityFloodFlowRouter` | Matches exact fill volume to **`1.19e-13 – 1.08e-12`** rel err across 7 real DEMs (`2.11e-14` on 3-bowl cascade), and `0` hillslope stalls with border `outlet_mask` | [README_TABLES.md](benchmarks/README_TABLES.md) §4, [test14](benchmarks/test14_landlab_benchmark.py) |
| **7 real DEMs (`S=4` DAG)** | `jacksboro`, `canyon_az`, `meander_ms`, `fan_nv`, `ot_badlands/canyon/meander` | **`0.0000%`** cycles, **`100.000%`** edge reach, **`0 / 0`** dead ends (`k=0.5`), `95.48%–99.49%` `D8` outlet agreement (`≤ 3 px`), `r_log10 = 0.90–0.93` on channeled DEMs (`0.71–0.83` on `fan_nv`) | [README_TABLES.md](benchmarks/README_TABLES.md) §3 |
| **`orogeny_256` erosion shootout** | `run_eroder (k=2.5)` vs. `uncoupled_160k` & Landlab `SPACE (k=0)` | **vs. `uncoupled_160k` (`README_TABLES`):** eliminates free non-lake plugs `> 1 m` (**`740 → 0`**, `> 0.5 m`: `1297 → 1`), deepens trunk incision (`-0.0248 m` / `96.2%` eroding vs `-0.0089 m` / `66.7%`), `1.59e-15` closure, `max_ocean = 0.0000`. **vs. Landlab `SPACE` (`test14`):** `SPACE` is faster (`35.5–40.2 s` vs `74.5–81.2 s`) with `0/0` plugs & deeper `k=0` incision (`-0.0771` vs `-0.0348 m`), while `hybrid` preserves coastal safety (`0.0000` vs `-0.0030`) and `k=2.5` closed lakes | [README_TABLES.md](benchmarks/README_TABLES.md) §1, [EXPERIMENTS.md](docs/EXPERIMENTS.md) §19 |

### 3. Independent External Ground Truth: USGS NHDPlus HR on Unburned `30 m` 3DEP (`test15_nhd_validation.py`)

Five USGS `WBDHU12` basins (`EPSG:5070`, `600 m` buffer, **zero stream burning**, `A_thresh` pinned from NHD perennial heads) benchmarked against Landlab `PriorityFloodFlowRouter` (`D8`, `Dinf`, `Quinn`, and `depression_handler='breach'`):

| Watershed (`HUC-12`) | Centerline `Sym_p50` (`DAG` / `DAG_Br2` vs `LL`) | `TotDASqKM r_log10` (`5×5`) | `NHDWaterbody IoU` (`Tree` / `Br2` vs `LL`) | Outcome & Mechanism |
|---|---|---|---|---|
| **`1_steep_ky`** (`051002040205`, `433×499`) | **`0.57` / `0.56 px`** vs `0.67–0.76 px` (`LL_brch: 26.70`) | **`0.953`** (`0.202` `1×1`) vs `0.955` (`LL_brch: 0.050`) | `0.002` vs `0.002–0.003` | **Win** on centerline localization; `< 20 px` DEM noise pits limit tiny `86 px` ponds in both models |
| **`2_meander_ms`** (`080302071002`, `473×416`) | `4.07` / `4.77 px` vs `3.97–4.12 px` (`LL_brch: 65.0`) | `-0.083` vs `-0.136..-0.022` | `0.026` / `0.025` vs `0.026` | **Shared DEM ceiling:** unburned `30 m` DEM misses `FType=336` ag ditches, culverts, and levees |
| **`3_arid_ivanpah`** (`160600151300`, `1032×526`) | `10.13 px` (`p50_Rec = 0.74`) vs `9.92–11.19 px` | `+0.114` vs `-0.006..+0.002` | **`0.699`** (`3/3` Playas closed @ `k=10`) vs `0.699` (`0/3`) | **Win** on arid lake closure (`3/3` Playas closed @ `k=10`, `4/4` lakes spilling @ `k=2.5`); uniform rain initiates false fan channels |
| **`4_kettle_mn`** (`070101050101`, `533×523`) | `22.76` / `22.95 px` (`p90_Rec: 3.34 → 1.04`) vs `17.28–24.17` | `-0.015` → **`+0.755`** (`LL_brch: -0.036`) | `0.387` → **`0.452`** vs `0.377` / `0.437` | **Win** via `breach_thin_saddles`: drains road fills without collapsing lakes (`LL_brch` fails across 4/5 basins) |
| **`5_reservoir_tn`** (`060102051105`, `912×881`) | **`2.86` / `2.85 px`** (`p50_Rec = 0.18`) vs `3.15–3.35 px` | **`0.935`** (`0.473` `1×1`) vs `0.939–0.942` (`LL_brch: 0.025`) | **`0.441` / `0.457`** vs `0.428` / `0.443` | **Win** on reservoir localization (`F1@1.5p = 0.379` vs `0.295–0.310`) & hydro-flattened lake IoU (`_detect_surface_lakes`) |

---

## Limitations & Known Trade-Offs

*(Past resolved bugfixes—such as `S=4` merge-lattice anisotropy, border `outlet_mask` stalls, and hydro-flattened reservoir missed detections—are logged in [EXPERIMENTS.md](docs/EXPERIMENTS.md) and [HYBRID-RESULT.md](docs/HYBRID-RESULT.md). The items below describe active limitations of the current codebase.)*

### 1. Physical & Climate Modeling Assumptions
- **Uniform steady-state forcing (`rain = 1.0`, single global `k = E/P`):** There is no orographic precipitation $P(x, y)$, elevation-dependent evaporation $E(z)$, soil infiltration loss, groundwater baseflow, or subsurface karst seepage. On arid basins (`3_arid_ivanpah`), uniform runoff keeps `3/3` terminal playas closed at `k=10`, but spawns spurious channels across dry alluvial fans (`p50_Prec = 19.52 px`, `TotDASqKM r5 = +0.114`).
- **Horizontal-only lake sedimentation:** `_deposit_lake_pool` aggrades trapped sediment uniformly from the basin floor up (`z <= h_spill`) rather than prograding shoreline deltas.

### 2. DEM Resolution, Engineered Drainage & Tie-Breaking Limits
- **Sub-grid engineered drainage on unburned `30 m` DEMs:** Buried culverts, narrow levees, and agricultural ditches (`2_meander_ms`, `FType=336`) are unresolved in `30 m` 3DEP, degrading all elevation-only routers (`Sym_p50 = 4.07 px`, `TotDASqKM r5 = -0.083`).
- **Conservative `1–2 px` breaching trade-off:** `breach_thin_saddles` rescues road-dammed kettle chains (`4_kettle_mn`: `TotDASqKM r5 -0.015 → +0.755`) without breaking steep basins, **but** slightly degrades ultra-flat ditched floodplains (`2_meander_ms` `Sym_p50: 4.07 → 4.77 px`), leaves `~1.7k` `< 20 px` DEM noise pits unbreached (`1_steep_ky` `IoU = 0.002`—where blind `pre_resolve_micropits(5.0)` was rejected because it erased real small ponds), and misses sloped river-arm tails on reservoirs (`5_reservoir_tn` `IoU = 0.457`).
- **Non-unique flat-surface tie-breaking:** On dead-flat playas and quantization terraces (`fan_nv`, `jacksboro`), sub-millimeter pit-fill ramps (`priority_flood_eps` vs. RichDEM) choose different exit corners (`agree(zf_D8, LL_D8) = 20.36%` on `fan_nv`, `84.35%` on `jacksboro`, while `DAG` agrees with `zf_D8` at `91.92%` and `99.28%`).
- **`1×1` exact-pixel centerline offset:** Continuous sub-cell DAG tracks can sit `1–2 px` off gridded `NHDFlowline` vectors at `30 m`, dropping `1×1` exact-pixel `TotDASqKM r_log10` (`0.202` / `0.473`) even when `5×5` reach correlation is `0.953` / `0.935`.

### 3. Eroder & Hydraulic Geometry Limits (`hybrid_eroder.py`)
- **`h_f` is falsified as channel width:** On `orogeny_256` trunks (`Q ≥ 1000`), `h_f` transect width fails to match hydraulic geometry (`b = 0.180`, `R² = 0.018`, `median W = 14.00` cells). Stage-2 NHD hydraulic-width validation (`H-NHD-4`) awaits centerline-perpendicular terrain cross-sections.
- **Runtime & missing talus/bank slumping vs. Landlab `SPACE`:** Pure Python/NumPy `hybrid_eroder` runs ~2× slower than Landlab `SPACE` on `orogeny_256` in `test14` (`74.5–81.2 s` vs. `35.5–40.2 s`). Zero thermal/talus relaxation preserves exact mass closure (`~1e-13`) and crisp canyons, but leaves steep knickpoints/coastal drops and `2–3` residual non-lake plugs `> 0.5 m` (`0` `> 1.0 m`). *(Note: `test14` compares `hybrid_eroder` at `k=2.5` against `SPACE` at `k=0`, since `SPACE` lacks aridity evaporation.)*

### 4. Discretization & Artifact Status
- **`mfd_field(z_eff, p=2)` smooth-cone error (`0.9282°` max / `0.5568°` rms):** Intentionally accepted after three failed `Horn 3×3` and `r=1` bilinear patch attempts ([BLOCKERS.md](docs/BLOCKERS.md)), which broke pit-filled real-DEM exit rates via cross-wall mixing and multi-sub-cell limit cycles.
- **CPU-only & unrefreshed `1024×1024` preview:** No GPU port yet, and [procgen/orogeny_eroded_k25.npz](procgen/orogeny_eroded_k25.npz) predates `hybrid_eroder.py` (re-run [run_orogeny_coupled.py](benchmarks/run_orogeny_coupled.py) to refresh).

---

## Repository Layout & Documentation

| Path | Role |
|---|---|
| [droplet_hydrology/__init__.py](droplet_hydrology/__init__.py) | Public API (`run_eroder`, `run_hybrid_eroder`, `build_depression_tree`, `breach_thin_saddles`, `compute_hillslope_and_spill_links`, `solve_aridity_equilibrium`, `build_death_attenuated_dag`, `build_hydrology_snapshot`, `FATE_*`) |
| [droplet_hydrology/hybrid_eroder.py](droplet_hydrology/hybrid_eroder.py) | Main McDonald-grafted momentum- & lake-coupled particle eroder |
| [droplet_hydrology/depression_tree.py](droplet_hydrology/depression_tree.py) | $O(N \log N)$ nested depression merge/spill tree, flat/surface-lake detector, and `breach_thin_saddles` |
| [droplet_hydrology/death_infill_solver.py](droplet_hydrology/death_infill_solver.py) | Aridity equilibrium solver, death-informed infill surface, and isotropic `S=4` vector DAG extractor |
| [droplet_hydrology/sediment_infill.py](droplet_hydrology/sediment_infill.py) | Phase-4 lake sediment infill & Brune hungry-water solver (`test11`) |
| [droplet_hydrology/ab_mcdonald.py](droplet_hydrology/ab_mcdonald.py) | Ray-stepper directional bias, sample-count invariance, and dammed-valley A/B suite |
| [droplet_hydrology/dem_loader.py](droplet_hydrology/dem_loader.py) | Real DEM loaders (`jacksboro`, AWS Terrarium `canyon_az` / `meander_ms` / `fan_nv`, OpenTopography `COP30`) |
| [droplet_hydrology/sim.py](droplet_hydrology/sim.py) | `priority_flood_eps`, `bilin`, and core grid helpers |
| [benchmarks/](benchmarks/) | Verification suites (`test1`–`test15`, `run_readme_benchmarks.py`, `run_orogeny_coupled.py`, `verify_audit.py`) |
| [procgen/](procgen/) | `1024×1024` procedural orogeny DEM (`orogeny_raw.npz`) and legacy preview (`orogeny_eroded_k25.npz`) |
| [geotransport/](geotransport/), [soillib/](soillib/) | Reference McDonald & Cordonnier (2026) CUDA/C++ repositories |
| [docs/HYBRID-RESULT.md](docs/HYBRID-RESULT.md) | `hybrid_eroder.py` audit, bug fixes, and pre-registered benchmarks (H3/H4/H5) |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Full experimental record (Experiments 1–15b) |
| [docs/NHD_TEST_PLAN.md](docs/NHD_TEST_PLAN.md) | Pre-registered NHDPlus HR validation plan & Stage 1 outcomes |
| [docs/BLOCKERS.md](docs/BLOCKERS.md) | Documented `mfd_field` blocker log (Rule 6) |
| [docs/FUTURE_WORK.md](docs/FUTURE_WORK.md) | Deferred extensions (orographic forcing, fan infiltration, cross-section widths, bank slumping, GPU) |
| [docs/MCDONALD2026_INSIGHTS.md](docs/MCDONALD2026_INSIGHTS.md) | Synthesis of McDonald & Cordonnier (2026) mechanisms & pitfalls |
| [docs/PREREGISTRATION_MCDONALD2026.md](docs/PREREGISTRATION_MCDONALD2026.md) | Pre-registered hypotheses & outcomes |
| [docs/LESSONS.md](docs/LESSONS.md) | Legacy fixed-step erosion audit & delta-fragmentation lessons |
| [GEMINI.md](GEMINI.md) | Project rigor and provenance rules |
