# Droplet Hydrology

Continuous droplet hydrology, topological depression-tree lake equilibrium, sub-cell streamline DAG extraction, and coupled particle erosion on 2D heightmaps.

**Provenance:** Every quantitative metric below is tagged `[RUN]` and comes directly from executed scripts in this repository (see [GEMINI.md](GEMINI.md) for rigor and provenance standards).

---

## Architecture

The solver couples three components in [droplet_hydrology/](droplet_hydrology/):

1. **Main Eroder — Hybrid Momentum-Coupled Particle Eroder ([hybrid_eroder.py](droplet_hydrology/hybrid_eroder.py), exported as `run_eroder` / `run_hybrid_eroder`)**
   - Grafts quasi-static linear transport quadrature ($\nabla \cdot (\phi \mathbf{v}) = S - R\phi$), cell-wall midpoint ray-stepping (`ray_stepsize_pixel_center`), anisotropic flux normalization, sample-count-invariant stratified spawning with temporal EMA ($\beta = 0.25$), and depth-averaged momentum $(\mathbf{v}_f, h_f)$ from McDonald & Cordonnier (SIGGRAPH / ACM TOG 2026) onto our topological lake and conservation backbone.
   - Couples `mfd_field(z_eff, p=2)` + D8 sub-cell repeat rescue, $3\times 3$ widened `Q` scaling with symmetric $Q^{-0.5}$ erosion/deposition relaxation, exact $2\times 2$ bilinear mass-conserving splatting with baselevel headroom clamping, closed-lake horizontal bed infill (`_deposit_lake_pool`), and Brune hungry-water spillway release (`spill_out_rc`).
   - Supersedes the fixed-step legacy baseline ([coupled_eroder.py](droplet_hydrology/coupled_eroder.py)).

2. **Depression Merge/Spill Tree & Aridity Equilibrium ([depression_tree.py](droplet_hydrology/depression_tree.py), [death_infill_solver.py](droplet_hydrology/death_infill_solver.py))**
   - $O(N \log N)$ nested depression contour/spill tree (`build_depression_tree`) matching `priority_flood(..., eps=0)` fill volume to $\sim 10^{-13}$–$10^{-14}$ relative error, with BFS open-terrace vs. closed-floor classification (`_classify_flats`).
   - Exact $O(n_{\text{nodes}})$ aridity equilibrium solver ($k = E/P$, `solve_aridity_equilibrium`) handling dry playas, partial terminal lakes, spilling lakes, saddle merges, and multi-tier cascades.

3. **Sub-Cell Vector DAG Streamline Extractor (`build_death_attenuated_dag` in [death_infill_solver.py](droplet_hydrology/death_infill_solver.py); standalone pit-filled extractor in [test2_dag_extractor.py](benchmarks/test2_dag_extractor.py))**
   - Traces stratified jittered droplets on the `S=4` sub-grid along `mfd_field(z_eff, p=2)` with stagnation + 8-step sub-cell repeat D8 fallback (`sec4_repeat`).
   - Merges nearly collinear tracks (`dot_thresh = 0.70`) directly into a directed acyclic graph, propagates drainage discharge $Q$ in topological Kahn order with exact lake evaporative attenuation $\alpha = Q_{\text{out}} / Q_{\text{in}}$, and classifies per-droplet causal fates (`FATE_OUTLET`, `FATE_PLAYA_DRY`, `FATE_LAKE_EQ`, `FATE_EVAP_SPILL`, `FATE_STALL`).

---

## Package & Repository Layout

| Path | Role |
|---|---|
| [droplet_hydrology/__init__.py](droplet_hydrology/__init__.py) | Public API (`run_eroder`, `run_hybrid_eroder`, `build_depression_tree`, `solve_aridity_equilibrium`, `build_death_attenuated_dag`, `build_hydrology_snapshot`) |
| [droplet_hydrology/hybrid_eroder.py](droplet_hydrology/hybrid_eroder.py) | Main McDonald-grafted momentum-coupled + lake-coupled eroder |
| [droplet_hydrology/coupled_eroder.py](droplet_hydrology/coupled_eroder.py) | Legacy fixed-step coupled eroder baseline + shared `build_hydrology_snapshot` and `_deposit_lake_pool` |
| [droplet_hydrology/depression_tree.py](droplet_hydrology/depression_tree.py) | Nested depression merge/spill tree extractor and flat classifier |
| [droplet_hydrology/death_infill_solver.py](droplet_hydrology/death_infill_solver.py) | Aridity equilibrium solver, death-informed infill surface, and `S=4` vector DAG extractor |
| [droplet_hydrology/sediment_infill.py](droplet_hydrology/sediment_infill.py) | Phase-4 lake sediment infill & Brune hungry-water trapping prototypes |
| [droplet_hydrology/sim.py](droplet_hydrology/sim.py) | `priority_flood_eps`, `bilin`, and core grid helpers |
| [droplet_hydrology/ab_mcdonald.py](droplet_hydrology/ab_mcdonald.py) | Pre-registered A/B suite comparing ray-stepper, sampling, PDE transport, and `hybrid_eroder` vs `coupled_eroder` |
| [benchmarks/](benchmarks/) | Verification suites (`test1`–`test12`, `verify_audit.py`) and full `1024×1024` runner ([run_orogeny_coupled.py](benchmarks/run_orogeny_coupled.py)) |
| [docs/](docs/) | Experiment logs, audit results, pre-registration, blockers, and future work |

---

## Quickstart

Install in editable mode (`Python >= 3.11`, `numpy`, `scipy`, `matplotlib`):

```bash
pip install -e .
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

# 2. Extract the death-informed S=4 streamline DAG on the eroded surface
outlet_mask = z_eroded <= 0.0
tree = build_depression_tree(z_eroded, outlet_mask=outlet_mask)
routing = compute_hillslope_and_spill_links(z_eroded, tree, seed=0, outlet_mask=outlet_mask)
eq = solve_aridity_equilibrium(tree, routing, k=2.5, rain=1.0)
dag = build_death_attenuated_dag(z_eroded, tree, eq, S=4, dot_thresh=0.70, seed=0, outlet_mask=outlet_mask)
# dag["node_x"], dag["node_y"], dag["node_next"], dag["Q"], dag["Q_outlet_dag"]
```

### Key Benchmark Commands

```bash
py benchmarks/test12_coupled_eroder.py      # Hybrid eroder verification (dammed valley + 256x256 orogeny crop)
py droplet_hydrology/ab_mcdonald.py         # Ray-stepper directional bias, sample invariance, routing A/B
py benchmarks/run_orogeny_coupled.py        # Full 1024x1024 procgen/orogeny_raw.npz run (--eroder hybrid|coupled)
py benchmarks/test2_dag_extractor.py        # Standalone S=4 DAG extractor across 7 real DEMs
py benchmarks/verify_audit.py               # Unconfounded 2x2 stepper matrix, cone/plane sweep, DAG fallbacks
```

---

## Verified Metrics (`[RUN]`)

### 1. Main Hybrid Eroder vs. Baselines

**`orogeny_raw.npz` `256×256` Crop (`[384:640, 256:512]`, `k = 2.5`, `dx = 2.0`, `sea_level = 0.0`, `160k` particles, `seed = 42`):**
*(Sources: [HYBRID-RESULT.md](docs/HYBRID-RESULT.md) §3 and `py benchmarks/test12_coupled_eroder.py`)*

| Metric | `raw_orogeny` | `uncoupled_160k` | `coupled` (legacy baseline) | `hybrid` (main eroder) |
|---|---:|---:|---:|---:|
| Runtime (`5×8×4,000`) | — | `8.9 s` | `118.6 s` | **`63.1 s`** (`1.88×` faster vs `coupled`) |
| Mass closure error | — | — | `1.60e-15` | **`1.75e-13`** |
| Depression roots / micro-pits (`V ≤ 2`) | `667` / `500` | `724` / `594` | `598` / `451` | **`610` / `455`** |
| Total pit volume `tot_V` | `16,497.4` | `14,256.5` | `14,708.6` | `15,112.3` |
| Free non-lake plugs `> 1.0 m` / `> 0.5 m` | — | — | `1` / `29` | **`0`** / **`3`** |
| Trunk (`Q ≥ 500`) `med_dz` / `% eroding` | — | — | `-0.0092 m` / `82.3%` | **`-0.0167 m`** / **`86.7%`** |
| `S=4` DAG `Q_out` | `26,757` | `28,281` | `26,284` | **`26,756`** |
| `S=4` DAG `cycles` / `stalls` | `0.0013%` / `18` | `0.0011%` / `488` | `0.0009%` / `3` | **`0.0009%` / `2`** |
| `max_ocean` (coastal safety `≤ 0.0`) | `-0.0030` | `-0.0030` | `0.0000` | **`0.0000`** |

**Synthetic Dammed Valley (`96×96`, `5×8×2,500 = 100k` particles, `seed = 42`, `py benchmarks/test12_coupled_eroder.py`):**
- **Spilling (`k = 0.5`):** `hybrid` achieves `closure = 6.95e-16`, incises spillway lip `20.466 -> 20.345 m` (`dlip = -0.120 m`) and downstream canyon **`mean_dz = -3.633 m`** (vs. uncoupled baseline dumping `+1.573 m` in the downstream canyon and `+3.111 m` in the upstream basin).
- **Arid terminal (`k = 25.0`):** `hybrid` achieves `closure = 2.54e-16` and traps closed-lake sediment smoothly onto the basin floor (`deep_floor mean_dz = +2.6760 m`, `lake_dep = 259.9`).

---

### 2. Ray-Stepper Transport, Directional Bias & Stratified Sampling (`ab_mcdonald.py`, H4)

- **Analytic Plane Directional Bias (`64×64`, interior `[16:48, 16:48]`, `seed = 42`, `py droplet_hydrology/ab_mcdonald.py`):**
  Comparing `Q / L_exact_0.5` (`L_exact_0.5 = 31.00 @ 0°`, `33.46 @ 22.5°`, `36.31 @ 45°`):
  - Fixed `step = 0.25` (no flux norm): `1.016 @ 0°`, `1.227 (+22.7%) @ 22.5°`, `1.306 (+30.6%) @ 45°` (`RMSE = 0.50 / 8.83 / 12.22`).
  - Ray-stepper + `|h_x| + |h_y|` flux norm: **`1.016 @ 0°`, `1.012 (+1.2%) @ 22.5°`, `1.010 (+1.0%) @ 45°`** (`RMSE = 0.50 / 2.42 / 2.45`).
- **Exact 1D Transport PDE $\nabla \cdot (\phi \mathbf{v}) = S - R\phi$ (`32×64`, `v = (2.0, 0.0)`, `S = 1.0`, col `40`):**
  With exact cell-averaged $(1 - e^{-u})/u$ decay integration: `R = 0.0 -> +0.00%`, `R = 0.5 -> +1.02%`, `R = 2.0 -> +1.59%`, `R = 5.0 -> +0.85%`.
- **Sample-Count Invariance (`64×64`, `22.5°`, 5 seeds):** Across `sample_ratio ∈ {0.25, 0.50, 1.00, 2.00}`, mean $Q$ stays within `0.05%–0.20%` of the `1.0×` reference.
- **Stratified `2×4` vs. Uniform Random Sampling (PREREG H4 `SUPPORTED`, `512×512` eroded terrain, `N = 0.125·K`, 16 seeds):**
  `2×4` block stratification cuts relative SD by **`3.112×`** across `A ∈ [300, 3000]` (`~9.7×` variance reduction; `3.731×` in `[1200, 3000]`), while uniform tracks Poisson $1/\sqrt{0.125 A}$ within `1.013×`.

---

### 3. `S=4` Vector DAG Extractor & Continuous Hydrology ([EXPERIMENTS.md](docs/EXPERIMENTS.md) §3–4, §11–12)

- **Direct `S=4` DAG Extraction on 7 Real DEMs (`test2_dag_extractor.py`, `dot_thresh = 0.70`, `seed = 0`):**
  - Across `jacksboro`, `canyon_az`, `meander_ms`, `fan_nv`, `ot_badlands`, and `ot_canyon`: **`99.99%–100.00%`** `reaches_edge`, **`0 / 0`** interior dead-ends, **`0.000%–0.002%`** cycles, **`0.000%–0.001%`** monotonicity drops (`mono < 0.9`), **`97.71%–99.49%`** `D8_agree ≤ 3`, and `1.00 s – 2.76 s` runtime (`14×` faster than `sim2.py`'s `33 s` on `jacksboro`).
  - On `ot_meander` (`360×360` radar-flattened Mississippi floodplain), adding the `sec4_repeat` D8 fallback (`verify_audit.py` Check C) improves `reaches_edge` from `95.43% ->` **`100.000%`**, drops dead-ends `2 ->` **`0`** and cycles `0.0078% ->` **`0.0000%`**, with `0.0000%` `mono < 0.9` in **`4.71 s`**.
- **Analytic Orientation & Dispersion (`test1_analytic_shootout.py`, `verify_audit.py` Check B):**
  - Plane `max |err|`: `mfd_field p=1` = `0.000°`, `mfd_field p=2` = `0.787°` (vs. `1× D8` `±15.07°`, `1× D-inf` `+4.06°`).
  - Radial cone (`r = 65`): `mfd_field p=2` mean angle error = `-0.08°` (`0.00°` spread) vs. `4× D8` `+17.93°` and `4× D-inf` `+6.94°` (`9.71°` spread).
- **Depression Tree & Death-Attenuated DAG (`test8`, `test9`):**
  - `build_depression_tree` matches `priority_flood(..., eps=0)` volume within `1.19e-13 – 1.08e-12` across all 7 real DEMs (`2.11e-14` on `test4` 3-bowl cascade).
  - `build_death_attenuated_dag` achieves **`0.0%` `FATE_STALL`** and **`0.0000%` cycles** across `k ∈ {0.25, 1.0, 2.5, 5.0, 10.0}` on `fan_nv`, `jacksboro`, and `ot_badlands`, with `0.00e+00` DAG mass closure on the analytic paraboloid basin.

---

## Known Limits & Falsifications (`[RUN]`)

1. **Smooth-cone directional error (`~0.93°` max, [BLOCKERS.md](docs/BLOCKERS.md)):** `mfd_field(zf, p=2)` trades `0.9282°` max (`0.5568°` rms) error on smooth cones for strict downhill Lyapunov stability on real pit-filled DEMs; three `Horn 3×3` / equal-radius `r=1` patches failed on real DEMs due to cross-wall mixing and limit cycles.
2. **`S=4` DAG merge-lattice anisotropy (`1.695×`, [HYBRID-RESULT.md](docs/HYBRID-RESULT.md) H5):** Even with exact `0.000°` `mfd_field p=1` plane headings, the `S=4` integer sub-grid merge lattice produces `4.00` tracks/cell at `0°` vs. `2.36` tracks/cell at `11.25°/22.5°` (`1.695×`; `2.830×` at `S=8`).
3. **`hybrid_eroder` `h_f` is not channel width (`FALSIFIED`, [HYBRID-RESULT.md](docs/HYBRID-RESULT.md) H3):** On `256×256` `orogeny_raw.npz` (`n = 2,680` `S=4` DAG trunk nodes with `Q ≥ 1000`), `h_f` transect width vs. `Q` yields `b = 0.180`, `R² = 0.018`, `median W = 14.00` cells. Hydraulic width must be extracted from terrain cross-sections along DAG centerlines.

---

## Documentation

- [docs/HYBRID-RESULT.md](docs/HYBRID-RESULT.md) — Main hybrid eroder audit, bug fixes, and pre-registered benchmarks (H3/H4/H5)
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Full experimental record (Experiments 1–17)
- [docs/LESSONS.md](docs/LESSONS.md) — Legacy fixed-step erosion audit & lake-delta fragmentation lessons
- [docs/MCDONALD2026_INSIGHTS.md](docs/MCDONALD2026_INSIGHTS.md) — Synthesis of McDonald & Cordonnier (2026) mechanisms grafted into `hybrid_eroder.py`
- [docs/PREREGISTRATION_MCDONALD2026.md](docs/PREREGISTRATION_MCDONALD2026.md) — Pre-registered hypotheses & outcomes
- [docs/BLOCKERS.md](docs/BLOCKERS.md) — Documented `mfd_field` blocker log (Rule 6)
- [docs/FUTURE_WORK.md](docs/FUTURE_WORK.md) — Deferred extensions (cross-section widths, `1024×1024` refresh, bank slumping, GPU)
- [GEMINI.md](GEMINI.md) — Project rigor and provenance rules
