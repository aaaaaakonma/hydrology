# McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks

**Status:** `hybrid_eroder.py` is now the **main eroder** of `droplet_hydrology` (exported as `droplet_hydrology.run_eroder` and `run_hybrid_eroder`); `coupled_eroder.py` was superseded and removed (not retained in `droplet_hydrology/`).

**Provenance:** Every number below is `[RUN]` — directly observed from executed scripts in this repository (Python 3.13 via `py`), with exact scope, parameters, and caveats preserved per [GEMINI.md](../GEMINI.md) and [PREREGISTRATION_MCDONALD2026.md](PREREGISTRATION_MCDONALD2026.md).

---

## Executive Summary

Grafting the quasi-static transport and momentum mechanics of McDonald & Cordonnier (SIGGRAPH / ACM TOG 2026) onto our topological lake/depression hydrology backbone ([hybrid_eroder.py](../droplet_hydrology/hybrid_eroder.py)) yielded strong wins **and** two clean falsifications/diagnostics:

1. **Directional Bias Eliminated (`[RUN]`):** Cell-wall midpoint ray-stepping + `|h_x| + |h_y|` anisotropic flux normalization cuts analytic `45°` plane discharge error from **`+30.6%` (`RMSE = 12.22`) down to `+1.0%` (`RMSE = 2.45`)**.
2. **Real-DEM Erosion Quality & Speed (`[RUN]`):** After fixing three integration bugs in `hybrid_eroder.py`, on the `256×256` `orogeny_raw.npz` crop (`k=2.5`, `160k` particles), `hybrid` runs **`1.88×` faster** (`63.1 s` vs `118.6 s`), drops free non-lake sediment plugs **`> 1 m` from `13 -> 0`** (`> 0.5 m` from `54 -> 3`, vs `1` / `29` in `coupled`), and deepens trunk (`Q ≥ 500`) incision (`-0.0167 m`, `86.7%` eroding vs `-0.0092 m`, `82.3%` in `coupled`) with **`1.75e-13` mass closure**.
3. **Stratified Sampling Crushes Uniform Sampling (`[RUN]`, PREREG H4 `SUPPORTED`):** At equal budget (`N = 0.125·K`), `2×4` block stratification beats uniform random sampling by **`3.112×` in relative SD (`~9.7×` variance reduction)** across `A ∈ [300, 3000]` (`3.731×` in `[1200, 3000]`), while uniform tracks Poisson `1/√(0.125·A)` within `1.013×`.
4. **Honest Limits & Falsifications (`[RUN]`):**
   - **PREREG H5 (`SUPPORTED`):** Even with zero directional error (`mfd_field p=1`), the `S=4` sub-grid DAG merge lattice exhibits **`1.695×`** track-density anisotropy (`0°` vs `11.25°/22.5°`; `2.830×` at `S=8`).
   - **H3 on `hybrid_eroder` `h_f` (`FALSIFIED`):** `hybrid_eroder`'s `h_f` does **not** scale cleanly as hydraulic width (`b = 0.180`, `R² = 0.018`, `median W = 14.00` cells) — channel width still requires terrain cross-sections.

---

## 1. Analytic Plane Directional Bias & Sampling (`ab_mcdonald.py` H1–H3) `[RUN]`

Command: `py droplet_hydrology/ab_mcdonald.py`

### H1 — Analytic Plane (`64×64`, interior `[16:48, 16:48]`, `seed=42`)
Because the active `[0.5, 62.5]²` square box has unequal exact upwind path length `L_exact_0.5` across angles (`31.00` @ `0°`, `33.46` @ `22.5°`, `36.31` @ `45°`; geometric ratio `1.171`), evaluating against `L_exact_0.5` directly isolates discretization error:

| Method | `Q / L_exact` @ `0°` | `Q / L_exact` @ `22.5°` | `Q / L_exact` @ `45°` | RMSE (`0° / 22.5° / 45°`) |
|---|---:|---:|---:|---|
| `A` (`fixed step=0.25`, no flux norm) | `1.016` | `1.227` (`+22.7%`) | `1.306` (`+30.6%`) | `0.50 / 8.83 / 12.22` |
| `B1` (`ray-stepper + |hx|+|hy|`) | **`1.016`** | **`1.012`** (`+1.2%`) | **`1.010`** (`+1.0%`) | **`0.50 / 2.42 / 2.45`** |

### H2 — Sample-Count Invariance (`64×64`, `22.5°`, 5 seeds `0..4`)
- `sample_ratio = 0.25`: `mean = 33.909 ± 0.068` (`0.11%` mean diff vs `1.0×`, `cell_rel_RMSE = 21.0%`)
- `sample_ratio = 0.50`: `mean = 33.937 ± 0.032` (`0.20%` mean diff vs `1.0×`, `cell_rel_RMSE = 13.3%`)
- `sample_ratio = 1.00`: `mean = 33.853 ± 0.023` (`0.05%` mean diff vs `1.0×`, `cell_rel_RMSE = 10.2%`)
- `sample_ratio = 2.00`: `mean = 33.829 ± 0.024` (`0.12%` mean diff vs `1.0×`, `cell_rel_RMSE = 8.7%`)

### H3 — Dammed Valley Routing (`64×64`, real `build_hydrology_snapshot` masks, `k=0.5`)
- `A (baseline)`: `299.8 ms | max = 1499.24 | south_row_sum = 3838.1`
- `B1 (ray-stepper)`: **`167.5 ms`** | `max = 1501.76 | south_row_sum = 3728.9`

---

## 2. Exact 1D Transport PDE Check (`∇·(φv) = S - Rφ`) `[RUN]`

Test setup: `32×64` plane, constant `v = (2.0, 0.0)`, `S = 1.0`, `sample_ratio = 1.0`, `seed = 0`, evaluated at `col = 40` (`exact = (1/R)·(1 - exp(-R·40/2))`).
*(Run immediately after fixing post-decay outflow accumulation to exact cell-averaged `(1 - exp(-u))/u` integration in `solve_quasi_static_transport`.)*

| Decay `R` | Exact `φ(40)` | Before Fix (`err`) | After Fix (`err`) |
|---:|---:|---:|---:|
| `0.0` | `20.0000` | `20.0000` (`+0.00%`) | `20.0000` (`+0.00%`) |
| `0.5` | `1.9999` | `1.8321` (`-8.4%`) | **`2.0204` (`+1.02%`)** |
| `2.0` | `0.5000` | `0.4286` (`-14.3%`) | **`0.5080` (`+1.59%`)** |
| `5.0` | `0.2000` | — | **`0.2017` (`+0.85%`)** |

---

## 3. Audit & Fix of `hybrid_eroder.py` on `orogeny_raw.npz` `256×256` Crop `[RUN]`

Crop: `orogeny_raw.npz[384:640, 256:512]`, `k = 2.5`, `c_brune = 1.0`, `5` epochs × `8` batches × `4,000` particles (`160k` total), `seed = 42`.

### Three Root Bugs Diagnosed & Fixed
1. **Missing spilling-lake teleportation:** `solve_quasi_static_transport` loaded `basin_spill_xy` and never used it, trapping hydrodynamic particles inside lakes (`sum_free` fell `-70%` and `Q_mom / Q_grid` collapsed to `0.005` on trunks).
2. **Unfilled `∇z` forcing in `update_hydrodynamics_step`:** Driving `v_f` with `upwind_downhill_grad(z)` instead of `z_eff` pulled water into unfilled micro-pits while erosion particles rescued onto `mfd_field(z_eff)`, re-creating trajectory-vs-`Q` sediment plugs.
3. **Out-of-phase EMA product (`h_f * v_f`) + `1/v` blowup:** Bootstrapping `v ≈ 0.018 m/s` on `1e-5` lake ramps spiked `h_new` (`164–234 m`); multiplying lagged `h_f` by accelerated `v_f` created fake `Q_mom` spikes up to **`203,780`** (`38×` `Q_grid`). Fixed via `v_floor = 0.1` for `h_new` and EMA of consistent `q_new = h_new * v_eff_h`.

### Before vs. After Comparison (`256×256` Orogeny Crop)

| Metric | `raw` | `coupled` (baseline) | `hybrid` (before fix) | `hybrid` (after fix) |
|---|---:|---:|---:|---:|
| Runtime | — | `118.6 s` | `109.8 s` | **`63.1 s`** |
| Mass closure | — | `1.60e-15` | `9.58e-17` | `1.75e-13` |
| Total eroded mass | — | `3416.0` | `2372.6` | `2434.1` |
| Pit volume `tot_V` | `16,497.4` | `14,708.6` | `16,018.8` | `15,112.3` |
| Free non-lake plugs `> 1 m` | — | `1` | `13` | **`0`** |
| Free non-lake plugs `> 0.5 m` | — | `29` | `54` | **`3`** |
| Trunk (`Q ≥ 500`) `med_dz` | — | `-0.0092 m` | `-0.0058 m` | **`-0.0167 m`** |
| Trunk (`Q ≥ 500`) `% eroding` | — | `82.3%` | `72.7%` | **`86.7%`** |
| `Q_mom max` (`Q_grid max ≈ 10.9k`) | — | — | `87,364.9` *(warmup)* | **`4,886.6`** |
| `med(max3×3(Q_mom)/Q_grid)` trunk | — | — | `0.005` *(1×1 warmup)* | **`0.603`** |
| `S=4` DAG `Q_out` | `26,757` | `26,284` | `25,854` | **`26,756`** |
| `S=4` DAG `cyc` / `stalls` | `0.0013%` / `18` | `0.0009%` / `3` | `0.0000%` / `0` | `0.0009%` / `2` |
| `max_ocean` / `min_land` | `-0.0030 / 0.0006` | `0.0000 / 0.0000` | `0.0000 / 0.0000` | `0.0000 / 0.0000` |

### `test12` Dammed Valley (`96×96`, `5×8×2,500`, `seed=42`)
- **Spilling (`k=0.5`):** `hybrid` (`24.11 s`, `closure=6.95e-16`) gets `dn_dz = -3.633 m`, `dlip = -0.120 m`, `er = 3928.7`, `lake_dep = 122.3` (vs `coupled` `57.80 s`, `dlip = -0.364 m`, `dn_dz = -3.944 m`, `er = 5835.1` — `coupled` applies unscaled `erode_rate` every `0.5`-cell step, `~2×` per cell).
- **Arid (`k=25.0`):** `hybrid` (`21.93 s`, `closure=2.54e-16`) aggrades closed lake floor (`floor_dz = +2.6760 m`, `lake_dep = 259.9`).

---

## 4. Pre-Registered Tests (H4, H5, H3) `[RUN]`

### PREREG H4 — Stratified `2×4` vs Uniform Random Sampling (`SUPPORTED`)
- **Scope:** Central `512×512` crop (`[256:768, 256:768]`) of `procgen/orogeny_eroded_k25.npz` (`sea_level=0.0`), `mfd_field(zf, p=2)`, `N = 0.125·K = 32,768` samples, `16` seeds, weight `8` per sample, reference `A = D8` on `zf` (`363.0 s`).
- **Pre-registered criterion:** `uniform rel_sd ÷ stratified rel_sd ≥ 2.0` in `A ∈ [300, 3000]` (falsified if `< 1.3`), and uniform tracks Poisson `1/√(0.125·A)` within `1.5×`.

| `A` bin (cells) | `n` cells | Uniform `med_rel_sd` | Stratified `med_rel_sd` | Ratio (`Uni / Strat`) | Poisson `1/√(0.125·A)` (`Uni / Pois`) |
|---|---:|---:|---:|---:|---:|
| `[300, 3000]` | `7,118` | `0.1029` | **`0.0331`** | **`3.112×`** | `0.1016` (`1.013×`) |
| `[300, 600]` | `2,593` | `0.1403` | **`0.0497`** | **`2.826×`** | `0.1404` (`1.000×`) |
| `[600, 1200]` | `2,272` | `0.1006` | **`0.0301`** | **`3.338×`** | `0.0989` (`1.018×`) |
| `[1200, 3000]` | `2,262` | `0.0650` | **`0.0174`** | **`3.731×`** | `0.0664` (`0.979×`) |

### PREREG H5 — Sub-Grid DAG Merge Lattice Isotropy (`SUPPORTED`)
- **Scope:** `256×256` planes `z = -(cosθ·x + sinθ·y)`, `mfd_field p=1` (`0.000°` direction error), `dot_thresh = 0.70`, `step = 0.25`, `seed = 0`, [test2_dag_extractor.py](../benchmarks/test2_dag_extractor.py), segments crossing `x cosθ + y sinθ = 100` in a `100`-cell central normal window.
- **Pre-registered criterion:** at `S=4`, `max / min` track density across `{0°, 11.25°, 22.5°, 33.75°, 45°}` `≥ 1.2` (falsified if `< 1.1`).

| Sub-grid `S` | `0.00°` | `11.25°` | `22.50°` | `33.75°` | `45.00°` | `max / min` ratio |
|---:|---:|---:|---:|---:|---:|---:|
| `S = 2` | `2.00/cell` | `1.37/cell` | `1.34/cell` | `1.34/cell` | `1.43/cell` | **`1.493×`** |
| `S = 4` | `4.00/cell` | `2.36/cell` | `2.36/cell` | `2.46/cell` | `2.54/cell` | **`1.695×`** |
| `S = 8` | `15.96/cell` | `5.64/cell` | `5.67/cell` | `5.94/cell` | `5.97/cell` | **`2.830×`** |

### H3 Check on `hybrid_eroder` `h_f` (`FALSIFIED` for `hybrid_eroder` `h_f`)
- **Scope:** `256×256` `orogeny_raw.npz` crop (`k=2.5`, `5×8×4000`, `seed=42`), `n = 2,680` (of `2,894`) `S=4` DAG trunk nodes (`Q ≥ 1000`), `±10`-cell perpendicular transects at `0.5` spacing on `h_f`, `W` = contiguous run `≥ 0.1 × transect_max`. *(Tests our `hybrid_eroder`'s `h_f`, not the standalone external `geotransport`/`soillib` binary.)*
- **Measured:** OLS **`b = 0.180`** (outside `[0.2, 1.0]`), **`R² = 0.018`** (`< 0.3`), **`median W = 14.00` cells** (`p25 = 5.00, p75 = 20.50`).
- **Consequence:** Hydraulic channel width cannot be read off `hybrid_eroder`'s `h_f` and must come from terrain cross-sections along DAG centerlines.
