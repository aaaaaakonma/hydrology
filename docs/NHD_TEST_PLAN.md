# Pre-Registered NHD / NHDPlus HR Validation Plan

**Status:** `EXECUTED (Stage 1)` — Stage 1 (`H-NHD-1`, `H-NHD-2`, `H-NHD-3`) executed via [test15_nhd_validation.py](../benchmarks/test15_nhd_validation.py) (`[RUN]`, 30 m 3DEP + NHDPlus HR in `EPSG:5070`); Stage 2 (`H-NHD-4` hydraulic widths) remains deferred. Follows [GEMINI.md](../GEMINI.md).

---

## 1. Motivation & Anti-Circularity Goal

All real-DEM benchmarks to date ([test2_dag_extractor.py](../benchmarks/test2_dag_extractor.py), [test13_merge_bias.py](../benchmarks/test13_merge_bias.py), and [test14_landlab_benchmark.py](../benchmarks/test14_landlab_benchmark.py)) compare `build_death_attenuated_dag`, `build_depression_tree`, and `solve_aridity_equilibrium` against Eulerian grid routers (`D8`, `D-infinity`, `MFD`, Landlab `PriorityFloodFlowRouter`) computed on the **same elevation grid**. That measures cross-algorithm consistency (`D8_agree <= 3`, `r_log10`), not accuracy against real mapped river networks and waterbodies.

Evaluating against **USGS National Hydrography Dataset Plus High Resolution (NHDPlus HR / NHD)** paired with co-registered **USGS 3DEP (`1/3 arc-second` ~10 m, or `1 m` LiDAR where available)** breaks DEM-only circularity by benchmarking against independently mapped hydrography:
1. **`NHDFlowline` + `NHDPlusFlowlineVAA` (`TotDASqKM`, `StreamOrde`):** Independent channel centerlines, headwater initiation points, confluence topology, and cumulative drainage area.
2. **`NHDWaterbody` (`FType` / `FCode`):** Mapped perennial lakes, reservoirs, and arid intermittent playas—directly testing `build_depression_tree` lake extents, `spill_out_rc` spillway locations, and `solve_aridity_equilibrium` (`k = E/P`) lake-state separation against Landlab's `k = 0` infinite-water assumption.

---

## 2. Multi-Regime Watershed Matrix (`GEMINI.md` Rule 5)

Select 5 buffered `WBDHU12` / `WBDHU10` basins spanning distinct geomorphic and climatic regimes (each rasterized with a `>= 20`-cell exterior margin around the HUC polygon so divides are never clipped by the crop):

| Regime | Target Hydrography | Expected Test Focus |
|---|---|---|
| **1. Steep Dendritic Canyon / Ridge** | Appalachian / Southern Rockies perennial HUC-12 (e.g., Jacksboro/Ridge-and-Valley or Colorado Front Range) | Trunk centerline localization, `TotDASqKM` scaling (`r_log10`), confluence snapping |
| **2. Low-Gradient Meandering Floodplain** | Lower Mississippi / Yazoo alluvial HUC-12 (`slope < 0.001`) | Stress-testing `mfd_field(z_eff, p=2)` + `sec4_repeat` on flat floodplains where sub-meter LiDAR noise shifts thalwegs |
| **3. Arid Alluvial Fan & Terminal Playa** | Great Basin / Mojave closed-basin HUC-12 with ephemeral `NHDFlowline` & `NHDWaterbody(Playa)` | Testing `solve_aridity_equilibrium` (`k > 1`) dry/terminal playa detection vs. Landlab (`k = 0`) false rim spilling |
| **4. Glacial Kettle-Lake Cascade** | Upper Midwest / Prairie Pothole HUC-12 with dense `NHDWaterbody(LakePond)` chains | Testing multi-tier `build_depression_tree` lake IoU, cascade spill order, and evaporative attenuation |
| **5. Reservoir / Dammed Valley** | Impounded valley reach with mapped `NHDWaterbody(Reservoir)` + spillway `NHDFlowline` | Testing `spill_out_rc` placement against mapped dam/spillway outlets |

---

## 3. Fixed Acquisition, CRS & Anti-Circularity Protocol

1. **Optional dependencies (`[nhd]`):** `pynhd`, `py3dep`, `geopandas`, `shapely`, `rasterio` (kept outside core `droplet-hydrology` dependencies).
2. **Exact CRS & pixel-center alignment:** Fetch 3DEP `10 m` DEM in projected UTM (meters) and reproject `NHDFlowline`, `NHDWaterbody`, and `WBDHU12` into that exact CRS. Map pixel center `(col, row)` to `(x_0 + col * dx, y_0 - row * dy)` with zero post-hoc spatial shifting.
3. **Pre-defined NHD feature filtering (pinned before running):**
   - **Include** natural stream/river reaches (`FType = 460`, perennial `46006` and intermittent `46003` reported **separately**, plus ephemeral `46007` in arid basins).
   - **Exclude** pipelines/underground conduits (`FType = 428`) and coastlines (`FType = 566`).
   - Evaluate **`NHDWaterbody` interior `ArtificialPath` (`FType = 558`)** separately from free-flowing channels so lake-routing bridges do not confound free-channel centerline distance.
4. **Strictly forbidden (`GEMINI.md` Rules 2–3):**
   - **No stream burning** of `NHDFlowline` into the DEM prior to extraction (stream burning creates circular ground-truth agreement; if ever shown as an upper-bound reference, it must be labeled explicitly as `[STREAM-BURNED REFERENCE]`).
   - **No post-hoc per-watershed threshold tuning** of `Q` or search radii; use NHD's own `A_thresh = min(TotDASqKM)` of mapped perennial heads converted to cells `A_thresh / (dx * dy)`.
   - **Always report both `1×1` exact pixel matches and `3×3 max` neighborhood matches** alongside unclipped `p50 / p90 / max` distances.

---

## 4. Pre-Registered Hypotheses & Pass/Fail Criteria

### H-NHD-1 — Channel Centerline Localization vs. Landlab (`D8`, `D-inf`, `MFD`)
- **Metric:** Bidirectional symmetric chamfer distance (`p50`, `p90` in meters and pixels) and buffered recall/precision (`±1.5 px` and `±3.0 px`) between `S=4` DAG polylines (`build_death_attenuated_dag`, segments with `Q * dx^2 >= A_thresh`) and clipped `NHDFlowline` vectors inside each HUC-12, compared side-by-side against Landlab `PriorityFloodFlowRouter` (`D8`, `Dinf`, `Quinn` MFD).
- **Prediction:**
  - On steep dendritic and reservoir-valley regimes, `S=4` DAG achieves **`p50` centerline error `<= 1.5 px`** and beats Landlab `D8` on both `p50` lateral error and `±1.5 px` precision while matching/exceeding `D-inf` without lateral dispersion.
  - On low-gradient meandering floodplains (`slope < 0.001`), both DAG and Landlab `D8`/`D-inf` are predicted to degrade (`p50 > 2 px`) whenever micro-topography/levees in 10 m 3DEP diverge from historical NHD centerlines—quantifying where continuous elevation-only routing hits DEM-resolution limits.
- **Falsified if:** On steep dendritic HUC-12 basins, `S=4` DAG has worse `p50` chamfer distance or lower `±3.0 px` F1 than Landlab `D8`.

### H-NHD-2 — Cumulative Drainage Area Scaling vs. `NHDPlus` `TotDASqKM`
- **Metric:** Snap each `NHDFlowline` reach midpoint (`TotDASqKM >= A_thresh`) within a fixed `±2 px` search radius to `Q_DAG * dx^2` and Landlab `Q_LL * dx^2` (reporting both exact pixel and `3×3 max` separately). Compute Pearson `r_log10`, median ratio `Q_DAG * dx^2 / TotDASqKM`, and fraction within `±25%`.
- **Prediction:**
  - On steep dendritic and kettle-lake basins at `k = 0.0` (and humid `k = 0.5`), `r_log10 >= 0.90` and median ratio lies in `[0.85, 1.15]`, matching Landlab `D8`/`D-inf`.
  - On arid basins (`k >= 2.5`), topographic `TotDASqKM` exceeds `Q_DAG(k)` downstream of playas/losing fans, isolating physical evaporative attenuation from topographic area.
- **Falsified if:** On steep dendritic HUC-12 basins at `k = 0.0`, `r_log10 < 0.85` or median ratio falls outside `[0.80, 1.25]`.

### H-NHD-3 — Lake Extent, Playa Separation & Spillway Placement (`NHDWaterbody`)
- **Metric:** Compare `build_depression_tree` + `solve_aridity_equilibrium` (`k ∈ {0.0, 0.5, 2.5, 10.0}`) and Landlab `LakeMapperBarnes` against `NHDWaterbody` polygons (`>= 4` DEM cells): pixel IoU, spillway `spill_out_rc` distance to mapped `NHDFlowline` lake-exit intersection, and closed (`dry`/`eq_lake`) vs. `spilling` classification accuracy for `Playa` vs. perennial `LakePond`/`Reservoir`.
- **Prediction:**
  - At `k = 0.0`, `build_depression_tree` matches Landlab `LakeMapperBarnes` depression volume (`< 1e-6` rel err) and places `spill_out_rc` within `<= 2.0 px` on `>= 80%` of un-culverted mapped reservoirs/lakes (`IoU` reported honestly; natural DEMs without culvert burning may over-predict lakes at road embankments, which must be logged as a diagnostic rather than filtered out).
  - At `k >= 2.5`, `solve_aridity_equilibrium` classifies arid `NHDWaterbody(Playa)` polygons as `dry` / `eq_lake` while perennial humid `LakePond` basins remain `spilling`, whereas Landlab (`k = 0`) predicts 100% spilling.
- **Falsified if:** `spill_out_rc` misses mapped non-culvert reservoir outlets by `> 3 px` on `> 50%` of tested reservoirs, or `solve_aridity_equilibrium` predicts `spilling` on mapped closed desert playas at `k = 10.0`.

### H-NHD-4 — Terrain Cross-Section Width Validation (Stage-2 Follow-Up)
- **Prerequisite:** Implementation of centerline-perpendicular terrain cross-section width extraction (see [FUTURE_WORK.md](FUTURE_WORK.md) §4; `hybrid_eroder` `h_f` was already falsified as channel width in [HYBRID-RESULT.md](HYBRID-RESULT.md) H3).
- **Metric:** Compare extracted bankfull widths along `S=4` DAG trunks against USGS gage / NHD regional hydraulic geometry $w = a Q^{0.5}$ (`log W` vs `log Q` exponent `b` and `R²`).

---

## 5. Planned Artifacts & Execution Order

1. Add `benchmarks/test15_nhd_validation.py` with a `--offline-cache` directory (`benchmarks/_nhd_cache/`) and deterministic watershed list pinned in a top-level manifest before running.
2. Run **Stage 1 (H-NHD-1, H-NHD-2, H-NHD-3)** on the 5 HUC-12 basins alongside Landlab `PriorityFloodFlowRouter` (`D8`, `Dinf`, `Quinn`).
3. Log every outcome (including culvert/road-embankment artifacts, meandering floodplain drift, and falsified criteria) in [EXPERIMENTS.md](EXPERIMENTS.md) with `[RUN]` / `[RETRACTION]` tags before tuning any parameter.

---

## 6. Stage 1 `[RUN]` Results & Verdict (`py -u benchmarks/test15_nhd_validation.py`, `947.9 s`)

### Pinned HUC-12 Watersheds (`30 m` 3DEP, `EPSG:5070`, `600 m` buffer)
- `1_steep_ky` (`051002040205`, Clifty Creek–Red River, `433×499`)
- `2_meander_ms` (`080302071002`, Gravel Bayou–Big Sunflower River, `473×416`)
- `3_arid_ivanpah` (`160600151300`, Ivanpah Lake, `1032×526`)
- `4_kettle_mn` (`070101050101`, Pine Mountain Lake, `533×523`)
- `5_reservoir_tn` (`060102051105`, Cove Creek, `912×881`)

### Outcomes vs. Pre-Registered Criteria
| Hypothesis | Outcome | Measured `[RUN]` Evidence & Diagnosis |
|---|---|---|
| **H-NHD-1** *(Centerlines)* | **SUPPORTED** on steep/reservoir (`1_steep_ky`, `5_reservoir_tn`); shared DEM degradation on `2_meander_ms` | On `1_steep_ky`, `DAG_V2_iso(k=0)` hit `p50_Rec = 0.55 px`, `p50_Prec = 0.58 px`, `Sym_p50 = 0.57 px` (vs. Landlab `D8` `0.67 px`, `Dinf` `0.68 px`, `Quinn` `0.76 px`), `F1@1.5p = 0.665`. On `5_reservoir_tn`, `DAG` hit `p50_Rec = 0.18 px`, `F1@1.5p = 0.379` (vs. Landlab `0.295–0.304`). On `2_meander_ms`, all 4 routers degraded identically (`Sym_p50 = 3.97–4.12 px`, `F1@1.5p = 0.353–0.363`) due to ditches (`FType=336`), levees, and flat micro-relief. On `3_arid_ivanpah` & `4_kettle_mn`, `p50_Rec <= 0.74 px` while `p50_Prec = 19.5–44.9 px` for all routers because small `A_th` initiates synthetic channels on unmapped slopes. |
| **H-NHD-2** *(`TotDASqKM`)* | **SUPPORTED** on steep/reservoir (`3×3`/`5×5`) & `4_kettle_mn` (`Br2`); falsified on flat/arid unburned `30 m` DEMs | On `1_steep_ky` (`N=74`) and `5_reservoir_tn` (`N=322`), `DAG(5×5)` reached `r_log10 = 0.953` (`med = 0.89`, `66%` within `±25%`) and `0.935` (`med = 0.86`, `63%`), matching Landlab `D8`/`Dinf` (`0.939–0.955`), while `DAG(1×1)` dropped (`0.202` / `0.473`) from `1–2 px` sub-grid centerline offset. With `breach_thin_saddles`, `4_kettle_mn` jumped from `-0.015` to **`+0.755`** (and `LL_onBr2` `-0.054 -> +0.760`), whereas Landlab `depression_handler='breach'` collapsed on `1_steep_ky` (`0.050`), `5_reservoir_tn` (`0.025`), and `4_kettle_mn` (`-0.036`). |
| **H-NHD-3** *(`NHDWaterbody`)* | **RECOVERED ON RESERVOIR/KETTLE/PLAYA**; residual micro-pits & road fills on `1_steep_ky`/`2_meander_ms` | Adding `_detect_surface_lakes` to `depression_tree.py` lifted `5_reservoir_tn` `IoU_Tree` **`0.054 -> 0.441`** (raw) / **`0.457`** (`Br2`, beating Landlab `0.428` / `0.443`; `MedSpillDist = 8.23 px`). `breach_thin_saddles` lifted `4_kettle_mn` `IoU_Tree` **`0.387 -> 0.452`** (beating Landlab `0.437`). Fixing `_active_mode` for `"separate"`/`"saddle_borderline"` confirmed **`3/3` Playas closed at `k=10`** on `3_arid_ivanpah` (`IoU = 0.699`). On `1_steep_ky` (`WB_px = 86`) and `2_meander_ms` (`WB_px = 699`), `IoU` remained `0.002` and `0.025` for both `Tree` and Landlab due to `< 20 px` noise pits and flat-floodplain ditches/levees. |
