# Graph Report - Droplet hydrology  (2026-12-01)

## Corpus Check
- 110 files · ~113,367 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 22 file(s) not represented in the graph (top: .npy 9, (none) 7, .zip 2)

## Summary
- 1255 nodes · 2475 edges · 84 communities (74 shown, 10 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 137 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `42d707d9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- morton2D.h
- verify_audit.py
- bowl.py
- test12_coupled_eroder.py
- erosion.cu
- sample_t<T, 2, 1>
- McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks
- test4_bowl_cascade.py
- test1_analytic_shootout.py
- test13_merge_bias.py
- Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned
- 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)
- Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs
- erosion_map.cu
- tiff
- tensor
- 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)
- 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)
- 16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`)
- 3. Experiment 1 — Analytic Baseline Shootout (`benchmarks/test1_analytic_shootout.py`)
- 5. Experiment 3 — Plain Continuous Gradient on Eroded & Float DEMs (`benchmarks/test3_eroded_terrain.py` & `verify_audit.py` Check A)
- 6. Experiment 4 — 3-Bowl Cascade + Saddle Merge (`benchmarks/test4_bowl_cascade.py` & `verify_audit.py` Check E)
- 8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)
- 9. Experiment 7 — Hybrid `Horn 3×3` + `mfd_field` Fallback (`benchmarks/test7_hybrid_horn_mfd.py`)
- test2_dag_extractor.py
- param_t
- util.cpp
- yield_t
- soillib/python/source/glm.hpp
- FastNoiseLite
- sample_t<T, 1, 1>
- graph.cu
- matplotlib_pyplot
- test7_hybrid_horn_mfd.py
- noise_param_t
- Droplet Hydrology
- mesh
- FractalType
- filter.cu
- ab_mcdonald.py
- sample_t<T, 2, 1>
- silt
- extract.py
- DomainWarpType
- grad.cu
- .DoSingleDomainWarp
- erosion_gpu_multiscale.py
- death_infill_solver.py
- sediment_infill.py
- analytic_error_plot.py
- Future Work — Droplet Hydrology
- build_depression_tree
- _deposit_lake_pool
- path/path.cu
- 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)
- Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1
- matplotlib
- diag4.py
- soillib
- CellularReturnType
- soillib/__init__.py
- time
- Droplet Hydrology — Project Guidelines & Rigor Standards
- geotransport/path.cu
- CellularDistanceFunction
- test5_horn_decoupled.py
- Lookup
- TransformType3D
- 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)
- numpy
- mfd_field
- run_ot_meander_dag_variant
- droplet-hydrology
- geotransport
- soillib
- soillib.hpp
- D4_t
- gradient.cu
- McDonald & Cordonnier (2026) — Insights & Graftable Mechanisms for Droplet Hydrology
- 13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`)
- dem_process.py
- 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)
- FastNoiseLite.h

## God Nodes (most connected - your core abstractions)
1. `FastNoiseLite` - 89 edges
2. `param_t` - 39 edges
3. `build_death_attenuated_dag()` - 21 edges
4. `run_hybrid_eroder()` - 21 edges
5. `build_depression_tree()` - 20 edges
6. `tiff` - 18 edges
7. `Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned` - 18 edges
8. `noise_param_t` - 17 edges
9. `meta_t` - 17 edges
10. `build_hydrology_snapshot()` - 17 edges

## Surprising Connections (you probably didn't know these)
- `Failures Caught & Fixed Along the Way` --references--> `solve_aridity_equilibrium()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/death_infill_solver.py
- `Pre-Registered Hypotheses & Architecture` --references--> `solve_aridity_equilibrium()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/death_infill_solver.py
- `The 3 Failed Approaches & Evidence` --references--> `priority_flood_eps()`  [INFERRED]
  docs/BLOCKERS.md → droplet_hydrology/sim.py
- `Results `[RUN]`` --references--> `priority_flood_eps()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/sim.py
- `Results `[RUN]`` --references--> `priority_flood_eps()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/sim.py

## Import Cycles
- 2-file cycle: `droplet_hydrology/__init__.py -> droplet_hydrology/coupled_eroder.py -> droplet_hydrology/__init__.py`
- 3-file cycle: `droplet_hydrology/__init__.py -> droplet_hydrology/hybrid_eroder.py -> droplet_hydrology/coupled_eroder.py -> droplet_hydrology/__init__.py`

## Communities (84 total, 10 thin omitted)

### Community 0 - "morton2D.h"
Cohesion: 0.05
Nodes (54): compute2D_ET_LUT_encode(), m2D_d_for_ET(), m2D_d_LUT(), m2D_d_LUT_ET(), m2D_d_magicbits(), m2D_d_sLUT(), m2D_d_sLUT_ET(), m2D_e_for_ET() (+46 more)

### Community 1 - "verify_audit.py"
Cohesion: 0.23
Nodes (6): check_3_real_and_eroded_lifetimes(), bilin(), make_droplet_eroded_terrain(), test_plain_gradient(), check_a_unconfounded_2x2(), check_f_test7_limit_cycles()

### Community 2 - "bowl.py"
Cohesion: 0.18
Nodes (10): A_of_V(), droplets(), h_of_V(), make_terrain(), predict(), qout(), simulate(), rhs() (+2 more)

### Community 3 - "test12_coupled_eroder.py"
Cohesion: 0.29
Nodes (6): check_1_2_3_dammed_valley(), check_4_orogeny_crop_shootout(), eval_plain_grad_exit(), run_uncoupled_particle_baseline(), bilin(), solve_aridity_equilibrium()

### Community 4 - "erosion.cu"
Cohesion: 0.29
Nodes (19): __albedo_discharge(), __albedo_layer(), __albedo_stratum(), block(), __layer_merge(), __mass_creep(), __normalize_debris(), __normalize_fluvial() (+11 more)

### Community 5 - "sample_t<T, 2, 1>"
Cohesion: 0.15
Nodes (6): sample_t, sample_t<T, 2, 1>, Dim, l0, Order, sample_t<T, 2, 1> sample_t<T, 2, 1>::gather()

### Community 6 - "McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks"
Cohesion: 0.14
Nodes (14): 1. Analytic Plane Directional Bias & Sampling (`ab_mcdonald.py` H1–H3) `[RUN]`, 2. Exact 1D Transport PDE Check (`∇·(φv) = S - Rφ`) `[RUN]`, 3. Audit & Fix of `hybrid_eroder.py` on `orogeny_raw.npz` `256×256` Crop `[RUN]`, 4. Pre-Registered Tests (H4, H5, H3) `[RUN]`, Before vs. After Comparison (`256×256` Orogeny Crop), Executive Summary, H1 — Analytic Plane (`64×64`, interior `[16:48, 16:48]`, `seed=42`), H2 — Sample-Count Invariance (`64×64`, `22.5°`, 5 seeds `0..4`) (+6 more)

### Community 7 - "test4_bowl_cascade.py"
Cohesion: 0.07
Nodes (23): check_1_ot_badlands_storm(), check_2_test4_storm_vs_solve_ivp(), check_3_fan_nv_storm(), simulate_tree_storm(), _subtree_full_av(), check_1_analytic_paraboloid_sediment(), check_2_cascade_hungry_waters(), compute_droplet_catchments() (+15 more)

### Community 8 - "test1_analytic_shootout.py"
Cohesion: 0.23
Nodes (10): accumulate_grid(), bilin(), mfd_field(), part_a_point_source(), part_b_curved_valley(), eval_grid(), nc_fn(), trace_streamlines() (+2 more)

### Community 9 - "test13_merge_bias.py"
Cohesion: 0.09
Nodes (19): accumulate_grid_masked(), _d8_dir_field(), eval_planes_vs_eulerian(), eval_v_valley_vs_eulerian(), _kahn_and_outlets(), mfd_field(), _pt_seg_dist_sq(), run_dag_variant() (+11 more)

### Community 10 - "Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned"
Cohesion: 0.33
Nodes (6): 10. Overall Synthesis & Next Steps, 17. Experiment 13+ — Hybrid McDonald-Grafted Eroder Promotion (`droplet_hydrology/hybrid_eroder.py`), 2.1 `mfd_field` Analytic Plane & Cone Check `[RUN]`, 2.2 Hidden 45° Bias in `occ` + `extract.py` `Q` Readout `[RUN]`, 2. Orientation Bias & Readout Artifact Verification, Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned

### Community 11 - "7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)"
Cohesion: 0.50
Nodes (4): 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`), Lesson, Pre-Registered Hypotheses, Results `[RUN]`

### Community 12 - "Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs"
Cohesion: 0.33
Nodes (6): Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs, Blockers Log (Per [GEMINI.md](../GEMINI.md) Rule #6), Problem Statement, Status: **STOPPED after 3 failed approaches (`[RUN]`)**, The 3 Failed Approaches & Evidence, Underlying Formulation Diagnosis (Why Patches Fail)

### Community 13 - "erosion_map.cu"
Cohesion: 0.25
Nodes (8): __flatten(), __height(), __length(), __ndot(), __oob(), silt::vec2(), silt::vec3(), __stepsize()

### Community 14 - "tiff"
Cohesion: 0.05
Nodes (30): Building from Source, Details, geotransport, Installation, Reading the Source Code, Repository Structure, Using this Repository, bind_io() (+22 more)

### Community 16 - "14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)"
Cohesion: 0.50
Nodes (4): 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`), Lesson on Sediment-Driven Terminal-to-Spilling Conversion, Pre-Registered Hypotheses, Results `[RUN]` (`33.6s`)

### Community 17 - "15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)"
Cohesion: 0.50
Nodes (4): 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`), Failures Caught & Fixed Along the Way, Pre-Registered Hypotheses & Architecture, Results `[RUN]`

### Community 18 - "16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`)"
Cohesion: 0.50
Nodes (4): 16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`), Audit of Existing `1024×1024` Eroded Output (`procgen/orogeny_eroded_k25.npz`) `[RUN]`, Post-Edit Verification (`benchmarks/test12_coupled_eroder.py`, `383.8s`) `[RUN]`, Pre-Registered A/B/C Iteration on `dammed_valley` & `orogeny_raw.npz` `256×256` Crop `[RUN]`

### Community 19 - "3. Experiment 1 — Analytic Baseline Shootout (`benchmarks/test1_analytic_shootout.py`)"
Cohesion: 0.50
Nodes (4): 3. Experiment 1 — Analytic Baseline Shootout (`benchmarks/test1_analytic_shootout.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & Retractions

### Community 20 - "5. Experiment 3 — Plain Continuous Gradient on Eroded & Float DEMs (`benchmarks/test3_eroded_terrain.py` & `verify_audit.py` Check A)"
Cohesion: 0.50
Nodes (4): 5. Experiment 3 — Plain Continuous Gradient on Eroded & Float DEMs (`benchmarks/test3_eroded_terrain.py` & `verify_audit.py` Check A), Pre-Registered Hypothesis, Results `[RUN]`, Verification, `[RETRACTION]` & Separated Lesson

### Community 21 - "6. Experiment 4 — 3-Bowl Cascade + Saddle Merge (`benchmarks/test4_bowl_cascade.py` & `verify_audit.py` Check E)"
Cohesion: 0.50
Nodes (4): 6. Experiment 4 — 3-Bowl Cascade + Saddle Merge (`benchmarks/test4_bowl_cascade.py` & `verify_audit.py` Check E), Pre-Registered Hypotheses, Results `[RUN]`, Verification & Failures Caught

### Community 22 - "8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)"
Cohesion: 0.50
Nodes (4): 8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & `[RETRACTION]`

### Community 23 - "9. Experiment 7 — Hybrid `Horn 3×3` + `mfd_field` Fallback (`benchmarks/test7_hybrid_horn_mfd.py`)"
Cohesion: 0.50
Nodes (4): 9. Experiment 7 — Hybrid `Horn 3×3` + `mfd_field` Fallback (`benchmarks/test7_hybrid_horn_mfd.py`), Failure Mode & Blocker Trigger (`GEMINI.md` Rule #6), Pre-Registered Hypotheses, Results `[RUN]`

### Community 24 - "test2_dag_extractor.py"
Cohesion: 0.19
Nodes (4): d8_and_mfd(), eval_dem(), run_dag_extraction(), check_d_dag_sensitivity()

### Community 25 - "param_t"
Cohesion: 0.07
Nodes (26): param_t, bedShearDebris, bedShearWater, critSlopeBedrock, critSlopeSediment, densityDebris, densityWater, depositionRateDebris (+18 more)

### Community 26 - "util.cpp"
Cohesion: 0.06
Nodes (13): bind_component(), NB_MODULE(), bind_model(), NB_MODULE(), bind_util(), bind_yield_t(), timer, d (+5 more)

### Community 27 - "yield_t"
Cohesion: 0.07
Nodes (13): make_yield(), yield, yield_t, h_, has_value_, iterator, terminated, value (+5 more)

### Community 28 - "soillib/python/source/glm.hpp"
Cohesion: 0.09
Nodes (11): glm_caster, type_caster<glm::tvec1<T, P>>, type_caster<glm::tvec2<T, P>>, type_caster<glm::tvec3<T, P>>, type_caster<glm::tvec4<T, P>>, glm_caster, type_caster<glm::tvec1<T, P>>, type_caster<glm::tvec2<T, P>> (+3 more)

### Community 29 - "FastNoiseLite"
Cohesion: 0.07
Nodes (22): FastNoiseLite, mCellularDistanceFunction, mCellularJitterModifier, mCellularReturnType, mDomainWarpAmp, mDomainWarpType, mFractalBounding, mFractalType (+14 more)

### Community 30 - "sample_t<T, 1, 1>"
Cohesion: 0.17
Nodes (5): dot(), sample_t<T, 1, 1>, Dim, Order, v

### Community 31 - "graph.cu"
Cohesion: 0.15
Nodes (26): acc_t, count, decay, donor, value, __accumulate(), accumulate(), accumulate_decay() (+18 more)

### Community 32 - "matplotlib_pyplot"
Cohesion: 0.17
Nodes (14): main(), main(), main(), plot_area(), plot_dem(), plot_flow(), plot_images(), relief_shade() (+6 more)

### Community 33 - "test7_hybrid_horn_mfd.py"
Cohesion: 0.21
Nodes (5): hybrid_field(), test_analytic(), test_ot_meander_dag_d8fb(), test_real_filled_dems(), test_v_crease()

### Community 35 - "noise_param_t"
Cohesion: 0.10
Nodes (17): NoiseType, NoiseType_Cellular, NoiseType_OpenSimplex2, NoiseType_OpenSimplex2S, NoiseType_Perlin, NoiseType_Value, NoiseType_ValueCubic, noise_param_t (+9 more)

### Community 36 - "Droplet Hydrology"
Cohesion: 0.22
Nodes (9): 1. Main Hybrid Eroder vs. Baselines, 2. Ray-Stepper Transport, Directional Bias & Stratified Sampling (`ab_mcdonald.py`, H4), Documentation, Droplet Hydrology, Key Benchmark Commands, Known Limits & Falsifications (`[RUN]`), Quickstart, Run the Main Hybrid Eroder + Extract the `S=4` Vector DAG (+1 more)

### Community 37 - "mesh"
Cohesion: 0.16
Nodes (6): isBigEndianArchitecture(), mesh, faces, max, min, vertices

### Community 38 - "FractalType"
Cohesion: 0.12
Nodes (8): FractalType, FractalType_DomainWarpIndependent, FractalType_DomainWarpProgressive, FractalType_FBm, FractalType_None, FractalType_PingPong, FractalType_Ridged, noise()

### Community 39 - "filter.cu"
Cohesion: 0.39
Nodes (4): block(), __blur(), __gaussian_blur(), gaussian_blur()

### Community 40 - "ab_mcdonald.py"
Cohesion: 0.16
Nodes (8): make_dammed_valley(), compute_q_grid_b1(), _make_plane(), _ray_stepsize_pixel_center(), run_h1_analytic_planes(), run_h2_sample_invariance(), run_h3_dammed_valley(), compute_coupled_q_grid()

### Community 41 - "sample_t<T, 2, 1>"
Cohesion: 0.09
Nodes (11): dot(), sample_t, sample_t<T, 1, 1>, Dim, Order, v, sample_t<T, 2, 1>, Dim (+3 more)

### Community 42 - "silt"
Cohesion: 0.21
Nodes (6): setup_fastflow(), setup_geotransport(), full(), load_png(), main(), noise()

### Community 43 - "extract.py"
Cohesion: 0.29
Nodes (3): nbrs(), prune(), report()

### Community 44 - "DomainWarpType"
Cohesion: 0.15
Nodes (8): DomainWarpType, DomainWarpType_BasicGrid, DomainWarpType_OpenSimplex2, DomainWarpType_OpenSimplex2Reduced, RotationType3D, RotationType3D_ImproveXYPlanes, RotationType3D_ImproveXZPlanes, RotationType3D_None

### Community 45 - "grad.cu"
Cohesion: 0.45
Nodes (7): block(), __gradient(), gradient(), __laplacian(), laplacian(), __negslope(), negslope()

### Community 47 - "erosion_gpu_multiscale.py"
Cohesion: 0.22
Nodes (3): main(), iter_tiff(), zip_save()

### Community 48 - "death_infill_solver.py"
Cohesion: 0.06
Nodes (18): build_hydrology_snapshot(), build_death_attenuated_dag(), cell(), sub_rc(), build_death_informed_surface(), collect_subtree_pixels(), mark_active(), build_raw_unfilled_field() (+10 more)

### Community 49 - "sediment_infill.py"
Cohesion: 0.21
Nodes (5): build_mask_av(), deposit_sediment_step(), evolve_single_basin(), h_sp_gap(), solve_basin_water_eq()

### Community 50 - "analytic_error_plot.py"
Cohesion: 0.29
Nodes (8): compute_msre(), compute_msre_single(), compute_transport(), cone(), flow_steady(), init(), solve(), solve_transport()

### Community 51 - "Future Work — Droplet Hydrology"
Cohesion: 0.40
Nodes (5): 1. Large-Lake Inputs & Non-Glacial Water Sources (`[HYPOTHESIS]`), 2. Solver Fixes & Performance Upgrades (From Tests 8–11), 3. Phase-4 Sediment Infill & Hybrid Eroder Extensions (`[HYPOTHESIS]`), 4. Open Hydrology, Geometry & Rendering Questions, Future Work — Droplet Hydrology

### Community 52 - "build_depression_tree"
Cohesion: 0.20
Nodes (5): pre_resolve_micropits(), build_depression_tree(), _build_node_curves(), _classify_flats(), 3. `S=4` Vector DAG Extractor & Continuous Hydrology ([EXPERIMENTS.md](docs/EXPERIMENTS.md) §3–4, §11–12)

### Community 53 - "_deposit_lake_pool"
Cohesion: 0.22
Nodes (9): 1. Summary of the Audit & Iteration, 2.1 1-Pixel `Q_grid` vs. Particle-Path Misalignment, 2.2 Asymmetric Scaling Between Erosion (`Q^-0.5`) and Deposition (`1.0`), 2.3 Localized `3×3` Lake-Entry Delta Mounds Fragment Basins (`[RETRACTION]`), 2.4 Premature Trunk-Particle Termination & Concurrent Baselevel Overshoot, 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`), 3. Diagnostic & Evaluation Lessons, 4. Open Items & Hypotheses Going Forward (`[HYPOTHESIS]`) (+1 more)

### Community 54 - "path/path.cu"
Cohesion: 0.29
Nodes (5): block(), __normalize(), __solve_uniform(), solve_uniform(), __stepsize()

### Community 55 - "4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)"
Cohesion: 0.50
Nodes (4): 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & Lessons

### Community 56 - "Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1"
Cohesion: 0.14
Nodes (14): 0. Context, 1. Pin before first run (fill in, commit, then freeze), 2. Protocol (frozen), 3. Hypotheses, 4. Run order, 5. Results and deviations (append only), Deviations log, H1 — Pit-fill is still mandatory on their output (~80%) (+6 more)

### Community 58 - "diag4.py"
Cohesion: 0.22
Nodes (4): trial_field(), accumulate(), perim(), trial()

### Community 59 - "soillib"
Cohesion: 0.22
Nodes (8): Building from Source, Dependencies, Description, Features / Highlights, Installation and Usage, Related Work, soillib, Why C++23?

### Community 60 - "CellularReturnType"
Cohesion: 0.22
Nodes (8): CellularReturnType, CellularReturnType_CellValue, CellularReturnType_Distance, CellularReturnType_Distance2, CellularReturnType_Distance2Add, CellularReturnType_Distance2Div, CellularReturnType_Distance2Mul, CellularReturnType_Distance2Sub

### Community 62 - "time"
Cohesion: 0.12
Nodes (10): Three Root Bugs Diagnosed & Fixed, _deposit_lake_pool(), _splat_bilinear(), ray_stepsize_pixel_center(), run_hybrid_eroder(), solve_quasi_static_transport(), _stratified_spawn_indices(), update_hydrodynamics_step() (+2 more)

### Community 63 - "Droplet Hydrology — Project Guidelines & Rigor Standards"
Cohesion: 0.50
Nodes (4): Core Principle: Earn Every Claim, Droplet Hydrology — Project Guidelines & Rigor Standards, graphify, Non-Negotiable Rigor Rules

### Community 64 - "geotransport/path.cu"
Cohesion: 0.33
Nodes (5): block(), __normalize(), __solve_uniform(), solve_uniform(), __stepsize()

### Community 65 - "CellularDistanceFunction"
Cohesion: 0.33
Nodes (5): CellularDistanceFunction, CellularDistanceFunction_Euclidean, CellularDistanceFunction_EuclideanSq, CellularDistanceFunction_Hybrid, CellularDistanceFunction_Manhattan

### Community 66 - "test5_horn_decoupled.py"
Cohesion: 0.42
Nodes (5): decoupled_field(), horn_grad(), test_analytic(), test_real_filled_dems(), test_v_crease()

### Community 67 - "Lookup"
Cohesion: 0.40
Nodes (5): Lookup, Gradients2D, Gradients3D, RandVecs2D, RandVecs3D

### Community 68 - "TransformType3D"
Cohesion: 0.40
Nodes (5): TransformType3D, TransformType3D_DefaultOpenSimplex2, TransformType3D_ImproveXYPlanes, TransformType3D_ImproveXZPlanes, TransformType3D_None

### Community 69 - "11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)"
Cohesion: 0.50
Nodes (4): 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & `[RETRACTION]`

### Community 70 - "numpy"
Cohesion: 0.11
Nodes (16): run_field(), d8_dir(), grad_field(), mfd_field(), trace(), wrap(), main(), make_preview() (+8 more)

### Community 71 - "mfd_field"
Cohesion: 0.39
Nodes (5): mfd_field_r1(), test_analytic(), test_real_filled_dems(), test_v_crease(), mfd_field()

### Community 72 - "run_ot_meander_dag_variant"
Cohesion: 0.25
Nodes (3): d8_step_dir(), check_c_ot_meander_dag_fallbacks(), run_ot_meander_dag_variant()

### Community 77 - "D4_t"
Cohesion: 0.22
Nodes (6): D4_t, K, shift, D8_t, K, shift

### Community 78 - "gradient.cu"
Cohesion: 0.43
Nodes (3): block(), __gradient(), gradient()

### Community 79 - "McDonald & Cordonnier (2026) — Insights & Graftable Mechanisms for Droplet Hydrology"
Cohesion: 0.40
Nodes (5): 1. Where the Two Approaches Complement Each Other, 2. Core Algorithmic Insights (Paper + Code), 3. Grafted Mechanisms Implemented in `hybrid_eroder.py` (Verified in [HYBRID-RESULT.md](HYBRID-RESULT.md)), 4. Pitfalls & Bugs in `soillib` to Avoid, McDonald & Cordonnier (2026) — Insights & Graftable Mechanisms for Droplet Hydrology

### Community 80 - "13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`)"
Cohesion: 0.67
Nodes (3): 13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`), Pre-Registered Hypotheses, Results `[RUN]` (`22.1s`)

### Community 82 - "1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)"
Cohesion: 0.67
Nodes (3): 1.1 Environment & Reproducibility `[RUN]`, 1.2 Code Audit Findings (Verified by Inspection & Targeted Runs), 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)

### Community 85 - "FastNoiseLite.h"
Cohesion: 0.40
Nodes (3): FastNoiseLite::Arguments_must_be_floating_point_values<double>, FastNoiseLite::Arguments_must_be_floating_point_values<float>, FastNoiseLite::Arguments_must_be_floating_point_values<long double>

## Knowledge Gaps
- **148 isolated node(s):** `_meta`, `bits`, `coords`, `filename`, `gdal_metadata` (+143 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 502 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FastNoiseLite` connect `FastNoiseLite` to `CellularDistanceFunction`, `.GenNoiseSingle`, `Lookup`, `noise_param_t`, `TransformType3D`, `FractalType`, `DomainWarpType`, `.DoSingleDomainWarp`, `FastNoiseLite.h`, `CellularReturnType`?**
  _High betweenness centrality (0.157) - this node is a cross-community bridge._
- **What connects `_meta`, `bits`, `coords` to the rest of the system?**
  _148 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `morton2D.h` be split into smaller, more focused modules?**
  _Cohesion score 0.052289815447710185 - nodes in this community are weakly interconnected._
- **Why does `noise_param_t` connect `noise_param_t` to `FastNoiseLite`, `FractalType`, `tensor`?**
  _High betweenness centrality (0.114) - this node is a cross-community bridge._
- **Should `McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks` be split into smaller, more focused modules?**
  _Cohesion score 0.14285714285714285 - nodes in this community are weakly interconnected._
- **Why does `priority_flood_eps()` connect `death_infill_solver.py` to `numpy`, `test13_merge_bias.py`, `7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)`, `Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs`, `McDonald & Cordonnier (2026) — Insights & Graftable Mechanisms for Droplet Hydrology`, `8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)`, `Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1`?**
  _High betweenness centrality (0.095) - this node is a cross-community bridge._
- **Should `test4_bowl_cascade.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06717687074829932 - nodes in this community are weakly interconnected._