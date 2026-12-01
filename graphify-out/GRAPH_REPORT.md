# Graph Report - Droplet hydrology  (2026-12-02)

## Corpus Check
- 112 files · ~125,411 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 43 file(s) not represented in the graph (top: .gpkg 15, .npy 9, .npz 7)
- WARNING: 43 of 167 files seen (26%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 1352 nodes · 2731 edges · 91 communities (74 shown, 17 thin omitted)
- Extraction: 93% EXTRACTED · 7% INFERRED · 0% AMBIGUOUS · INFERRED: 188 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `2f650ac3`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- morton2D.h
- meta_t
- bowl.py
- numpy
- test14_landlab_benchmark.py
- tiff
- 1. Analytic Plane Directional Bias & Sampling (`ab_mcdonald.py` H1–H3) `[RUN]`
- util.cpp
- verify_audit.py
- test13_merge_bias.py
- Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned
- 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)
- test15_nhd_validation.py
- Readme.md
- verify_audit.py
- tensor
- 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)
- 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)
- 16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`)
- 3. Experiment 1 — Analytic Baseline Shootout (`benchmarks/test1_analytic_shootout.py`)
- 5. Experiment 3 — Plain Continuous Gradient on Eroded & Float DEMs (`benchmarks/test3_eroded_terrain.py` & `verify_audit.py` Check A)
- 6. Experiment 4 — 3-Bowl Cascade + Saddle Merge (`benchmarks/test4_bowl_cascade.py` & `verify_audit.py` Check E)
- 8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)
- 9. Experiment 7 — Hybrid `Horn 3×3` + `mfd_field` Fallback (`benchmarks/test7_hybrid_horn_mfd.py`)
- test10_storm_micropits.py
- param_t
- timer
- yield_t
- soillib/python/source/glm.hpp
- FastNoiseLite
- sample_t<T, 1, 1>
- graph.cu
- matplotlib_pyplot
- test4_bowl_cascade.py
- noise_param_t
- Droplet Hydrology
- mesh
- FractalType
- build_death_attenuated_dag
- ab_mcdonald.py
- sample_t<T, 2, 1>
- silt
- breach_thin_saddles
- DomainWarpType
- dem_condition.py
- .DoSingleDomainWarp
- tiff_merge.py
- build_death_informed_surface
- NB_MODULE
- analytic_error_plot.py
- soillib.hpp
- 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)
- geotransport
- geotransport/path.cu
- 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)
- Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1
- extract.py
- 18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`)
- soillib
- CellularReturnType
- dem_process.py
- time
- 2. Orientation Bias & Readout Artifact Verification
- component.cpp
- CellularDistanceFunction
- _eval_single_basin_eq
- Lookup
- TransformType3D
- dot
- time
- sediment_infill.py
- 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`)
- droplet-hydrology
- geotransport
- soillib
- grad.cu
- D4_t
- Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs
- Future Work — Droplet Hydrology
- path/path.cu
- Droplet Hydrology — Project Guidelines & Rigor Standards
- make_cascade_terrain
- filter.cu
- gradient.cu
- FastNoiseLite.h
- sample_t<T, 1, 1>
- erosion_gpu_multiscale.py
- 4. Pre-Registered Tests (H4, H5, H3) `[RUN]`
- 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)
- 20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`)

## God Nodes (most connected - your core abstractions)
1. `FastNoiseLite` - 89 edges
2. `param_t` - 39 edges
3. `build_depression_tree()` - 35 edges
4. `build_death_attenuated_dag()` - 33 edges
5. `solve_aridity_equilibrium()` - 24 edges
6. `run_hybrid_eroder()` - 23 edges
7. `Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned` - 23 edges
8. `compute_hillslope_and_spill_links()` - 22 edges
9. `run_nhd_validation()` - 20 edges
10. `tiff` - 18 edges

## Surprising Connections (you probably didn't know these)
- `2a. Analytic Plane Directional Bias (`64×64`, `[16:48, 16:48]`, `seed = 42`) & Dammed-Valley Routing (`py droplet_hydrology/ab_mcdonald.py`)` --references--> `run_hybrid_eroder()`  [INFERRED]
  Readme.md → droplet_hydrology/hybrid_eroder.py
- `3c. Real DEM DAG & Depression-Tree Verification (`test13_merge_bias.py`, `test2`, `verify_audit.py`, `test8`, `test9`)` --references--> `build_death_attenuated_dag()`  [INFERRED]
  Readme.md → droplet_hydrology/death_infill_solver.py
- `4a. Depression Volume (`k = 0`) & Aridity Equilibrium (`k > 0`) vs. Landlab `PriorityFloodFlowRouter`` --references--> `_outlet_dist_bfs()`  [INFERRED]
  Readme.md → droplet_hydrology/death_infill_solver.py
- `4c. Real-DEM Discharge & Outlet Agreement vs. Landlab `PriorityFloodFlowRouter` (`k = 0.0`)` --references--> `priority_flood_eps()`  [INFERRED]
  Readme.md → droplet_hydrology/sim.py
- `The 3 Failed Approaches & Evidence` --references--> `priority_flood_eps()`  [INFERRED]
  docs/BLOCKERS.md → droplet_hydrology/sim.py

## Import Cycles
- 2-file cycle: `droplet_hydrology/__init__.py -> droplet_hydrology/hybrid_eroder.py -> droplet_hydrology/__init__.py`
- 2-file cycle: `droplet_hydrology/__init__.py -> droplet_hydrology/death_infill_solver.py -> droplet_hydrology/__init__.py`
- 3-file cycle: `droplet_hydrology/__init__.py -> droplet_hydrology/hybrid_eroder.py -> droplet_hydrology/death_infill_solver.py -> droplet_hydrology/__init__.py`

## Communities (91 total, 17 thin omitted)

### Community 0 - "morton2D.h"
Cohesion: 0.05
Nodes (54): compute2D_ET_LUT_encode(), m2D_d_for_ET(), m2D_d_LUT(), m2D_d_LUT_ET(), m2D_d_magicbits(), m2D_d_sLUT(), m2D_d_sLUT_ET(), m2D_e_for_ET() (+46 more)

### Community 1 - "meta_t"
Cohesion: 0.09
Nodes (17): bind_io(), geotiff, _meta, meta_t, bits, coords, filename, gdal_metadata (+9 more)

### Community 2 - "bowl.py"
Cohesion: 0.17
Nodes (10): A_of_V(), droplets(), h_of_V(), make_terrain(), predict(), qout(), simulate(), rhs() (+2 more)

### Community 3 - "numpy"
Cohesion: 0.17
Nodes (12): d8_dir(), grad_field(), mfd_field(), trace(), wrap(), check_1_analytic_paraboloid_sediment(), check_2_cascade_hungry_waters(), check_3_real_and_eroded_lifetimes() (+4 more)

### Community 4 - "test14_landlab_benchmark.py"
Cohesion: 0.15
Nodes (15): verify_ported_death_dag(), _border_mask(), _make_ll_grid(), _run_landlab_eroder(), _run_ll_analytic_point(), _run_ll_pf(), test1_depression_volume_and_aridity(), test2_analytic_vs_landlab() (+7 more)

### Community 5 - "tiff"
Cohesion: 0.18
Nodes (6): tiff, filename, meta_loaded, _theight, tiled_image, _twidth

### Community 6 - "1. Analytic Plane Directional Bias & Sampling (`ab_mcdonald.py` H1–H3) `[RUN]`"
Cohesion: 0.50
Nodes (4): 1. Analytic Plane Directional Bias & Sampling (`ab_mcdonald.py` H1–H3) `[RUN]`, H1 — Analytic Plane (`64×64`, interior `[16:48, 16:48]`, `seed=42`), H2 — Sample-Count Invariance (`64×64`, `22.5°`, 5 seeds `0..4`), H3 — Dammed Valley Routing (`64×64`, real `build_hydrology_snapshot` masks, `k=0.5`)

### Community 8 - "verify_audit.py"
Cohesion: 0.05
Nodes (27): run_field(), d8_and_mfd(), eval_dem(), run_dag_extraction(), decoupled_field(), horn_grad(), test_analytic(), test_real_filled_dems() (+19 more)

### Community 9 - "test13_merge_bias.py"
Cohesion: 0.08
Nodes (20): accumulate_grid_masked(), _d8_dir_field(), eval_planes_vs_eulerian(), eval_v_valley_vs_eulerian(), _kahn_and_outlets(), mfd_field(), _pt_seg_dist_sq(), run_dag_variant() (+12 more)

### Community 10 - "Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned"
Cohesion: 0.33
Nodes (6): 10. Overall Synthesis & Next Steps, 13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`), 17. Experiment 13+ — Hybrid McDonald-Grafted Eroder Promotion (`droplet_hydrology/hybrid_eroder.py`), Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned, Pre-Registered Hypotheses, Results `[RUN]` (`22.1s`)

### Community 11 - "7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)"
Cohesion: 0.50
Nodes (4): 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`), Lesson, Pre-Registered Hypotheses, Results `[RUN]`

### Community 12 - "test15_nhd_validation.py"
Cohesion: 0.11
Nodes (7): _centerline_metrics(), _fetch_or_load_watershed(), _iter_lines(), _run_ll(), run_nhd_validation(), _sample_lines_px(), _xy_to_px()

### Community 14 - "verify_audit.py"
Cohesion: 0.22
Nodes (10): accumulate_grid(), bilin(), mfd_field(), part_a_point_source(), part_b_curved_valley(), eval_grid(), nc_fn(), trace_streamlines() (+2 more)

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

### Community 24 - "test10_storm_micropits.py"
Cohesion: 0.22
Nodes (5): check_1_ot_badlands_storm(), check_2_test4_storm_vs_solve_ivp(), check_3_fan_nv_storm(), simulate_tree_storm(), _subtree_full_av()

### Community 25 - "param_t"
Cohesion: 0.07
Nodes (58): 1. Where the Two Approaches Complement Each Other, 2. Core Algorithmic Insights (Paper + Code), 3. Grafted Mechanisms Implemented in `hybrid_eroder.py` (Verified in [HYBRID-RESULT.md](HYBRID-RESULT.md)), 4. Pitfalls & Bugs in `soillib` to Avoid, McDonald & Cordonnier (2026) — Insights & Graftable Mechanisms for Droplet Hydrology, __albedo_discharge(), __albedo_layer(), __albedo_stratum() (+50 more)

### Community 26 - "timer"
Cohesion: 0.18
Nodes (8): bind_util(), timer, d, duration, MICROSECONDS, MILLISECONDS, NANOSECONDS, SECONDS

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
Cohesion: 0.09
Nodes (11): dot(), sample_t, sample_t<T, 1, 1>, Dim, Order, v, sample_t<T, 2, 1>, Dim (+3 more)

### Community 31 - "graph.cu"
Cohesion: 0.15
Nodes (26): acc_t, count, decay, donor, value, __accumulate(), accumulate(), accumulate_decay() (+18 more)

### Community 32 - "matplotlib_pyplot"
Cohesion: 0.17
Nodes (14): main(), main(), main(), plot_area(), plot_dem(), plot_flow(), plot_images(), relief_shade() (+6 more)

### Community 33 - "test4_bowl_cascade.py"
Cohesion: 0.11
Nodes (15): compute_droplet_catchments(), extract_basins_and_curves(), make_cascade_rhs(), state_rates(), predict_steady(), simulate_cascade(), check_1_analytic_ground_truth(), check_2_test4_cascade_auto() (+7 more)

### Community 35 - "noise_param_t"
Cohesion: 0.10
Nodes (17): NoiseType, NoiseType_Cellular, NoiseType_OpenSimplex2, NoiseType_OpenSimplex2S, NoiseType_Perlin, NoiseType_Value, NoiseType_ValueCubic, noise_param_t (+9 more)

### Community 36 - "Droplet Hydrology"
Cohesion: 0.12
Nodes (16): 1. Main Hybrid Eroder vs. Baselines, 1a. `orogeny_raw.npz` `256×256` Crop (`[384:640, 256:512]`, `k = 2.5`, `dx = 2.0`, `sea_level = 0.0`, `160k` particles, `seed = 42`), 1b. Synthetic Dammed Valley (`96×96`, `5×8×2,500 = 100k` particles, `seed = 42`, `py benchmarks/test12_coupled_eroder.py`), 2. Ray-Stepper Transport, PDE Check & Stratified Sampling (`ab_mcdonald.py`, PREREG H4), 2a. Analytic Plane Directional Bias (`64×64`, `[16:48, 16:48]`, `seed = 42`) & Dammed-Valley Routing (`py droplet_hydrology/ab_mcdonald.py`), 2b. Exact 1D Transport PDE, Sample-Count Invariance & `2×4` Stratification, 3. Isotropic `S=4` Vector DAG, Eulerian Baselines & Real DEMs, 3a. Tilted Planes & Rotated 5:1 V-Valley vs. Eulerian Grid Baselines (`py benchmarks/test13_merge_bias.py`) (+8 more)

### Community 37 - "mesh"
Cohesion: 0.16
Nodes (6): isBigEndianArchitecture(), mesh, faces, max, min, vertices

### Community 38 - "FractalType"
Cohesion: 0.12
Nodes (8): FractalType, FractalType_DomainWarpIndependent, FractalType_DomainWarpProgressive, FractalType_FBm, FractalType_None, FractalType_PingPong, FractalType_Ridged, noise()

### Community 39 - "build_death_attenuated_dag"
Cohesion: 0.09
Nodes (19): 19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`), Bug Caught & Fixed Before Full Run (`[RUN]`), Pre-Registered Hypotheses, 1. Motivation & Anti-Circularity Goal, 2. Multi-Regime Watershed Matrix (`GEMINI.md` Rule 5), 3. Fixed Acquisition, CRS & Anti-Circularity Protocol, 4. Pre-Registered Hypotheses & Pass/Fail Criteria, 5. Planned Artifacts & Execution Order (+11 more)

### Community 40 - "ab_mcdonald.py"
Cohesion: 0.15
Nodes (10): compute_q_grid_b1(), compute_q_grid_fixed_step(), _make_plane(), _ray_stepsize_pixel_center(), run_h1_analytic_planes(), run_h2_sample_invariance(), run_h3_dammed_valley(), build_raw_unfilled_field() (+2 more)

### Community 41 - "sample_t<T, 2, 1>"
Cohesion: 0.16
Nodes (6): sample_t, sample_t<T, 2, 1>, Dim, l0, Order, sample_t<T, 2, 1> sample_t<T, 2, 1>::gather()

### Community 42 - "silt"
Cohesion: 0.19
Nodes (6): setup_fastflow(), setup_geotransport(), full(), load_png(), main(), noise()

### Community 43 - "breach_thin_saddles"
Cohesion: 0.18
Nodes (14): _eval_h3(), _active_mode(), 21. Experiment 15b — Surface-Lake Detection, Thin-Saddle Culvert Breaching & `_active_mode` Fix (`droplet_hydrology/depression_tree.py`, `benchmarks/test15_nhd_validation.py`), Post-Edit Results `[RUN]`, Pre-Registered Hypotheses & Ablation Findings, 6. Stage 1 `[RUN]` Results & Verdict (`py -u benchmarks/test15_nhd_validation.py`, `947.9 s`), Outcomes vs. Pre-Registered Criteria, Pinned HUC-12 Watersheds (`30 m` 3DEP, `EPSG:5070`, `600 m` buffer) (+6 more)

### Community 44 - "DomainWarpType"
Cohesion: 0.15
Nodes (8): DomainWarpType, DomainWarpType_BasicGrid, DomainWarpType_OpenSimplex2, DomainWarpType_OpenSimplex2Reduced, RotationType3D, RotationType3D_ImproveXYPlanes, RotationType3D_ImproveXZPlanes, RotationType3D_None

### Community 48 - "build_death_informed_surface"
Cohesion: 0.40
Nodes (4): build_death_informed_surface(), collect_subtree_pixels(), mark_active(), _sink_seeded_priority_flood_eps()

### Community 50 - "analytic_error_plot.py"
Cohesion: 0.29
Nodes (8): compute_msre(), compute_msre_single(), compute_transport(), cone(), flow_steady(), init(), solve(), solve_transport()

### Community 52 - "11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)"
Cohesion: 0.50
Nodes (4): 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & `[RETRACTION]`

### Community 53 - "geotransport"
Cohesion: 0.25
Nodes (7): Building from Source, Details, geotransport, Installation, Reading the Source Code, Repository Structure, Using this Repository

### Community 54 - "geotransport/path.cu"
Cohesion: 0.29
Nodes (5): block(), __normalize(), __solve_uniform(), solve_uniform(), __stepsize()

### Community 55 - "4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)"
Cohesion: 0.50
Nodes (4): 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & Lessons

### Community 56 - "Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1"
Cohesion: 0.14
Nodes (14): 0. Context, 1. Pin before first run (fill in, commit, then freeze), 2. Protocol (frozen), 3. Hypotheses, 4. Run order, 5. Results and deviations (append only), Deviations log, H1 — Pit-fill is still mandatory on their output (~80%) (+6 more)

### Community 57 - "extract.py"
Cohesion: 0.17
Nodes (4): nbrs(), prune(), report(), accumulate()

### Community 58 - "18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`)"
Cohesion: 0.50
Nodes (4): 18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`), Pre-Registered Hypotheses, Results `[RUN]` (`py benchmarks/test13_merge_bias.py`), Takeaway

### Community 59 - "soillib"
Cohesion: 0.22
Nodes (8): Building from Source, Dependencies, Description, Features / Highlights, Installation and Usage, Related Work, soillib, Why C++23?

### Community 60 - "CellularReturnType"
Cohesion: 0.22
Nodes (8): CellularReturnType, CellularReturnType_CellValue, CellularReturnType_Distance, CellularReturnType_Distance2, CellularReturnType_Distance2Add, CellularReturnType_Distance2Div, CellularReturnType_Distance2Mul, CellularReturnType_Distance2Sub

### Community 62 - "time"
Cohesion: 0.07
Nodes (26): 2. Exact 1D Transport PDE Check (`∇·(φv) = S - Rφ`) `[RUN]`, 3. Audit & Fix of `hybrid_eroder.py` on `orogeny_raw.npz` `256×256` Crop `[RUN]`, Before vs. After Comparison (`256×256` Orogeny Crop), Executive Summary, McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks, `test12` Dammed Valley (`96×96`, `5×8×2,500`, `seed=42`), Three Root Bugs Diagnosed & Fixed, build_hydrology_snapshot() (+18 more)

### Community 63 - "2. Orientation Bias & Readout Artifact Verification"
Cohesion: 0.67
Nodes (3): 2.1 `mfd_field` Analytic Plane & Cone Check `[RUN]`, 2.2 Hidden 45° Bias in `occ` + `extract.py` `Q` Readout `[RUN]`, 2. Orientation Bias & Readout Artifact Verification

### Community 65 - "CellularDistanceFunction"
Cohesion: 0.33
Nodes (5): CellularDistanceFunction, CellularDistanceFunction_Euclidean, CellularDistanceFunction_EuclideanSq, CellularDistanceFunction_Hybrid, CellularDistanceFunction_Manhattan

### Community 67 - "Lookup"
Cohesion: 0.40
Nodes (5): Lookup, Gradients2D, Gradients3D, RandVecs2D, RandVecs3D

### Community 68 - "TransformType3D"
Cohesion: 0.40
Nodes (5): TransformType3D, TransformType3D_DefaultOpenSimplex2, TransformType3D_ImproveXYPlanes, TransformType3D_ImproveXZPlanes, TransformType3D_None

### Community 70 - "time"
Cohesion: 0.11
Nodes (14): main(), make_preview(), check_1_2_3_dammed_valley(), check_4_orogeny_crop_shootout(), eval_plain_grad_exit(), make_dammed_valley(), run_uncoupled_particle_baseline(), 22. Consolidated Failures, Insights & Next-Step Hypotheses (`[RUN]` / `[HYPOTHESIS]`) (+6 more)

### Community 71 - "sediment_infill.py"
Cohesion: 0.25
Nodes (5): build_mask_av(), deposit_sediment_step(), evolve_single_basin(), h_sp_gap(), solve_basin_water_eq()

### Community 72 - "2. Specific Bugs & Mechanisms Uncovered (`[RUN]`)"
Cohesion: 0.22
Nodes (9): 1. Summary of the Audit & Iteration, 2.1 1-Pixel `Q_grid` vs. Particle-Path Misalignment, 2.2 Asymmetric Scaling Between Erosion (`Q^-0.5`) and Deposition (`1.0`), 2.3 Localized `3×3` Lake-Entry Delta Mounds Fragment Basins (`[RETRACTION]`), 2.4 Premature Trunk-Particle Termination & Concurrent Baselevel Overshoot, 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`), 3. Diagnostic & Evaluation Lessons, 4. Open Items & Hypotheses Going Forward (`[HYPOTHESIS]`) (+1 more)

### Community 76 - "grad.cu"
Cohesion: 0.45
Nodes (7): block(), __gradient(), gradient(), __laplacian(), laplacian(), __negslope(), negslope()

### Community 77 - "D4_t"
Cohesion: 0.22
Nodes (6): D4_t, K, shift, D8_t, K, shift

### Community 78 - "Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs"
Cohesion: 0.33
Nodes (6): Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs, Blockers Log (Per [GEMINI.md](../GEMINI.md) Rule #6), Problem Statement, Status: **STOPPED after 3 failed approaches (`[RUN]`)**, The 3 Failed Approaches & Evidence, Underlying Formulation Diagnosis (Why Patches Fail)

### Community 79 - "Future Work — Droplet Hydrology"
Cohesion: 0.40
Nodes (5): 1. Large-Lake Inputs & Non-Glacial Water Sources (`[HYPOTHESIS]`), 2. Solver Fixes & Performance Upgrades (From Tests 8–11), 3. Phase-4 Sediment Infill & Hybrid Eroder Extensions (`[HYPOTHESIS]`), 4. Open Hydrology, Geometry & Rendering Questions, Future Work — Droplet Hydrology

### Community 80 - "path/path.cu"
Cohesion: 0.33
Nodes (5): block(), __normalize(), __solve_uniform(), solve_uniform(), __stepsize()

### Community 81 - "Droplet Hydrology — Project Guidelines & Rigor Standards"
Cohesion: 0.50
Nodes (4): Core Principle: Earn Every Claim, Droplet Hydrology — Project Guidelines & Rigor Standards, graphify, Non-Negotiable Rigor Rules

### Community 82 - "make_cascade_terrain"
Cohesion: 0.27
Nodes (5): make_cascade_terrain(), build_raw_unfilled_field(), test_cascade_tree(), test_real_dems(), trace_raw_leaf_deaths()

### Community 83 - "filter.cu"
Cohesion: 0.39
Nodes (4): block(), __blur(), __gaussian_blur(), gaussian_blur()

### Community 84 - "gradient.cu"
Cohesion: 0.43
Nodes (3): block(), __gradient(), gradient()

### Community 85 - "FastNoiseLite.h"
Cohesion: 0.40
Nodes (3): FastNoiseLite::Arguments_must_be_floating_point_values<double>, FastNoiseLite::Arguments_must_be_floating_point_values<float>, FastNoiseLite::Arguments_must_be_floating_point_values<long double>

### Community 86 - "sample_t<T, 1, 1>"
Cohesion: 0.29
Nodes (4): sample_t<T, 1, 1>, Dim, Order, v

### Community 88 - "4. Pre-Registered Tests (H4, H5, H3) `[RUN]`"
Cohesion: 0.50
Nodes (4): 4. Pre-Registered Tests (H4, H5, H3) `[RUN]`, H3 Check on `hybrid_eroder` `h_f` (`FALSIFIED` for `hybrid_eroder` `h_f`), PREREG H4 — Stratified `2×4` vs Uniform Random Sampling (`SUPPORTED`), PREREG H5 — Sub-Grid DAG Merge Lattice Isotropy (`SUPPORTED`)

### Community 89 - "1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)"
Cohesion: 0.67
Nodes (3): 1.1 Environment & Reproducibility `[RUN]`, 1.2 Code Audit Findings (Verified by Inspection & Targeted Runs), 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)

### Community 90 - "20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`)"
Cohesion: 0.67
Nodes (3): 20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`), Pre-Registered Hypotheses & Human-Alteration Predictions, Results `[RUN]` (`py -u benchmarks/test15_nhd_validation.py`, `947.9 s`, `30 m` 3DEP `EPSG:5070`)

## Knowledge Gaps
- **148 isolated node(s):** `bits`, `coords`, `filename`, `gdal_metadata`, `gdal_nodata` (+143 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 539 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **17 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FastNoiseLite` connect `FastNoiseLite` to `CellularDistanceFunction`, `.GenNoiseSingle`, `Lookup`, `noise_param_t`, `TransformType3D`, `FractalType`, `DomainWarpType`, `.DoSingleDomainWarp`, `FastNoiseLite.h`, `CellularReturnType`?**
  _High betweenness centrality (0.141) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `build_depression_tree()` (e.g. with `Bug Caught & Fixed Before Full Run (`[RUN]`)` and `Pre-Registered Hypotheses`) actually correct?**
  _`build_depression_tree()` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bits`, `coords`, `filename` to the rest of the system?**
  _148 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `morton2D.h` be split into smaller, more focused modules?**
  _Cohesion score 0.052289815447710185 - nodes in this community are weakly interconnected._
- **Why does `noise_param_t` connect `noise_param_t` to `FastNoiseLite`, `FractalType`, `tensor`?**
  _High betweenness centrality (0.095) - this node is a cross-community bridge._
- **Should `meta_t` be split into smaller, more focused modules?**
  _Cohesion score 0.09446693657219973 - nodes in this community are weakly interconnected._
- **Why does `priority_flood_eps()` connect `time` to `numpy`, `Droplet Hydrology`, `test13_merge_bias.py`, `7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)`, `Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs`, `8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)`, `Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1`, `param_t`, `time`?**
  _High betweenness centrality (0.086) - this node is a cross-community bridge._