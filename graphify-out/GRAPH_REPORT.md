# Graph Report - Droplet hydrology  (2026-12-02)

## Corpus Check
- 114 files · ~134,807 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 44 file(s) not represented in the graph (top: .gpkg 15, .npy 9, (none) 8)
- WARNING: 44 of 170 files seen (26%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 1394 nodes · 2947 edges · 87 communities (72 shown, 15 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 169 edges (avg confidence: 0.9)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `e584c1ad`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- morton2D.h
- run_hybrid_eroder
- test4_bowl_cascade.py
- numpy
- test14_landlab_benchmark.py
- tiff
- McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks
- _run_dag_analytic
- verify_audit.py
- test13_merge_bias.py
- Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned
- 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)
- test15_nhd_validation.py
- verify_audit.py
- tensor
- 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)
- 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)
- _deposit_lake_pool
- 3. Experiment 1 — Analytic Baseline Shootout (`benchmarks/test1_analytic_shootout.py`)
- 5. Experiment 3 — Plain Continuous Gradient on Eroded & Float DEMs (`benchmarks/test3_eroded_terrain.py` & `verify_audit.py` Check A)
- 6. Experiment 4 — 3-Bowl Cascade + Saddle Merge (`benchmarks/test4_bowl_cascade.py` & `verify_audit.py` Check E)
- 8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)
- 9. Experiment 7 — Hybrid `Horn 3×3` + `mfd_field` Fallback (`benchmarks/test7_hybrid_horn_mfd.py`)
- test10_storm_micropits.py
- param_t
- util.cpp
- yield_t
- soillib/python/source/glm.hpp
- FastNoiseLite
- sample_t<T, 1, 1>
- graph.cu
- matplotlib_pyplot
- test12_coupled_eroder.py
- noise_param_t
- breach_thin_saddles
- mesh
- FractalType
- build_death_attenuated_dag
- run_readme_benchmarks.py
- sample_t<T, 2, 1>
- erosion_gpu.py
- Droplet Hydrology
- DomainWarpType
- .DoSingleDomainWarp
- tiff_merge.py
- ab_mcdonald.py
- math_constants
- analytic_error_plot.py
- matplotlib
- soillib/__init__.py
- filter.cu
- grad.cu
- 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)
- Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1
- run_orogeny_coupled.py
- 18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`)
- soillib
- CellularReturnType
- dem_process.py
- hybrid_eroder.py
- _iter_lines
- build_death_informed_surface
- CellularDistanceFunction
- build_depression_tree
- Lookup
- TransformType3D
- death_infill_solver.py
- 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)
- Droplet Hydrology — Project Guidelines & Rigor Standards
- 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`)
- droplet-hydrology
- geotransport
- soillib
- Verified Metrics (`[RUN]`)
- D4_t
- Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs
- Future Work — Droplet Hydrology
- 19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`)
- normal.hpp
- 2. Orientation Bias & Readout Artifact Verification
- tensor
- erosion_gpu_multiscale.py
- 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)
- 20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`)

## God Nodes (most connected - your core abstractions)
1. `FastNoiseLite` - 89 edges
2. `build_depression_tree()` - 50 edges
3. `param_t` - 39 edges
4. `build_death_attenuated_dag()` - 36 edges
5. `compute_hillslope_and_spill_links()` - 32 edges
6. `solve_aridity_equilibrium()` - 31 edges
7. `bilin()` - 31 edges
8. `priority_flood_eps()` - 30 edges
9. `run_hybrid_eroder()` - 27 edges
10. `load_dem_suite()` - 23 edges

## Surprising Connections (you probably didn't know these)
- `Failures Caught & Fixed Along the Way` --references--> `solve_aridity_equilibrium()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/death_infill_solver.py
- `Pre-Registered Hypotheses & Architecture` --references--> `solve_aridity_equilibrium()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/death_infill_solver.py
- `3. `S=4` Vector DAG Extractor (`build_death_attenuated_dag`) vs. Flow-Routing Baselines` --references--> `build_death_attenuated_dag()`  [INFERRED]
  benchmarks/README_TABLES.md → droplet_hydrology/death_infill_solver.py
- `Pre-Registered Hypotheses` --references--> `build_death_attenuated_dag()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/death_infill_solver.py
- `Results `[RUN]` (`py benchmarks/test13_merge_bias.py`)` --references--> `build_death_attenuated_dag()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/death_infill_solver.py

## Import Cycles
- None detected.

## Communities (87 total, 15 thin omitted)

### Community 0 - "morton2D.h"
Cohesion: 0.05
Nodes (54): compute2D_ET_LUT_encode(), m2D_d_for_ET(), m2D_d_LUT(), m2D_d_LUT_ET(), m2D_d_magicbits(), m2D_d_sLUT(), m2D_d_sLUT_ET(), m2D_e_for_ET() (+46 more)

### Community 1 - "run_hybrid_eroder"
Cohesion: 0.23
Nodes (8): run_hybrid_eroder(), _deposit_pit_fill_neighborhood(), _deposit_stalled_particles(), _exit_domain_particles(), _find_unfilled_basin(), _is_domain_exit_cell(), _refresh_hydro(), _splat_bilinear()

### Community 2 - "test4_bowl_cascade.py"
Cohesion: 0.06
Nodes (24): compute_droplet_catchments(), extract_basins_and_curves(), make_cascade_rhs(), state_rates(), predict_steady(), simulate_cascade(), check_e_test4_attenuation(), A_of_V() (+16 more)

### Community 3 - "numpy"
Cohesion: 0.10
Nodes (18): run_field(), check_1_analytic_paraboloid_sediment(), check_2_cascade_hungry_waters(), check_3_real_and_eroded_lifetimes(), make_cascade_terrain(), build_raw_unfilled_field(), test_cascade_tree(), test_real_dems() (+10 more)

### Community 4 - "test14_landlab_benchmark.py"
Cohesion: 0.18
Nodes (13): _border_mask(), _make_ll_grid(), _run_landlab_eroder(), _run_ll_analytic_point(), _run_ll_pf(), test1_depression_volume_and_aridity(), test2_analytic_vs_landlab(), _run_bank() (+5 more)

### Community 5 - "tiff"
Cohesion: 0.05
Nodes (30): Building from Source, Details, geotransport, Installation, Reading the Source Code, Repository Structure, Using this Repository, bind_io() (+22 more)

### Community 6 - "McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks"
Cohesion: 0.18
Nodes (11): 1. Analytic Plane Directional Bias & Sampling (`ab_mcdonald.py` H1–H3) `[RUN]`, 2. Exact 1D Transport PDE Check (`∇·(φv) = S - Rφ`) `[RUN]`, 4. Pre-Registered Tests (H4, H5, H3) `[RUN]`, Executive Summary, H1 — Analytic Plane (`64×64`, interior `[16:48, 16:48]`, `seed=42`), H2 — Sample-Count Invariance (`64×64`, `22.5°`, 5 seeds `0..4`), H3 Check on `hybrid_eroder` `h_f` (`FALSIFIED` for `hybrid_eroder` `h_f`), H3 — Dammed Valley Routing (`64×64`, real `build_hydrology_snapshot` masks, `k=0.5`) (+3 more)

### Community 7 - "_run_dag_analytic"
Cohesion: 0.20
Nodes (7): _d8_dir_field(), _kahn_and_outlets(), _pt_seg_dist_sq(), _run_dag_analytic(), cell(), sub_rc(), _seg_seg_dist_sq()

### Community 8 - "verify_audit.py"
Cohesion: 0.05
Nodes (39): d8_dir(), grad_field(), mfd_field(), trace(), wrap(), d8_and_mfd(), eval_dem(), run_dag_extraction() (+31 more)

### Community 9 - "test13_merge_bias.py"
Cohesion: 0.16
Nodes (12): accumulate_grid_masked(), _d8_dir_field(), eval_planes_vs_eulerian(), eval_v_valley_vs_eulerian(), _kahn_and_outlets(), mfd_field(), _pt_seg_dist_sq(), run_dag_variant() (+4 more)

### Community 10 - "Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned"
Cohesion: 0.29
Nodes (7): 10. Overall Synthesis & Next Steps, 13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`), 17. Experiment 13+ — Hybrid McDonald-Grafted Eroder Promotion (`droplet_hydrology/hybrid_eroder.py`), 22. Consolidated Failures, Insights & Next-Step Hypotheses (`[RUN]` / `[HYPOTHESIS]`), Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned, Pre-Registered Hypotheses, Results `[RUN]` (`22.1s`)

### Community 11 - "7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)"
Cohesion: 0.50
Nodes (4): 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`), Lesson, Pre-Registered Hypotheses, Results `[RUN]`

### Community 12 - "test15_nhd_validation.py"
Cohesion: 0.13
Nodes (4): _centerline_metrics(), _fetch_or_load_watershed(), _run_ll(), run_nhd_validation()

### Community 14 - "verify_audit.py"
Cohesion: 0.23
Nodes (10): accumulate_grid(), bilin(), mfd_field(), part_a_point_source(), part_b_curved_valley(), eval_grid(), nc_fn(), trace_streamlines() (+2 more)

### Community 16 - "14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)"
Cohesion: 0.50
Nodes (4): 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`), Lesson on Sediment-Driven Terminal-to-Spilling Conversion, Pre-Registered Hypotheses, Results `[RUN]` (`33.6s`)

### Community 17 - "15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)"
Cohesion: 0.50
Nodes (4): 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`), Failures Caught & Fixed Along the Way, Pre-Registered Hypotheses & Architecture, Results `[RUN]`

### Community 18 - "_deposit_lake_pool"
Cohesion: 0.18
Nodes (10): 16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`), Audit of Existing `1024×1024` Eroded Output (`procgen/orogeny_eroded_k25.npz`) `[RUN]`, Post-Edit Verification (`benchmarks/test12_coupled_eroder.py`, `383.8s`) `[RUN]`, Pre-Registered A/B/C Iteration on `dammed_valley` & `orogeny_raw.npz` `256×256` Crop `[RUN]`, _deposit_lake_pool(), 1. Physical & Climate Modeling Assumptions, 2. DEM Resolution, Engineered Drainage & Tie-Breaking Limits, 3. Eroder & Hydraulic Geometry Limits (`hybrid_eroder.py`) (+2 more)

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
Cohesion: 0.19
Nodes (6): check_1_ot_badlands_storm(), check_2_test4_storm_vs_solve_ivp(), check_3_fan_nv_storm(), simulate_tree_storm(), _subtree_full_av(), compute_hillslope_and_spill_links()

### Community 25 - "param_t"
Cohesion: 0.07
Nodes (58): 1. Where the Two Approaches Complement Each Other, 2. Core Algorithmic Insights (Paper + Code), 3. Grafted Mechanisms Implemented in `hybrid_eroder.py` (Verified in [HYBRID-RESULT.md](HYBRID-RESULT.md)), 4. Pitfalls & Bugs in `soillib` to Avoid, McDonald & Cordonnier (2026) — Insights & Graftable Mechanisms for Droplet Hydrology, __albedo_discharge(), __albedo_layer(), __albedo_stratum() (+50 more)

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
Cohesion: 0.07
Nodes (16): block(), __normalize(), __solve_uniform(), solve_uniform(), __stepsize(), dot(), sample_t, sample_t<T, 1, 1> (+8 more)

### Community 31 - "graph.cu"
Cohesion: 0.15
Nodes (26): acc_t, count, decay, donor, value, __accumulate(), accumulate(), accumulate_decay() (+18 more)

### Community 32 - "matplotlib_pyplot"
Cohesion: 0.18
Nodes (14): main(), iter_tiff(), plot_area(), plot_dem(), plot_flow(), plot_images(), relief_shade(), show_discharge() (+6 more)

### Community 33 - "test12_coupled_eroder.py"
Cohesion: 0.27
Nodes (6): check_1_2_3_dammed_valley(), check_4_orogeny_crop_shootout(), eval_plain_grad_exit(), make_dammed_valley(), run_uncoupled_particle_baseline(), run_h4_hybrid_eroder_check()

### Community 35 - "noise_param_t"
Cohesion: 0.10
Nodes (17): NoiseType, NoiseType_Cellular, NoiseType_OpenSimplex2, NoiseType_OpenSimplex2S, NoiseType_Perlin, NoiseType_Value, NoiseType_ValueCubic, noise_param_t (+9 more)

### Community 36 - "breach_thin_saddles"
Cohesion: 0.39
Nodes (7): _eval_h3(), _active_mode(), 21. Experiment 15b — Surface-Lake Detection, Thin-Saddle Culvert Breaching & `_active_mode` Fix (`droplet_hydrology/depression_tree.py`, `benchmarks/test15_nhd_validation.py`), Post-Edit Results `[RUN]`, Pre-Registered Hypotheses & Ablation Findings, Outcomes vs. Pre-Registered Criteria, breach_thin_saddles()

### Community 37 - "mesh"
Cohesion: 0.16
Nodes (6): isBigEndianArchitecture(), mesh, faces, max, min, vertices

### Community 38 - "FractalType"
Cohesion: 0.12
Nodes (8): FractalType, FractalType_DomainWarpIndependent, FractalType_DomainWarpProgressive, FractalType_FBm, FractalType_None, FractalType_PingPong, FractalType_Ridged, noise()

### Community 39 - "build_death_attenuated_dag"
Cohesion: 0.22
Nodes (9): 3. Fixed Acquisition, CRS & Anti-Circularity Protocol, 4. Pre-Registered Hypotheses & Pass/Fail Criteria, 5. Planned Artifacts & Execution Order, 6. Stage 1 `[RUN]` Results & Verdict (`py -u benchmarks/test15_nhd_validation.py`, `947.9 s`), H-NHD-1 — Channel Centerline Localization vs. Landlab (`D8`, `D-inf`, `MFD`), H-NHD-2 — Cumulative Drainage Area Scaling vs. `NHDPlus` `TotDASqKM`, H-NHD-4 — Terrain Cross-Section Width Validation (Stage-2 Follow-Up), Pinned HUC-12 Watersheds (`30 m` 3DEP, `EPSG:5070`, `600 m` buffer) (+1 more)

### Community 40 - "run_readme_benchmarks.py"
Cohesion: 0.11
Nodes (14): accumulate_grid_masked(), _build_grid_weights(), _cell_dag_q_grid(), _eval_eroder_surface(), format_md_table(), load_all_dems(), main(), make_analytic_catchment_bowl() (+6 more)

### Community 41 - "sample_t<T, 2, 1>"
Cohesion: 0.07
Nodes (16): block(), __normalize(), __solve_uniform(), solve_uniform(), __stepsize(), dot(), sample_t, sample_t<T, 1, 1> (+8 more)

### Community 42 - "erosion_gpu.py"
Cohesion: 0.38
Nodes (4): full(), load_png(), main(), noise()

### Community 43 - "Droplet Hydrology"
Cohesion: 0.20
Nodes (10): 1. Analytic & PDE Ground Truth, 2. Vector DAG & Coupled Erosion vs. Eulerian Baselines and Landlab 2.11, 3. Independent External Ground Truth: USGS NHDPlus HR on Unburned `30 m` 3DEP (`test15_nhd_validation.py`), Droplet Hydrology, Minimal Pipeline (`run_eroder` + Aridity Equilibrium + `S=4` DAG), Quickstart, Reproducing Benchmarks, Verified Results (`[RUN]`) (+2 more)

### Community 44 - "DomainWarpType"
Cohesion: 0.15
Nodes (8): DomainWarpType, DomainWarpType_BasicGrid, DomainWarpType_OpenSimplex2, DomainWarpType_OpenSimplex2Reduced, RotationType3D, RotationType3D_ImproveXYPlanes, RotationType3D_ImproveXZPlanes, RotationType3D_None

### Community 48 - "ab_mcdonald.py"
Cohesion: 0.14
Nodes (11): Bug Caught & Fixed Before Full Run (`[RUN]`), compute_q_grid_b1(), compute_q_grid_fixed_step(), _make_plane(), _ray_stepsize_pixel_center(), run_h1_analytic_planes(), run_h2_sample_invariance(), run_h3_dammed_valley() (+3 more)

### Community 49 - "math_constants"
Cohesion: 0.36
Nodes (3): block(), __gradient(), gradient()

### Community 50 - "analytic_error_plot.py"
Cohesion: 0.17
Nodes (10): setup_fastflow(), setup_geotransport(), compute_msre(), compute_msre_single(), compute_transport(), cone(), flow_steady(), init() (+2 more)

### Community 53 - "filter.cu"
Cohesion: 0.39
Nodes (4): block(), __blur(), __gaussian_blur(), gaussian_blur()

### Community 54 - "grad.cu"
Cohesion: 0.45
Nodes (7): block(), __gradient(), gradient(), __laplacian(), laplacian(), __negslope(), negslope()

### Community 55 - "4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)"
Cohesion: 0.50
Nodes (4): 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & Lessons

### Community 56 - "Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1"
Cohesion: 0.14
Nodes (14): 0. Context, 1. Pin before first run (fill in, commit, then freeze), 2. Protocol (frozen), 3. Hypotheses, 4. Run order, 5. Results and deviations (append only), Deviations log, H1 — Pit-fill is still mandatory on their output (~80%) (+6 more)

### Community 58 - "18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`)"
Cohesion: 0.50
Nodes (4): 18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`), Pre-Registered Hypotheses, Results `[RUN]` (`py benchmarks/test13_merge_bias.py`), Takeaway

### Community 59 - "soillib"
Cohesion: 0.22
Nodes (8): Building from Source, Dependencies, Description, Features / Highlights, Installation and Usage, Related Work, soillib, Why C++23?

### Community 60 - "CellularReturnType"
Cohesion: 0.22
Nodes (8): CellularReturnType, CellularReturnType_CellValue, CellularReturnType_Distance, CellularReturnType_Distance2, CellularReturnType_Distance2Add, CellularReturnType_Distance2Div, CellularReturnType_Distance2Mul, CellularReturnType_Distance2Sub

### Community 62 - "hybrid_eroder.py"
Cohesion: 0.13
Nodes (9): 3. Audit & Fix of `hybrid_eroder.py` on `orogeny_raw.npz` `256×256` Crop `[RUN]`, Before vs. After Comparison (`256×256` Orogeny Crop), `test12` Dammed Valley (`96×96`, `5×8×2,500`, `seed=42`), Three Root Bugs Diagnosed & Fixed, ray_stepsize_pixel_center(), solve_quasi_static_transport(), _stratified_spawn_indices(), update_hydrodynamics_step() (+1 more)

### Community 63 - "_iter_lines"
Cohesion: 0.33
Nodes (3): _iter_lines(), _sample_lines_px(), _xy_to_px()

### Community 64 - "build_death_informed_surface"
Cohesion: 0.40
Nodes (4): build_death_informed_surface(), collect_subtree_pixels(), mark_active(), _sink_seeded_priority_flood_eps()

### Community 65 - "CellularDistanceFunction"
Cohesion: 0.33
Nodes (5): CellularDistanceFunction, CellularDistanceFunction_Euclidean, CellularDistanceFunction_EuclideanSq, CellularDistanceFunction_Hybrid, CellularDistanceFunction_Manhattan

### Community 66 - "build_depression_tree"
Cohesion: 0.12
Nodes (17): 4. Depression Tree (`build_depression_tree`) & Aridity Equilibrium (`solve_aridity_equilibrium`), verify_ported_death_dag(), check_1_analytic_ground_truth(), check_2_test4_cascade_auto(), check_3_real_dems_and_bernoulli(), make_analytic_catchment_bowl(), 1. Motivation & Anti-Circularity Goal, 2. Multi-Regime Watershed Matrix (`GEMINI.md` Rule 5) (+9 more)

### Community 67 - "Lookup"
Cohesion: 0.40
Nodes (5): Lookup, Gradients2D, Gradients3D, RandVecs2D, RandVecs3D

### Community 68 - "TransformType3D"
Cohesion: 0.40
Nodes (5): TransformType3D, TransformType3D_DefaultOpenSimplex2, TransformType3D_ImproveXYPlanes, TransformType3D_ImproveXZPlanes, TransformType3D_None

### Community 69 - "death_infill_solver.py"
Cohesion: 0.09
Nodes (10): _eval_single_basin_eq(), _pt_seg_dist_sq(), _seg_seg_dist_sq(), _mark_children_merged(), solve_subtree(), _trace_points(), _build_node_curves(), _classify_flats() (+2 more)

### Community 70 - "11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)"
Cohesion: 0.50
Nodes (4): 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & `[RETRACTION]`

### Community 71 - "Droplet Hydrology — Project Guidelines & Rigor Standards"
Cohesion: 0.50
Nodes (4): Core Principle: Earn Every Claim, Droplet Hydrology — Project Guidelines & Rigor Standards, graphify, Non-Negotiable Rigor Rules

### Community 72 - "2. Specific Bugs & Mechanisms Uncovered (`[RUN]`)"
Cohesion: 0.22
Nodes (9): 1. Summary of the Audit & Iteration, 2.1 1-Pixel `Q_grid` vs. Particle-Path Misalignment, 2.2 Asymmetric Scaling Between Erosion (`Q^-0.5`) and Deposition (`1.0`), 2.3 Localized `3×3` Lake-Entry Delta Mounds Fragment Basins (`[RETRACTION]`), 2.4 Premature Trunk-Particle Termination & Concurrent Baselevel Overshoot, 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`), 3. Diagnostic & Evaluation Lessons, 4. Open Items & Hypotheses Going Forward (`[HYPOTHESIS]`) (+1 more)

### Community 76 - "Verified Metrics (`[RUN]`)"
Cohesion: 0.40
Nodes (4): 1. Main Hybrid Eroder (`run_eroder`) vs. Uncoupled Baseline, 2. Ray-Stepper Transport, Directional Bias & PDE Verification, 3. `S=4` Vector DAG Extractor (`build_death_attenuated_dag`) vs. Flow-Routing Baselines, Verified Metrics (`[RUN]`)

### Community 77 - "D4_t"
Cohesion: 0.22
Nodes (6): D4_t, K, shift, D8_t, K, shift

### Community 78 - "Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs"
Cohesion: 0.33
Nodes (6): Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs, Blockers Log (Per [GEMINI.md](../GEMINI.md) Rule #6), Problem Statement, Status: **STOPPED after 3 failed approaches (`[RUN]`)**, The 3 Failed Approaches & Evidence, Underlying Formulation Diagnosis (Why Patches Fail)

### Community 79 - "Future Work — Droplet Hydrology"
Cohesion: 0.40
Nodes (5): 1. Large-Lake Inputs & Non-Glacial Water Sources (`[HYPOTHESIS]`), 2. Solver Fixes & Performance Upgrades (From Tests 8–11), 3. Phase-4 Sediment Infill & Hybrid Eroder Extensions (`[HYPOTHESIS]`), 4. Open Hydrology, Geometry & Rendering Questions, Future Work — Droplet Hydrology

### Community 80 - "19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`)"
Cohesion: 0.67
Nodes (3): 19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`), Pre-Registered Hypotheses, Results `[RUN]` (`py benchmarks/test14_landlab_benchmark.py`, `411.1 s`)

### Community 82 - "2. Orientation Bias & Readout Artifact Verification"
Cohesion: 0.67
Nodes (3): 2.1 `mfd_field` Analytic Plane & Cone Check `[RUN]`, 2.2 Hidden 45° Bias in `occ` + `extract.py` `Q` Readout `[RUN]`, 2. Orientation Bias & Readout Artifact Verification

### Community 85 - "tensor"
Cohesion: 0.21
Nodes (3): FastNoiseLite::Arguments_must_be_floating_point_values<double>, FastNoiseLite::Arguments_must_be_floating_point_values<float>, FastNoiseLite::Arguments_must_be_floating_point_values<long double>

### Community 89 - "1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)"
Cohesion: 0.67
Nodes (3): 1.1 Environment & Reproducibility `[RUN]`, 1.2 Code Audit Findings (Verified by Inspection & Targeted Runs), 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`)

### Community 90 - "20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`)"
Cohesion: 0.67
Nodes (3): 20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`), Pre-Registered Hypotheses & Human-Alteration Predictions, Results `[RUN]` (`py -u benchmarks/test15_nhd_validation.py`, `947.9 s`, `30 m` 3DEP `EPSG:5070`)

## Knowledge Gaps
- **148 isolated node(s):** `_meta`, `bedShearDebris`, `bedShearWater`, `critSlopeBedrock`, `critSlopeSediment` (+143 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 555 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **15 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FastNoiseLite` connect `FastNoiseLite` to `CellularDistanceFunction`, `.GenNoiseSingle`, `Lookup`, `noise_param_t`, `TransformType3D`, `FractalType`, `DomainWarpType`, `.DoSingleDomainWarp`, `tensor`, `CellularReturnType`?**
  _High betweenness centrality (0.150) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `build_depression_tree()` (e.g. with `4. Depression Tree (`build_depression_tree`) & Aridity Equilibrium (`solve_aridity_equilibrium`)` and `Bug Caught & Fixed Before Full Run (`[RUN]`)`) actually correct?**
  _`build_depression_tree()` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `_meta`, `bedShearDebris`, `bedShearWater` to the rest of the system?**
  _148 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `morton2D.h` be split into smaller, more focused modules?**
  _Cohesion score 0.052289815447710185 - nodes in this community are weakly interconnected._
- **Why does `priority_flood_eps()` connect `verify_audit.py` to `build_depression_tree`, `numpy`, `run_readme_benchmarks.py`, `test13_merge_bias.py`, `Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned`, `7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)`, `Blocker 1: Replacing or Patching `mfd_field` to Eliminate Smooth-Cone Error (`~1.0°–1.66°`) Without Breaking Real Pit-Filled DEMs`, `19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`)`, `_deposit_lake_pool`, `8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)`, `Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1`, `param_t`?**
  _High betweenness centrality (0.109) - this node is a cross-community bridge._
- **Are the 7 inferred relationships involving `build_death_attenuated_dag()` (e.g. with `3. `S=4` Vector DAG Extractor (`build_death_attenuated_dag`) vs. Flow-Routing Baselines` and `Bug Caught & Fixed Before Full Run (`[RUN]`)`) actually correct?**
  _`build_death_attenuated_dag()` has 7 INFERRED edges - model-reasoned connections that need verification._
- **Should `test4_bowl_cascade.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05952380952380952 - nodes in this community are weakly interconnected._