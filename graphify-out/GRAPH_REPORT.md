# Graph Report - Droplet hydrology  (2026-12-03)

## Corpus Check
- 115 files · ~148,757 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 44 file(s) not represented in the graph (top: .gpkg 15, .npy 9, (none) 8)
- WARNING: 44 of 171 files seen (26%) have no supported extractor and are missing from this graph entirely. It may look complete while representing only part of the codebase.

## Summary
- 1487 nodes · 3106 edges · 100 communities (80 shown, 20 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 172 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `17c15dcd`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- morton2D.h
- run_hybrid_eroder
- verify_audit.py
- test11_hungry_waters_infill.py
- test14_landlab_benchmark.py
- tiff
- McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks
- time
- verify_audit.py
- test13_merge_bias.py
- Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned
- 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)
- test15_nhd_validation.py
- verify_audit.py
- bowl.py
- 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)
- 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)
- 16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`)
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
- numpy
- noise_param_t
- droplet_hydrology_monolith.py
- mesh
- FractalType
- util.cpp
- run_readme_benchmarks.py
- sample_t<T, 2, 1>
- silt
- _detect_surface_lakes
- DomainWarpType
- .DoSingleDomainWarp
- tiff_merge.py
- geotiff
- meta_t
- analytic_error_plot.py
- matplotlib
- soillib/__init__.py
- solve_quasi_static_transport
- geotransport/path.cu
- 4. Experiment 2 — Direct Polyline/DAG Extraction on 7 Real DEMs (`benchmarks/test2_dag_extractor.py`)
- Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1
- run_orogeny_coupled.py
- 18. Experiment 13 — Isotropic `S=4` DAG Merge Bias & Eulerian Shootout (`benchmarks/test13_merge_bias.py`, `droplet_hydrology/death_infill_solver.py`)
- soillib
- CellularReturnType
- dem_process.py
- solve_quasi_static_transport
- run_hybrid_eroder
- build_death_informed_surface
- CellularDistanceFunction
- build_depression_tree
- Lookup
- TransformType3D
- solve_subtree
- 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)
- Droplet Hydrology — Project Guidelines & Rigor Standards
- 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`)
- droplet-hydrology
- geotransport
- soillib
- bind_io
- D4_t
- build_depression_tree
- Future Work — Droplet Hydrology
- 19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`)
- normal.hpp
- 2. Orientation Bias & Readout Artifact Verification
- compute_hillslope_and_spill_links
- update_hydrodynamics_step
- tensor
- extract.py
- erosion_gpu_multiscale.py
- extract_dag
- build_death_attenuated_dag
- build_hydrology_snapshot
- solve_aridity_equilibrium
- geotransport
- FastNoiseLite.h
- build_death_informed_surface
- NB_MODULE
- NB_MODULE
- 12. Experiment 9 — Death Semantics, Death-Informed Infill & Attenuated DAG (`benchmarks/death_infill_solver.py`, `benchmarks/test9_death_informed_hydrology.py`)
- 13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`)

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
- `17. Experiment 13+ — Hybrid McDonald-Grafted Eroder Promotion (`droplet_hydrology/hybrid_eroder.py`)` --references--> `run_hybrid_eroder()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/hybrid_eroder.py
- `4. Open Items & Hypotheses Going Forward (`[HYPOTHESIS]`)` --references--> `run_hybrid_eroder()`  [INFERRED]
  docs/LESSONS.md → droplet_hydrology/hybrid_eroder.py
- `Pre-Registered A/B/C Iteration on `dammed_valley` & `orogeny_raw.npz` `256×256` Crop `[RUN]`` --references--> `_deposit_lake_pool()`  [INFERRED]
  docs/EXPERIMENTS.md → droplet_hydrology/hybrid_eroder.py
- `Pre-Registered Hypotheses` --references--> `predict_steady()`  [INFERRED]
  docs/EXPERIMENTS.md → benchmarks/test4_bowl_cascade.py
- `Results `[RUN]`` --references--> `predict_steady()`  [INFERRED]
  docs/EXPERIMENTS.md → benchmarks/test4_bowl_cascade.py

## Import Cycles
- None detected.

## Communities (100 total, 20 thin omitted)

### Community 0 - "morton2D.h"
Cohesion: 0.05
Nodes (54): compute2D_ET_LUT_encode(), m2D_d_for_ET(), m2D_d_LUT(), m2D_d_LUT_ET(), m2D_d_magicbits(), m2D_d_sLUT(), m2D_d_sLUT_ET(), m2D_e_for_ET() (+46 more)

### Community 1 - "run_hybrid_eroder"
Cohesion: 0.17
Nodes (10): _deposit_lake_pool(), run_hybrid_eroder(), _deposit_pit_fill_neighborhood(), _deposit_stalled_particles(), _exit_domain_particles(), _find_unfilled_basin(), _is_domain_exit_cell(), _refresh_hydro() (+2 more)

### Community 2 - "verify_audit.py"
Cohesion: 0.14
Nodes (9): compute_droplet_catchments(), extract_basins_and_curves(), make_cascade_rhs(), state_rates(), make_cascade_terrain(), predict_steady(), simulate_cascade(), check_2_test4_cascade_auto() (+1 more)

### Community 3 - "test11_hungry_waters_infill.py"
Cohesion: 0.16
Nodes (10): check_1_analytic_paraboloid_sediment(), check_2_cascade_hungry_waters(), bilin(), make_droplet_eroded_terrain(), test_plain_gradient(), build_mask_av(), deposit_sediment_step(), evolve_single_basin() (+2 more)

### Community 4 - "test14_landlab_benchmark.py"
Cohesion: 0.13
Nodes (16): check_3_real_and_eroded_lifetimes(), verify_ported_death_dag(), _border_mask(), _make_ll_grid(), _run_landlab_eroder(), _run_ll_analytic_point(), _run_ll_pf(), test1_depression_volume_and_aridity() (+8 more)

### Community 5 - "tiff"
Cohesion: 0.16
Nodes (7): Using this Repository, tiff, filename, meta_loaded, _theight, tiled_image, _twidth

### Community 6 - "McDonald & Cordonnier (2026) Graft — Audit, Fixes & Pre-Registered Benchmarks"
Cohesion: 0.18
Nodes (11): 1. Analytic Plane Directional Bias & Sampling (`ab_mcdonald.py` H1–H3) `[RUN]`, 2. Exact 1D Transport PDE Check (`∇·(φv) = S - Rφ`) `[RUN]`, 4. Pre-Registered Tests (H4, H5, H3) `[RUN]`, Executive Summary, H1 — Analytic Plane (`64×64`, interior `[16:48, 16:48]`, `seed=42`), H2 — Sample-Count Invariance (`64×64`, `22.5°`, 5 seeds `0..4`), H3 Check on `hybrid_eroder` `h_f` (`FALSIFIED` for `hybrid_eroder` `h_f`), H3 — Dammed Valley Routing (`64×64`, real `build_hydrology_snapshot` masks, `k=0.5`) (+3 more)

### Community 7 - "time"
Cohesion: 0.12
Nodes (10): build_raw_unfilled_field(), test_cascade_tree(), test_real_dems(), trace_raw_leaf_deaths(), fetch_opentopo_dem(), fetch_terrarium_tile(), latlon_to_tile(), load_jacksboro() (+2 more)

### Community 8 - "verify_audit.py"
Cohesion: 0.06
Nodes (33): d8_and_mfd(), eval_dem(), run_dag_extraction(), decoupled_field(), horn_grad(), test_analytic(), test_real_filled_dems(), test_v_crease() (+25 more)

### Community 9 - "test13_merge_bias.py"
Cohesion: 0.14
Nodes (12): accumulate_grid_masked(), _d8_dir_field(), eval_planes_vs_eulerian(), eval_v_valley_vs_eulerian(), _kahn_and_outlets(), mfd_field(), _pt_seg_dist_sq(), run_dag_variant() (+4 more)

### Community 10 - "Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned"
Cohesion: 0.22
Nodes (9): 10. Overall Synthesis & Next Steps, 17. Experiment 13+ — Hybrid McDonald-Grafted Eroder Promotion (`droplet_hydrology/hybrid_eroder.py`), 1.1 Environment & Reproducibility `[RUN]`, 1.2 Code Audit Findings (Verified by Inspection & Targeted Runs), 1. Baseline Audit & Reproduction (`bowl_test_code/` & `droplet_extraction_code__1_/`), 20. Experiment 15 — NHDPlus HR Ground-Truth Validation & Human-Alteration Audit (`benchmarks/test15_nhd_validation.py`, `docs/NHD_TEST_PLAN.md`), Droplet Hydrology — Hypotheses, Verified Results & Lessons Learned, Pre-Registered Hypotheses & Human-Alteration Predictions (+1 more)

### Community 11 - "7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)"
Cohesion: 0.50
Nodes (4): 7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`), Lesson, Pre-Registered Hypotheses, Results `[RUN]`

### Community 12 - "test15_nhd_validation.py"
Cohesion: 0.11
Nodes (6): _centerline_metrics(), _fetch_or_load_watershed(), _iter_lines(), _run_ll(), _sample_lines_px(), _xy_to_px()

### Community 14 - "verify_audit.py"
Cohesion: 0.23
Nodes (10): accumulate_grid(), bilin(), mfd_field(), part_a_point_source(), part_b_curved_valley(), eval_grid(), nc_fn(), trace_streamlines() (+2 more)

### Community 15 - "bowl.py"
Cohesion: 0.19
Nodes (10): A_of_V(), droplets(), h_of_V(), make_terrain(), predict(), qout(), simulate(), rhs() (+2 more)

### Community 16 - "14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`)"
Cohesion: 0.50
Nodes (4): 14. Experiment 11 — Phase-4 Death-Informed Sediment Infill & "Hungry Waters" (`benchmarks/sediment_infill.py`, `benchmarks/test11_hungry_waters_infill.py`), Lesson on Sediment-Driven Terminal-to-Spilling Conversion, Pre-Registered Hypotheses, Results `[RUN]` (`33.6s`)

### Community 17 - "15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`benchmarks/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`)"
Cohesion: 0.50
Nodes (4): 15. Experiment 12 — Hydrology-Coupled Particle Eroder on Synthetic & `orogeny_raw.npz` (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`, `benchmarks/run_orogeny_coupled.py`), Failures Caught & Fixed Along the Way, Pre-Registered Hypotheses & Architecture, Results `[RUN]`

### Community 18 - "16. Erosion-Pass Audit & Coupled Q-Scaling / Lake-Infill Iteration (`droplet_hydrology/coupled_eroder.py`, `benchmarks/test12_coupled_eroder.py`)"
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
Cohesion: 0.18
Nodes (14): main(), iter_tiff(), plot_area(), plot_dem(), plot_flow(), plot_images(), relief_shade(), show_discharge() (+6 more)

### Community 33 - "numpy"
Cohesion: 0.10
Nodes (17): run_field(), d8_dir(), grad_field(), mfd_field(), trace(), wrap(), check_1_2_3_dammed_valley(), check_4_orogeny_crop_shootout() (+9 more)

### Community 35 - "noise_param_t"
Cohesion: 0.10
Nodes (17): NoiseType, NoiseType_Cellular, NoiseType_OpenSimplex2, NoiseType_OpenSimplex2S, NoiseType_Perlin, NoiseType_Value, NoiseType_ValueCubic, noise_param_t (+9 more)

### Community 36 - "droplet_hydrology_monolith.py"
Cohesion: 0.15
Nodes (6): _get_subtree_leaves(), priority_flood_eps(), _pt_seg_dist_sq(), _seg_seg_dist_sq(), update_hydrodynamics_step(), upwind_downhill_grad()

### Community 37 - "mesh"
Cohesion: 0.16
Nodes (6): isBigEndianArchitecture(), mesh, faces, max, min, vertices

### Community 38 - "FractalType"
Cohesion: 0.12
Nodes (8): FractalType, FractalType_DomainWarpIndependent, FractalType_DomainWarpProgressive, FractalType_FBm, FractalType_None, FractalType_PingPong, FractalType_Ridged, noise()

### Community 40 - "run_readme_benchmarks.py"
Cohesion: 0.06
Nodes (26): accumulate_grid_masked(), _build_grid_weights(), _cell_dag_q_grid(), _d8_dir_field(), _eval_eroder_surface(), format_md_table(), _kahn_and_outlets(), load_all_dems() (+18 more)

### Community 41 - "sample_t<T, 2, 1>"
Cohesion: 0.09
Nodes (11): dot(), sample_t, sample_t<T, 1, 1>, Dim, Order, v, sample_t<T, 2, 1>, Dim (+3 more)

### Community 42 - "silt"
Cohesion: 0.19
Nodes (6): setup_fastflow(), setup_geotransport(), full(), load_png(), main(), noise()

### Community 43 - "_detect_surface_lakes"
Cohesion: 0.07
Nodes (31): _eval_h3(), _active_mode(), 21. Experiment 15b — Surface-Lake Detection, Thin-Saddle Culvert Breaching & `_active_mode` Fix (`droplet_hydrology/depression_tree.py`, `benchmarks/test15_nhd_validation.py`), 22. Consolidated Failures, Insights & Next-Step Hypotheses (`[RUN]` / `[HYPOTHESIS]`), Post-Edit Results `[RUN]`, Pre-Registered Hypotheses & Ablation Findings, 3. Fixed Acquisition, CRS & Anti-Circularity Protocol, 4. Pre-Registered Hypotheses & Pass/Fail Criteria (+23 more)

### Community 44 - "DomainWarpType"
Cohesion: 0.15
Nodes (8): DomainWarpType, DomainWarpType_BasicGrid, DomainWarpType_OpenSimplex2, DomainWarpType_OpenSimplex2Reduced, RotationType3D, RotationType3D_ImproveXYPlanes, RotationType3D_ImproveXZPlanes, RotationType3D_None

### Community 48 - "geotiff"
Cohesion: 0.30
Nodes (4): geotiff, _meta, _XTIFFDefaultDirectory(), _XTIFFInitialize()

### Community 49 - "meta_t"
Cohesion: 0.14
Nodes (12): meta_t, bits, coords, filename, gdal_metadata, gdal_nodata, geoasciiparams, height (+4 more)

### Community 50 - "analytic_error_plot.py"
Cohesion: 0.29
Nodes (8): compute_msre(), compute_msre_single(), compute_transport(), cone(), flow_steady(), init(), solve(), solve_transport()

### Community 53 - "solve_quasi_static_transport"
Cohesion: 0.17
Nodes (6): bilin(), ray_stepsize_pixel_center(), solve_quasi_static_transport(), _stratified_spawn_indices(), _subcell_index(), _trace_points()

### Community 54 - "geotransport/path.cu"
Cohesion: 0.07
Nodes (24): block(), __gradient(), gradient(), block(), __normalize(), __solve_uniform(), solve_uniform(), __stepsize() (+16 more)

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

### Community 62 - "solve_quasi_static_transport"
Cohesion: 0.15
Nodes (7): 1. Main Hybrid Eroder (`run_eroder`) vs. Uncoupled Baseline, 2. Ray-Stepper Transport, Directional Bias & PDE Verification, 3. `S=4` Vector DAG Extractor (`build_death_attenuated_dag`) vs. Flow-Routing Baselines, Verified Metrics (`[RUN]`), ray_stepsize_pixel_center(), solve_quasi_static_transport(), _stratified_spawn_indices()

### Community 63 - "run_hybrid_eroder"
Cohesion: 0.23
Nodes (9): _deposit_lake_pool(), run_hybrid_eroder(), _deposit_pit_fill_neighborhood(), _deposit_stalled_particles(), _exit_domain_particles(), _find_unfilled_basin(), _is_domain_exit_cell(), _route_overflow_to_spill() (+1 more)

### Community 64 - "build_death_informed_surface"
Cohesion: 0.40
Nodes (4): build_death_informed_surface(), collect_subtree_pixels(), mark_active(), _sink_seeded_priority_flood_eps()

### Community 65 - "CellularDistanceFunction"
Cohesion: 0.33
Nodes (5): CellularDistanceFunction, CellularDistanceFunction_Euclidean, CellularDistanceFunction_EuclideanSq, CellularDistanceFunction_Hybrid, CellularDistanceFunction_Manhattan

### Community 66 - "build_depression_tree"
Cohesion: 0.06
Nodes (26): 4. Depression Tree (`build_depression_tree`) & Aridity Equilibrium (`solve_aridity_equilibrium`), run_nhd_validation(), check_1_analytic_ground_truth(), check_3_real_dems_and_bernoulli(), make_analytic_catchment_bowl(), Bug Caught & Fixed Before Full Run (`[RUN]`), 1. Motivation & Anti-Circularity Goal, 2. Multi-Regime Watershed Matrix (`GEMINI.md` Rule 5) (+18 more)

### Community 67 - "Lookup"
Cohesion: 0.40
Nodes (5): Lookup, Gradients2D, Gradients3D, RandVecs2D, RandVecs3D

### Community 68 - "TransformType3D"
Cohesion: 0.40
Nodes (5): TransformType3D, TransformType3D_DefaultOpenSimplex2, TransformType3D_ImproveXYPlanes, TransformType3D_ImproveXZPlanes, TransformType3D_None

### Community 69 - "solve_subtree"
Cohesion: 0.40
Nodes (3): _eval_single_basin_eq(), _mark_children_merged(), solve_subtree()

### Community 70 - "11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`)"
Cohesion: 0.50
Nodes (4): 11. Experiment 8 — General Depression-Tree Extractor & Real-DEM Micro-Pit Audit (`benchmarks/depression_tree.py`, `benchmarks/test8_tree_and_micropits.py`), Pre-Registered Hypotheses, Results `[RUN]`, Verification & `[RETRACTION]`

### Community 71 - "Droplet Hydrology — Project Guidelines & Rigor Standards"
Cohesion: 0.50
Nodes (4): Core Principle: Earn Every Claim, Droplet Hydrology — Project Guidelines & Rigor Standards, graphify, Non-Negotiable Rigor Rules

### Community 72 - "2. Specific Bugs & Mechanisms Uncovered (`[RUN]`)"
Cohesion: 0.22
Nodes (9): 1. Summary of the Audit & Iteration, 2.1 1-Pixel `Q_grid` vs. Particle-Path Misalignment, 2.2 Asymmetric Scaling Between Erosion (`Q^-0.5`) and Deposition (`1.0`), 2.3 Localized `3×3` Lake-Entry Delta Mounds Fragment Basins (`[RETRACTION]`), 2.4 Premature Trunk-Particle Termination & Concurrent Baselevel Overshoot, 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`), 3. Diagnostic & Evaluation Lessons, 4. Open Items & Hypotheses Going Forward (`[HYPOTHESIS]`) (+1 more)

### Community 77 - "D4_t"
Cohesion: 0.22
Nodes (6): D4_t, K, shift, D8_t, K, shift

### Community 78 - "build_depression_tree"
Cohesion: 0.25
Nodes (4): build_depression_tree(), _build_node_curves(), _classify_flats(), _detect_surface_lakes()

### Community 79 - "Future Work — Droplet Hydrology"
Cohesion: 0.40
Nodes (5): 1. Large-Lake Inputs & Non-Glacial Water Sources (`[HYPOTHESIS]`), 2. Solver Fixes & Performance Upgrades (From Tests 8–11), 3. Phase-4 Sediment Infill & Hybrid Eroder Extensions (`[HYPOTHESIS]`), 4. Open Hydrology, Geometry & Rendering Questions, Future Work — Droplet Hydrology

### Community 80 - "19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`)"
Cohesion: 0.67
Nodes (3): 19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`), Pre-Registered Hypotheses, Results `[RUN]` (`py benchmarks/test14_landlab_benchmark.py`, `411.1 s`)

### Community 82 - "2. Orientation Bias & Readout Artifact Verification"
Cohesion: 0.67
Nodes (3): 2.1 `mfd_field` Analytic Plane & Cone Check `[RUN]`, 2.2 Hidden 45° Bias in `occ` + `extract.py` `Q` Readout `[RUN]`, 2. Orientation Bias & Readout Artifact Verification

### Community 83 - "compute_hillslope_and_spill_links"
Cohesion: 0.25
Nodes (4): build_raw_unfilled_field(), compute_hillslope_and_spill_links(), _d8_open_dir(), _outlet_dist_bfs()

### Community 84 - "update_hydrodynamics_step"
Cohesion: 0.25
Nodes (6): 3. Audit & Fix of `hybrid_eroder.py` on `orogeny_raw.npz` `256×256` Crop `[RUN]`, Before vs. After Comparison (`256×256` Orogeny Crop), `test12` Dammed Valley (`96×96`, `5×8×2,500`, `seed=42`), Three Root Bugs Diagnosed & Fixed, update_hydrodynamics_step(), upwind_downhill_grad()

### Community 86 - "extract.py"
Cohesion: 0.29
Nodes (3): nbrs(), prune(), report()

### Community 88 - "extract_dag"
Cohesion: 0.25
Nodes (4): breach_thin_saddles(), extract_dag(), _find_thin_saddle_breach(), _smoke_check()

### Community 89 - "build_death_attenuated_dag"
Cohesion: 0.29
Nodes (3): build_death_attenuated_dag(), cell(), sub_rc()

### Community 90 - "build_hydrology_snapshot"
Cohesion: 0.29
Nodes (4): build_hydrology_snapshot(), _collect_subtree_pixels(), pre_resolve_micropits(), _refresh_hydro()

### Community 91 - "solve_aridity_equilibrium"
Cohesion: 0.33
Nodes (4): _eval_single_basin_eq(), solve_aridity_equilibrium(), _mark_children_merged(), solve_subtree()

### Community 92 - "geotransport"
Cohesion: 0.29
Nodes (6): Building from Source, Details, geotransport, Installation, Reading the Source Code, Repository Structure

### Community 93 - "FastNoiseLite.h"
Cohesion: 0.40
Nodes (3): FastNoiseLite::Arguments_must_be_floating_point_values<double>, FastNoiseLite::Arguments_must_be_floating_point_values<float>, FastNoiseLite::Arguments_must_be_floating_point_values<long double>

### Community 94 - "build_death_informed_surface"
Cohesion: 0.40
Nodes (3): build_death_informed_surface(), mark_active(), _sink_seeded_priority_flood_eps()

### Community 97 - "12. Experiment 9 — Death Semantics, Death-Informed Infill & Attenuated DAG (`benchmarks/death_infill_solver.py`, `benchmarks/test9_death_informed_hydrology.py`)"
Cohesion: 0.50
Nodes (4): 12. Experiment 9 — Death Semantics, Death-Informed Infill & Attenuated DAG (`benchmarks/death_infill_solver.py`, `benchmarks/test9_death_informed_hydrology.py`), Caveats & Lessons, Pre-Registered Hypotheses, Results `[RUN]`

### Community 98 - "13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`)"
Cohesion: 0.67
Nodes (3): 13. Experiment 10 — Physical Storm-Overflow Micro-Pit Separation (`benchmarks/test10_storm_micropits.py`), Pre-Registered Hypotheses, Results `[RUN]` (`22.1s`)

## Knowledge Gaps
- **148 isolated node(s):** `bedShearDebris`, `bedShearWater`, `critSlopeBedrock`, `critSlopeSediment`, `densityDebris` (+143 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 599 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **20 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `FastNoiseLite` connect `FastNoiseLite` to `CellularDistanceFunction`, `.GenNoiseSingle`, `Lookup`, `noise_param_t`, `TransformType3D`, `FractalType`, `DomainWarpType`, `.DoSingleDomainWarp`, `CellularReturnType`, `FastNoiseLite.h`?**
  _High betweenness centrality (0.153) - this node is a cross-community bridge._
- **Are the 9 inferred relationships involving `build_depression_tree()` (e.g. with `4. Depression Tree (`build_depression_tree`) & Aridity Equilibrium (`solve_aridity_equilibrium`)` and `Bug Caught & Fixed Before Full Run (`[RUN]`)`) actually correct?**
  _`build_depression_tree()` has 9 INFERRED edges - model-reasoned connections that need verification._
- **What connects `bedShearDebris`, `bedShearWater`, `critSlopeBedrock` to the rest of the system?**
  _148 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `morton2D.h` be split into smaller, more focused modules?**
  _Cohesion score 0.052289815447710185 - nodes in this community are weakly interconnected._
- **Why does `priority_flood_eps()` connect `verify_audit.py` to `numpy`, `build_depression_tree`, `time`, `run_readme_benchmarks.py`, `test13_merge_bias.py`, `_detect_surface_lakes`, `7. Experiment 5 — Decoupled Horn 3×3 + $(\hat{g} \cdot \hat{u}_i)_+^p$ Weighting (`benchmarks/test5_horn_decoupled.py`)`, `19. Experiment 14 — Independent Landlab 2.11 Benchmark & `outlet_mask` Stall Fix (`benchmarks/test14_landlab_benchmark.py`)`, `8. Experiment 6 — Equal-Radius `r=1` Bilinear `mfd_field` (`benchmarks/test6_r1_mfd_field.py`)`, `Pre-Registration — Grafting McDonald & Cordonnier (2026) as Pass 1`, `param_t`?**
  _High betweenness centrality (0.100) - this node is a cross-community bridge._
- **Should `verify_audit.py` be split into smaller, more focused modules?**
  _Cohesion score 0.13768115942028986 - nodes in this community are weakly interconnected._
- **Why does `noise_param_t` connect `noise_param_t` to `FastNoiseLite`, `tensor`, `FractalType`?**
  _High betweenness centrality (0.099) - this node is a cross-community bridge._