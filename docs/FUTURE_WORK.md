# Future Work — Droplet Hydrology

Planned extensions, deferred optimizations, and open research directions. Follows provenance tags from [GEMINI.md](../GEMINI.md) (`[RUN]` = directly measured in current repo, `[HYPOTHESIS]` = reasoned design/prediction not yet tested).

---

## 1. Large-Lake Inputs & Non-Glacial Water Sources (`[HYPOTHESIS]`)

Seasonal glacial melt is explicitly **out of scope**. Large perennial lakes on arid/semi-arid terrain can be sustained cleanly without it via three incremental upgrades to [death_infill_solver.py](../droplet_hydrology/death_infill_solver.py):

1. **Basin-Scale Catchment Ratios ($A_{\text{catch}} / A_{\text{lake}} \ge k$)**
   - `[RUN]` Note from `test11` / `test9`: the `256×256` `fan_nv` tile clipped surrounding mountain catchments (`V_max = 89.0`). Testing on full basin-scale DEMs allows large $A_{\text{catch}} / A_{\text{lake}}$ ratios to sustain large equilibrium lakes naturally under $k = E/P \gg 1$.
2. **Orographic Rainfall $P(x, y)$ & Elevation-Dependent Evaporation $E(z)$**
   - Replace uniform droplet spawn weight `rain = 1.0` with spatially varying weight $w(x, y) = P(x, y)$ (higher precipitation on ridges/windward uplands) and local basin-floor evaporation $E(x, y)$ (higher on hot low-elevation playas).
   - `[HYPOTHESIS]` Feeds arid terminal basins from wet uplands with minimal solver changes (2-line spawn-weight + local-$E$ modification).
3. **1-Bucket Groundwater & Subsurface Exchange (No Full 3D Darcy PDE)**
   - **Catchment baseflow reservoir ($S_{\text{gw}}$):** Partition infiltration into a slow linear bucket ($\frac{dS_{\text{gw}}}{dt} = I - S_{\text{gw}} / \tau_{\text{gw}}$) that discharges steadily at valley bottoms / lake floors, keeping perennial rivers and lakes alive between storms.
   - **Alluvial-fan / desert losing streams:** Add per-step infiltration death (`loss_per_step`) on permeable fan surfaces so small streams sink before reaching the playa and optionally feed $S_{\text{gw}}$ springs.
   - **Underground lake seepage:** Add porous-rim / karst seepage $Q_{\text{seep}} = c_{\text{seep}} \cdot (h - h_{\text{down}})$ inside closed basins so closed lakes can drain subsurface into lower adjacent valleys without overtopping their surface rim.

---

## 2. Solver Fixes & Performance Upgrades (From Tests 8–11)

1. **Fixed Evaporative Cap on Flat Playas (`[HYPOTHESIS]` — `fan_nv` Bias Fix)**
   - `[RUN]` On `fan_nv` (`k=1.0`), local $\varepsilon$-ramps around filled spilling lakes slightly increased `Q_in_dag` over the raw hillslope trace, causing fixed multiplicative `alpha = Q_out_eq / Q_in_eq` to over-evaporate (`Q_out_dag = 63,269` vs `eq_Qout = 65,060`).
   - `[HYPOTHESIS]` Scaling a lake's `is_final_exit` links by `alpha_dag = max(1 - Q_evap_eq / Q_in_dag, 0)` (capping total evaporation at physical $k \cdot A(h_{\text{eq}})$) will reduce `|Q_out_dag - eq_Qout| / N_tot` on `fan_nv` from `~2.7%` to `< 0.3%`.
2. **Invariant Hillslope DAG Caching & `ot_meander` Unblocking (`[HYPOTHESIS]`)**
   - `[RUN]` [test9_death_informed_hydrology.py](../benchmarks/test9_death_informed_hydrology.py) took `235.2s` for 3 DEMs, and `ot_meander` (`37.5%` filled wide floodplain) timed out at `k=2.50` because [build_death_attenuated_dag](../droplet_hydrology/death_infill_solver.py) re-traced all `N` droplets on `S=4` for every `k`.
   - `[HYPOTHESIS]` Caching the $k$-invariant hillslope DAG outside closed basins and only updating lake nodes/attenuations per $k$ will cut 5-`k` sweeps on `ot_meander` from `> 180s` to `< 15s`.

---

## 3. Phase-4 Sediment Infill & Hybrid Eroder Extensions (`[HYPOTHESIS]`)

- **Shoreline-Delta Progradation vs. Horizontal Bed Fill:** [sediment_infill.py](../droplet_hydrology/sediment_infill.py) verified `bed_horizontal` and Brune "hungry water" trapping on synthetic bowls (`test11`), and `hybrid_eroder.py` uses bottom-up horizontal bed fill in `_deposit_lake_pool` to avoid `3×3` inlet-delta basin fragmentation ([LESSONS.md](LESSONS.md) §2.3). Next: test shoreline-contour progradation strictly below `h_eq` and alluvial-fan bypass once a dry playa reaches `h_spill`.
- **Angle-of-Repose Bank Slumping:** Zero thermal relaxation in `hybrid_eroder.py` / `coupled_eroder.py` preserves crisp canyons and exact mass closure, but still leaves steep local drops near knickpoints/coastlines; test selective talus relaxation above angle of repose.
- **Refresh `1024×1024` `procgen/` artifacts:** Re-run [run_orogeny_coupled.py](../benchmarks/run_orogeny_coupled.py) with the main hybrid eroder so [orogeny_eroded_k25.npz](../procgen/orogeny_eroded_k25.npz) reflects the current `hybrid_eroder.py` solver.

---

## 4. Open Hydrology, Geometry & Rendering Questions

- **Cross-section width/depth extraction (confirmed necessary):** [HYBRID-RESULT.md](HYBRID-RESULT.md) falsified using `hybrid_eroder`'s `h_f` as hydraulic width (`b = 0.180`, `R² = 0.018`). Width and bankfull depth must be measured by sampling terrain cross-sections along DAG centerlines (thalweg, bank break, bankfull depth) and reconciling against $w = a Q^{0.5}$.
- **Pass-2 extraction on `hybrid_eroder` terrain:** Evaluate DAG centerline extraction and `plain_grad` vs `mfd_field(z_eff, p=2)` on refreshed `hybrid_eroder` 1024×1024 outputs.
- **Confluence water-surface consistency & monotone 1D water levels** across branching/merging lakes and junctions.
- **Incremental runtime edits & GPU port** (persistent threads / warp-level trunk aggregation on frozen fields).
