# Lessons Learned — Legacy Fixed-Step Eroder Audit (`coupled_eroder.py`)

> **Note:** [coupled_eroder.py](../droplet_hydrology/coupled_eroder.py) is now the **legacy fixed-step baseline**; the active main eroder is [hybrid_eroder.py](../droplet_hydrology/hybrid_eroder.py) (`droplet_hydrology.run_eroder`, see [HYBRID-RESULT.md](HYBRID-RESULT.md)). These audit lessons remain directly relevant because `hybrid_eroder.py` inherits the `3×3` `Q` widening, symmetric `q_e` deposition scaling, full-domain flight, baselevel headroom clamp, and bottom-up horizontal lake bed infill established here.

Records verified findings (`[RUN]`), falsified hypotheses (`[RETRACTION]`), and engineering lessons (`[HYPOTHESIS]`) from auditing [orogeny_eroded_k25.npz](../procgen/orogeny_eroded_k25.npz) and iterating on [coupled_eroder.py](../droplet_hydrology/coupled_eroder.py) + [test12_coupled_eroder.py](../benchmarks/test12_coupled_eroder.py). Provenance tags follow [GEMINI.md](../GEMINI.md).

---

## 1. Summary of the Audit & Iteration

- **Core takeaway:** Exact mass closure (`~1e-15`) and plausible hillshade previews can hide severe local geomorphic pathologies. Auditing `dz` extremes, `Q`-binned erosion/deposition fractions, and free-terrain vs. lake-mask separation revealed three distinct coupled bugs in the original erosion pass—and showed why fixing only `Q` scaling was insufficient without also fixing lake-delta fragmentation.
- **Net result after fixing all four issues in [coupled_eroder.py](../droplet_hydrology/coupled_eroder.py):**
  - Free-flowing non-lake plugs `> 1.0 m` on the `256×256` `orogeny` crop dropped **`94 -> 0`** (`-100%`), and `> 0.5 m` dropped **`297 -> 4`** (`-98.7%`) in the matched A/B run (`varC_bedlake`, `eff_max_steps=600`). `[RUN]`
  - Free trunk channels (`Q >= 500`) shifted from `65%` eroding / `34%` aggrading (`med = -0.0176 m`) to **`90%` eroding / `7%` aggrading (`med = -0.0308 m`)**. `[RUN]`
  - In [test12_coupled_eroder.py](../benchmarks/test12_coupled_eroder.py) (`max_particle_steps=160`), depression roots improved **`667 (raw) -> 629 (old) -> 598`**, total pit volume dropped **`16,497.4 -> 15,783.6 -> 14,708.6`**, `max_ocean = 0.0000`, and mass closure held at `1.60e-15`. `[RUN]`

---

## 2. Specific Bugs & Mechanisms Uncovered (`[RUN]`)

### 2.1 1-Pixel `Q_grid` vs. Particle-Path Misalignment
- **Mechanism:** `build_hydrology_snapshot` stamped `dag["Q"]` (`S=2`) onto nearest integer pixels via `np.maximum.at`, leaving surrounding cells at `Q = 1.0` (`16,203` land cells on `orogeny_eroded_k25.npz` had `Q < 10` inside a `3×3` window of `Q >= 1000`). Meanwhile, particles steered on `bilin(np.gradient(z))` with `inertia = 0.15`.
- **Observed failure in `orogeny_eroded_k25.npz`:**
  - Stepping `0.5–1` cell off the 1-px `Q` spine collapsed `cap ∝ Q^0.35`, dumping `177` land plugs `> +2.0 m` (`65.5%` with `Q < 20` within `5×5` of `Q >= 100`), e.g. a **`+5.12 m`** canyon mound at `(948, 741)` (`z: 13.04 -> 18.16 m`) that dammed and diverted the channel.
  - Under-saturated particles hitting `Q = 1.0` next to a trunk jumped `Q_er = Q^-0.5` up to `~100×`, drilling 1-px vertical slots such as **`-14.33 m`** at `(677, 484)` (`Q = 1.0`, two cells from `Q = 11,110`).
- **Fix:** Widen `Q_grid` across a `3×3` land footprint via `maximum_filter(Q_grid, size=3)` (preserving `outlet_mask` cells).

### 2.2 Asymmetric Scaling Between Erosion (`Q^-0.5`) and Deposition (`1.0`)
- **Mechanism:** `er_amt` was attenuated by `q_e = Q^-0.5` (`0.01` at `Q = 10,000`) to prevent $Q^{1.5}$ trunk runaway, while `dep_amt` ran at unscaled `dep_rate = 0.15` (`~53×` faster per step than `erode_rate * q_e` at `Q = 10,000`).
- **Observed failure:** On `orogeny_eroded_k25.npz` (`Q >= 1000`, `11,753` cells), **more trunk cells aggraded (`36.2%`, `dz > 1e-3`) than eroded (`34.2%`, `dz < -1e-3`)**, pinning median trunk `dz` at `0.0000`.
- **Fix:** Scale `dep_amt` symmetrically by `q_e` so erosion and deposition relax toward transport capacity over a consistent length scale.

### 2.3 Localized `3×3` Lake-Entry Delta Mounds Fragment Basins (`[RETRACTION]`)
- **Failed intermediate hypothesis (`[RETRACTION]`):** Pre-registered `varA` predicted that `Q_grid` widening + symmetric `q_e` deposition alone would cut `> 1 m` plugs by `>= 70%` on the `256×256` crop. In fact, total `> 1 m` plugs only dropped `492 -> 454` (`-7.7%`), `roots` worsened (`629 -> 683`), `micro(V <= 2)` worsened (`457 -> 527`), `S=4` DAG stalls jumped `0 -> 96`, and on the `dammed_valley` arid test (`k=25.0`) `deep_floor` inverted to **`-0.8058 m` erosion**.
- **Root cause:**
  1. Separating free terrain from `spill_mask_id >= 0` (`12,895` cells in the `256×256` crop) showed `varB` actually eliminated **`100%` of free non-lake plugs `> 1 m`** (`8 -> 0` at epoch 1); the remaining `~46`–`50` mounds were **inside lakes** (`(26,14)`, `(103,68)`).
  2. `_deposit_lake_pool` previously filled `3×3` patches around lake entry points `(r_e, c_e)` up to `min(max(h_eq, z[r_e, c_e]), h_sp)`. Because symmetric `q_e` delivered more sediment into lakes, those `3×3` inlet mounds grew fast enough to **cut smooth basins into disconnected sub-pits** (`roots: 1 -> 2 -> 29 -> 54` on the `k=25.0` dammed valley), shrinking `A_spill` and falsely flipping an arid terminal lake into `spilling` breach.
- **Fix:** Replace `3×3` inlet mounds in `_deposit_lake_pool` with pure bottom-up horizontal bed infill capped at `h_spill`.

### 2.4 Premature Trunk-Particle Termination & Concurrent Baselevel Overshoot
- **Premature break:** `coupled_eroder.py` broke out of each batch once `alive <= max(8, batch_size // 100)` after `step >= 60` (`30` cells), specifically terminating the last `1%` of long-river particles mid-valley and flushing their sediment into `ep_exit_sed`. (On `orogeny_eroded_k25.npz` with `max_particle_steps=220`, `7,160.6` of `23,930.3` eroded sediment—`29.9%`—exited vs. `708.4` coastal delta.)
- **Baselevel race condition:** Clamping each particle's `take` against pre-`np.add.at` `z` allowed concurrent particles in the same step to erode `4` initial land cells on `orogeny_eroded_k25.npz` below `sea_level` (`min = -0.0586 m`).
- **Fix:** Removed the `step >= 60` early break and scaled per-cell batch erosion requests against exact `z - baselevel` headroom before `np.add.at` (`min_land = 0.0000` verified).

---

## 3. Diagnostic & Evaluation Lessons

1. **Always separate free terrain from both `sink_basin` AND `spill_mask_id`:** Masking only closed sinks (`sink_basin < 0`) misclassifies `~20%` of terrain inside spilling lakes as "channel plugs" and hides whether hillslope/channel deposition actually improved.
2. **Distinguish `strict_8nbr_pits` from `equal_8nbr_flats`:** On `orogeny_eroded_k25.npz`, naive `z <= min(8 nbrs)` jumped `13,130 -> 14,995`, which turned out to be `strict_8nbr_pits` falling `13,128 -> 12,561` while `equal_8nbr_flats` rose `2 -> 2,434` on horizontal lake beds. Similarly, `plain_grad` `stall%` rose `1.2% -> 11.8%` on `coupled_240k` specifically because horizontal lake infill produces flat lake floors (`gm == 0`), which `mfd_field(z_eff)` + `_classify_flats` handles cleanly (`DAG stalls = 3`, `cyc = 0.0009%`).
3. **Never rely on global closure or median `dz` alone:** Inspecting the worst `argmin`/`argmax` `9×9` patches and `Q`-binned erosion/deposition splits immediately exposed the `1-px` misalignment and `Q^-0.5` asymmetry that `1.25e-15` mass closure masked.

---

## 4. Open Items & Hypotheses Going Forward (`[HYPOTHESIS]`)

1. **Refresh full `1024×1024` artifacts:** [orogeny_eroded_k25.npz](../procgen/orogeny_eroded_k25.npz) and [orogeny_eroded_preview.png](../procgen/orogeny_eroded_preview.png) still come from the pre-fix legacy run; re-running [run_orogeny_coupled.py](../benchmarks/run_orogeny_coupled.py) (which now defaults to `run_hybrid_eroder`) will regenerate them with the main hybrid eroder.
2. **Bank slumping / angle-of-repose relaxation:** Even with `Q_grid` widened to `3×3`, zero thermal relaxation still allows steep vertical drops near knickpoints/coastlines (`min_free_dz = -4.683 m` at epoch 1 in `varB`) and leaves `plain_grad` exit around `8.2%`. Adding angle-of-repose talus slumping (rather than uniform Gaussian smoothing) is the natural next ablation.
3. **Safe shoreline deltas:** Any future deltaic progradation should fill strictly from the shoreline elevation contour inward/downward below `h_eq` (or blend with `bed_horizontal`) so deltas never build isolated `3×3` mounds above `h_eq` that split lake connectivity.
