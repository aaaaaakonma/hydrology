# Droplet Hydrology — Project Guidelines & Rigor Standards

## Core Principle: Earn Every Claim
This project explores continuous droplet hydrology (streamline extraction, discharge accumulation, terrain cross-sections, and lake storage dynamics). Because particle/grid methods easily produce plausible-looking plots that hide discretization bias or circular validation, **strict empirical rigor is mandatory** on every experiment.

## Non-Negotiable Rigor Rules

1. **Pre-register hypotheses before running experiments.**
   - Write down explicit, quantitative predictions and pass/fail criteria *before* executing new benchmarks or inspecting outputs.
   - Never move goalposts or invent post-hoc pass criteria after seeing the numbers.

2. **Watch for circularity.**
   - Do not validate a method solely against an algorithm it was built from (e.g., validating `mfd_field` droplets against `MFD`/`D8` on the same pit-filled DEM only tests self-consistency, not accuracy).
   - Always include **independent ground truth** (analytic surfaces with exact thalwegs/catchments) and **strong baselines** (`D-infinity`, `4×` upsampled `D8`/`MFD` + splines, `solve_ivp` LSODA).

3. **Forbidden shortcuts (from project ground rules):**
   - Do **not** smooth/blur `Q` or outputs solely to make a comparison pass after seeing bad monotonicity or scatter.
   - Do **not** drop outlier cells, cherry-pick favorable thresholds/bins, or fit post-hoc scale factors without reporting the unadjusted numbers alongside.
   - Do **not** hide `max3x3` or neighborhood tolerances in summary tables; state the exact window/metric used.
   - Do **not** use rasterized cross-section integrals to benchmark directional/mass accuracy when the rasterizer itself has angle-dependent spacing bias (e.g., $\sqrt{2}$ diagonal spacing on coalesced 1-px tracks).

4. **Distinguish verified facts from hypotheses.**
   - Use explicit provenance when documenting findings:
     - `[RUN]`: directly observed from an executed script in the current repo, with exact command and seed.
     - `[HYPOTHESIS]`: reasoned prediction or mechanism not yet tested.
     - `[RETRACTION]`: prior claim falsified by a test—keep a visible log so mistakes aren't recycled.
   - Only quote numbers from actual saved logs or fresh runs. Never extrapolate or round away failures.

5. **Test across diverse terrain regimes, not one steep DEM.**
   - Any claimed improvement must be checked on:
     - Analytic planes, cones, and off-axis curved valleys (`22.5°` / `45°`, steep and gentle wall-to-bed ratios).
     - Real DEMs spanning steep canyons, flat meandering floodplains, and arid fans/closed basins (see `benchmarks/dem_loader.py`).
     - Eroded float heightmaps (Pass-1 output) when testing Pass-2 continuous-gradient claims.

6. **Stop and document blockers.**
   - If three consecutive fixes fail on an issue, stop tuning parameters, write down the failure mode and evidence, and re-examine the underlying formulation instead of stacking patches.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, run `graphify query "<question>"` before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. Read raw files only for lines the graph or an earlier read already located. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.
