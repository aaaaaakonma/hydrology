"""Unified Droplet Hydrology package.

Primary entry points:
- ``run_eroder`` / ``run_hybrid_eroder``: Hybrid McDonald-grafted momentum-coupled
  + lake-coupled particle eroder (main eroder).
- ``build_depression_tree``: O(N log N) nested depression merge/spill tree.
- ``solve_aridity_equilibrium`` / ``build_death_attenuated_dag``: Aridity-coupled
  lake equilibrium and S=4 streamline DAG extraction.
- ``build_hydrology_snapshot``: Combined depression tree, aridity equilibrium,
  and coupled Q_grid snapshot.
"""

from .death_infill_solver import (
    FATE_EVAP_SPILL,
    FATE_LAKE_EQ,
    FATE_OUTLET,
    FATE_PLAYA_DRY,
    FATE_STALL,
    build_death_attenuated_dag,
    build_hydrology_snapshot,
    compute_hillslope_and_spill_links,
    solve_aridity_equilibrium,
)
from .depression_tree import breach_thin_saddles, build_depression_tree
from .hybrid_eroder import (
    ray_stepsize_pixel_center,
    run_hybrid_eroder,
    solve_quasi_static_transport,
    upwind_downhill_grad,
    update_hydrodynamics_step,
)

run_eroder = run_hybrid_eroder

__all__ = [
    "run_eroder",
    "run_hybrid_eroder",
    "solve_quasi_static_transport",
    "update_hydrodynamics_step",
    "ray_stepsize_pixel_center",
    "upwind_downhill_grad",
    "build_hydrology_snapshot",
    "build_depression_tree",
    "breach_thin_saddles",
    "compute_hillslope_and_spill_links",
    "solve_aridity_equilibrium",
    "build_death_attenuated_dag",
    "FATE_OUTLET",
    "FATE_PLAYA_DRY",
    "FATE_LAKE_EQ",
    "FATE_EVAP_SPILL",
    "FATE_STALL",
]
