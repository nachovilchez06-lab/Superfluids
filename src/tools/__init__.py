"""Tools package - shared utilities for simulations."""

from .grids import Grid1D, Grid2D, Grid3D
from .potentials import (
    FreePotential1D, HarmonicPotential1D,
    FreePotential2D, HarmonicPotential2D,
    FreePotential3D, HarmonicPotential3D
)
from .hidrosolver import EulerSuperfluid2DSolver, EulerSuperfluid3DSolver

# Quantum turbulence tools
from .quantum_turbulence import (
    VortexLine,
    create_vortex_ring,
    create_random_vortex_tangle,
    create_kolmogorov_spectrum_vortices,
    vortex_line_to_velocity,
    vortex_line_to_density,
    create_qt_initial_state,
    compute_energy_spectrum_3d,
    compute_energy_spectrum_2d,
    compute_qt_diagnostics,
    compute_helicity,
    compute_enstrophy,
    QTInitialCondition,
    KolmogorovQTIC,
    QTDiagnostics
)

__all__ = [
    # Grids
    "Grid1D", "Grid2D", "Grid3D",
    # Potentials
    "FreePotential1D", "HarmonicPotential1D",
    "FreePotential2D", "HarmonicPotential2D",
    "FreePotential3D", "HarmonicPotential3D",
    # Hydro solvers
    "EulerSuperfluid2DSolver", "EulerSuperfluid3DSolver",
    # Quantum turbulence
    "VortexLine",
    "create_vortex_ring",
    "create_random_vortex_tangle",
    "create_kolmogorov_spectrum_vortices",
    "vortex_line_to_velocity",
    "vortex_line_to_density",
    "create_qt_initial_state",
    "compute_energy_spectrum_3d",
    "compute_energy_spectrum_2d",
    "compute_qt_diagnostics",
    "compute_helicity",
    "compute_enstrophy",
    "QTInitialCondition",
    "KolmogorovQTIC",
    "QTDiagnostics",
]