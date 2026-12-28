"""Tools package - shared utilities for simulations."""

from .grids import Grid1D, Grid2D, Grid3D
from .potentials import (
    FreePotential1D, HarmonicPotential1D,
    FreePotential2D, HarmonicPotential2D,
    FreePotential3D, HarmonicPotential3D
)
from .hidrosolver import EulerSuperfluid2DSolver, EulerSuperfluid3DSolver



__all__ = [
    # Grids
    "Grid1D", "Grid2D", "Grid3D",
    # Potentials
    "FreePotential1D", "HarmonicPotential1D",
    "FreePotential2D", "HarmonicPotential2D",
    "FreePotential3D", "HarmonicPotential3D",
    # Hydro solvers
    "EulerSuperfluid2DSolver", "EulerSuperfluid3DSolver",
]