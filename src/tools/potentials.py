"""
Basic potentials for quantum simulations.

Every potential implements:

    evaluate(grid) -> np.ndarray

and returns the potential energy V evaluated on every grid point.
The returned array must have the same shape as the grid.
"""

import numpy as np
from .grids import Grid1D, Grid2D, Grid3D

# ---------------------------------------------------------------------------
# 1D potentials
# ---------------------------------------------------------------------------

class FreePotential1D:
    """V(x) = 0"""

    def evaluate(self, grid: Grid1D) -> np.ndarray:
        return np.zeros(grid.shape, dtype=float)


class HarmonicPotential1D:
    """
    Harmonic oscillator:

        V(x) = 0.5 * m * omega^2 * (x - x0)^2

    By default m = 1.
    """

    def __init__(self, omega: float = 1.0, x0: float = 0.0, m: float = 1.0):
        self.omega = omega
        self.x0 = x0
        self.m = m

    def evaluate(self, grid: Grid1D) -> np.ndarray:
        return 0.5 * self.m * self.omega**2 * (grid.x - self.x0)**2


class InfiniteWellPotential1D:
    """
    Hard-wall box.

    V(x) = 0 inside [x_left, x_right]
    V(x) = V_wall outside.

    For a true infinite wall use a very large V_wall.
    """

    def __init__(self, x_left: float, x_right: float, V_wall: float = 1e6):
        self.x_left = x_left
        self.x_right = x_right
        self.V_wall = V_wall

    def evaluate(self, grid: Grid1D) -> np.ndarray:
        V = np.full(grid.shape, self.V_wall, dtype=float)
        inside = (grid.x >= self.x_left) & (grid.x <= self.x_right)
        V[inside] = 0.0
        return V


class BarrierPotential1D:
    """
    Rectangular potential barrier:

        V(x) = V0 for x_left <= x <= x_right
        V(x) = 0 otherwise
    """

    def __init__(self, x_left: float, x_right: float, V0: float):
        self.x_left = x_left
        self.x_right = x_right
        self.V0 = V0

    def evaluate(self, grid: Grid1D) -> np.ndarray:
        V = np.zeros(grid.shape, dtype=float)
        mask = (grid.x >= self.x_left) & (grid.x <= self.x_right)
        V[mask] = self.V0
        return V


class DoubleWellPotential1D:
    """
    Symmetric double well:

        V(x) = a * (x^2 - x0^2)^2
    """

    def __init__(self, a: float = 1.0, x0: float = 1.0):
        self.a = a
        self.x0 = x0

    def evaluate(self, grid: Grid1D) -> np.ndarray:
        return self.a * (grid.x**2 - self.x0**2)**2


class GaussianBarrierPotential1D:
    """
    Gaussian barrier:

        V(x) = V0 * exp(-(x - x0)^2 / (2 * sigma^2))
    """

    def __init__(self, V0: float, x0: float = 0.0, sigma: float = 1.0):
        self.V0 = V0
        self.x0 = x0
        self.sigma = sigma

    def evaluate(self, grid: Grid1D) -> np.ndarray:
        return self.V0 * np.exp(
            -(grid.x - self.x0)**2 / (2.0 * self.sigma**2)
        )


# ---------------------------------------------------------------------------
# 2D potentials
# ---------------------------------------------------------------------------

class FreePotential2D:
    """V(x, y) = 0"""

    def evaluate(self, grid: Grid2D) -> np.ndarray:
        return np.zeros(grid.shape, dtype=float)


class HarmonicPotential2D:
    """
    Isotropic or anisotropic harmonic oscillator:

        V(x, y) = 0.5 * m * (
            omega_x^2 * (x - x0)^2 +
            omega_y^2 * (y - y0)^2
        )
    """

    def __init__(
        self,
        omega_x: float = 1.0,
        omega_y: float = 1.0,
        x0: float = 0.0,
        y0: float = 0.0,
        m: float = 1.0,
    ):
        self.omega_x = omega_x
        self.omega_y = omega_y
        self.x0 = x0
        self.y0 = y0
        self.m = m

    def evaluate(self, grid: Grid2D) -> np.ndarray:
        return 0.5 * self.m * (
            self.omega_x**2 * (grid.X - self.x0)**2 +
            self.omega_y**2 * (grid.Y - self.y0)**2
        )


class CircularWellPotential2D:
    """
    Circular hard-wall potential:

        V = 0 for r <= radius
        V = V_wall for r > radius
    """

    def __init__(self, radius: float, V_wall: float = 1e6):
        self.radius = radius
        self.V_wall = V_wall

    def evaluate(self, grid: Grid2D) -> np.ndarray:
        r = np.sqrt(grid.X**2 + grid.Y**2)
        V = np.full(grid.shape, self.V_wall, dtype=float)
        V[r <= self.radius] = 0.0
        return V


class GaussianBarrierPotential2D:
    """
    Circular Gaussian barrier centered at (x0, y0).
    """

    def __init__(
        self,
        V0: float,
        x0: float = 0.0,
        y0: float = 0.0,
        sigma: float = 1.0,
    ):
        self.V0 = V0
        self.x0 = x0
        self.y0 = y0
        self.sigma = sigma

    def evaluate(self, grid: Grid2D) -> np.ndarray:
        r2 = (grid.X - self.x0)**2 + (grid.Y - self.y0)**2
        return self.V0 * np.exp(-r2 / (2.0 * self.sigma**2))


# ---------------------------------------------------------------------------
# 3D potentials
# ---------------------------------------------------------------------------

class FreePotential3D:
    """V(x, y, z) = 0"""

    def evaluate(self, grid: Grid3D) -> np.ndarray:
        return np.zeros(grid.shape, dtype=float)


class HarmonicPotential3D:
    """
    Anisotropic 3D harmonic oscillator.
    """

    def __init__(
        self,
        omega_x: float = 1.0,
        omega_y: float = 1.0,
        omega_z: float = 1.0,
        x0: float = 0.0,
        y0: float = 0.0,
        z0: float = 0.0,
        m: float = 1.0,
    ):
        self.omega_x = omega_x
        self.omega_y = omega_y
        self.omega_z = omega_z
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0
        self.m = m

    def evaluate(self, grid: Grid3D) -> np.ndarray:
        return 0.5 * self.m * (
            self.omega_x**2 * (grid.X - self.x0)**2 +
            self.omega_y**2 * (grid.Y - self.y0)**2 +
            self.omega_z**2 * (grid.Z - self.z0)**2
        )


class SphericalWellPotential3D:
    """
    Spherical hard-wall potential:

        V = 0 for r <= radius
        V = V_wall for r > radius
    """

    def __init__(self, radius: float, V_wall: float = 1e6):
        self.radius = radius
        self.V_wall = V_wall

    def evaluate(self, grid: Grid3D) -> np.ndarray:
        r = np.sqrt(grid.X**2 + grid.Y**2 + grid.Z**2)
        V = np.full(grid.shape, self.V_wall, dtype=float)
        V[r <= self.radius] = 0.0
        return V