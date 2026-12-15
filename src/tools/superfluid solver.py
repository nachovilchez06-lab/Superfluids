"""
Unified Superfluid Simulator
============================

Un simulador genérico y extensible para modelos de superfluidos que soporta:
- Euler 2-fluidos (Navier-Stokes cuántico)
- Gross-Pitaevskii (GP)
- Modelos híbridos futuros

Diseño: Strategy pattern para el solver + Config-driven para parámetros.
"""

from __future__ import annotations

import os
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional

import numpy as np

try:
    import pyfftw
    from pyfftw.interfaces.numpy_fft import fft2, ifft2
    pyfftw.interfaces.cache.enable()
    pyfftw.config.NUM_THREADS = 4
except ImportError:
    from numpy.fft import fft2, ifft2

from src.tools.grids import Grid2D, Grid3D
from src.tools.potentials import FreePotential2D, HarmonicPotential2D, FreePotential3D, HarmonicPotential3D
from src.tools.hidrosolver import EulerSuperfluid2DSolver
from src.tools.quantum_turbulence import (
    QTInitialCondition, KolmogorovQTIC,
    compute_qt_diagnostics
)


# ============================================================
# Data Classes for Configuration
# ============================================================

@dataclass
class GridConfig:
    """Grid configuration (2D or 3D)."""
    Nx: int = 256
    Ny: int = 256
    Nz: int = 32  # Ignored for 2D
    Lx: float = 40.0
    Ly: float = 40.0
    Lz: float = 20.0  # Ignored for 2D
    dimension: int = 2  # 2 or 3

    def make_grid(self):
        if self.dimension == 3:
            return Grid3D(self.Nx, -self.Lx/2, self.Lx/2,
                          self.Ny, -self.Ly/2, self.Ly/2,
                          self.Nz, -self.Lz/2, self.Lz/2)
        return Grid2D(self.Nx, -self.Lx/2, self.Lx/2,
                      self.Ny, -self.Ly/2, self.Ly/2)


@dataclass
class TimeConfig:
    """Time stepping configuration."""
    dt: float = 0.025
    T: float = 50.0
    stride_snap: int = 1  # auto-computed if <= 0
    n_out: int = 40  # console output frequency

    @property
    def num_steps(self) -> int:
        return int(round(self.T / self.dt))


@dataclass
class PhysicsConfig:
    """Physics parameters (model-specific)."""
    # Common
    g: float = 1.0
    quantum: bool = False

    # Euler/NS specific
    rho_vac: float = 0.02
    rho_min: float = 1e-6

    # GP specific
    # (uses g, quantum=True)

    # Vortex dipole specific
    kappa: float = 2.0 * np.pi
    n: float = 1.0
    d: float = 8.0  # separation
    a_core: float = 1.5  # core size
    a1: float = 1.0
    a2: float = -1.0
    omega: float = 0.1

    # Bright soliton specific
    rho_fondo: float = 1e-3
    amp_pico: float = 0.8
    x0: float = -8.0
    y0: float = 0.0
    v0x: float = 0.4
    v0y: float = 0.0

    # Quantum turbulence specific (3D)
    qt_n_rings: int = 30
    qt_min_radius: float = 2.0
    qt_max_radius: float = 8.0
    qt_background_density: float = 1.0
    qt_core_radius: float = 0.3
    qt_kolmogorov: bool = False
    qt_n_modes: int = 50
    qt_k_min: float = 1.0
    qt_k_max: float = 20.0

    def __post_init__(self):
        # Derived quantities
        self.mu = self.g * self.n
        self.xi = 1.0 / np.sqrt(2.0 * self.g * self.n) if self.g * self.n > 0 else 1.0


@dataclass
class OutputConfig:
    """Output configuration."""
    base_dir: str = "data/simulation_outputs/quantum/superfluids_ns"
    filename: str = "simulation.npz"
    compress: bool = True


@dataclass
class SimConfig:
    """Complete simulation configuration."""
    grid: GridConfig = field(default_factory=GridConfig)
    time: TimeConfig = field(default_factory=TimeConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    model: str = "euler_2fluid"  # 'euler_2fluid', 'gp', 'vortex_dipole', 'bright_soliton'


# ============================================================
# Initial Condition Builders
# ============================================================

class InitialCondition(ABC):
    """Abstract base for initial conditions."""

    @abstractmethod
    def build(self, grid: Grid2D, physics: PhysicsConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (rho, vx, vy) or (psi) depending on model."""
        pass


class VortexDipoleIC(InitialCondition):
    """Vortex dipole initial condition for Euler/GP."""

    def build(self, grid: Grid2D, physics: PhysicsConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X, Y = grid.X, grid.Y
        dx, dy = grid.dx, grid.dy
        kappa = physics.kappa
        a_core = physics.a_core * physics.xi
        d = physics.d * physics.xi
        a1, a2 = physics.a1, physics.a2

        y1, y2 = d / 2.0, -d / 2.0

        def vortex_velocity(a: float, xc: float, yc: float):
            ddx, ddy = X - xc, Y - yc
            s = (ddx**2 + ddy**2) / (a_core**2)
            f = np.where(s > 1e-12, -np.expm1(-s) / np.where(s > 1e-12, s, 1.0), 1.0) / (a_core**2)
            c = a * kappa / (2.0 * np.pi)
            return -c * f * ddy, c * f * ddx

        v1x, v1y = vortex_velocity(a1, 0.0, y1)
        v2x, v2y = vortex_velocity(a2, 0.0, y2)
        vx, vy = v1x + v2x, v1y + v2y

        # Thomas-Fermi profile
        V = HarmonicPotential2D(omega_x=physics.omega, omega_y=physics.omega)
        V_arr = np.asarray(V.evaluate(grid)) * np.ones_like(X)
        rho = np.maximum((physics.mu - V_arr - 0.5 * (vx**2 + vy**2)) / physics.g, physics.rho_min)

        return rho, vx, vy


class BrightSolitonIC(InitialCondition):
    """Bright soliton initial condition (quasi-1D)."""

    def build(self, grid: Grid2D, physics: PhysicsConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X, Y = grid.X, grid.Y

        # Exact sech^2 profile width
        ancho_x = 1.0 / np.sqrt(abs(physics.g) * physics.amp_pico)
        perfil = (1.0 / np.cosh((X - physics.x0) / ancho_x)) ** 2
        rho = physics.rho_fondo + physics.amp_pico * perfil

        vx = np.full_like(X, physics.v0x)
        vy = np.full_like(Y, physics.v0y)

        return rho, vx, vy


class GaussianWavepacketIC(InitialCondition):
    """Generic Gaussian wavepacket for GP."""

    def __init__(self, amplitude: float = 1.0, width: float = 1.0, center: tuple = (0.0, 0.0),
                 momentum: tuple = (0.0, 0.0)):
        self.amplitude = amplitude
        self.width = width
        self.center = center
        self.momentum = momentum

    def build(self, grid: Grid2D, physics: PhysicsConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X, Y = grid.X, grid.Y
        x0, y0 = self.center
        kx, ky = self.momentum

        # Gaussian wavepacket with momentum
        psi = self.amplitude * np.exp(-((X - x0)**2 + (Y - y0)**2) / (2 * self.width**2))
        psi = psi * np.exp(1j * (kx * X + ky * Y))

        rho = np.abs(psi)**2
        # Phase gradient gives velocity
        phase = np.angle(psi)
        vx = np.gradient(phase, grid.dx, axis=0)
        vy = np.gradient(phase, grid.dy, axis=1)

        return rho, vx, vy


# Registry of initial conditions
IC_REGISTRY = {
    "vortex_dipole": VortexDipoleIC,
    "bright_soliton": BrightSolitonIC,
    "gaussian_wavepacket": GaussianWavepacketIC,
}


# ============================================================
# Solver Strategies
# ============================================================

class SolverStrategy(ABC):
    """Abstract solver strategy."""

    @abstractmethod
    def step(self, state: Any) -> Any:
        pass

    @abstractmethod
    def get_initial_state(self, rho: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> Any:
        pass


class Euler2FluidSolver(SolverStrategy):
    """Euler 2-fluid solver (from hidrosolver)."""

    def __init__(self, grid: Grid2D, V_arr: np.ndarray, physics: PhysicsConfig, dt: float):
        self.solver = EulerSuperfluid2DSolver(
            grid, V_arr,
            g=physics.g, dt=dt,
            quantum=physics.quantum,
            rho_vac=physics.rho_vac,
            rho_min=physics.rho_min
        )
        self.grid = grid
        self.V_arr = V_arr

    def get_initial_state(self, rho: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> tuple:
        m0 = np.clip((rho - self.solver.rho_vac) / self.solver.rho_vac, 0.0, 1.0)
        return (rho, vx * m0, vy * m0)

    def step(self, state: tuple) -> tuple:
        return self.solver.step(*state)


class GPSolver(SolverStrategy):
    """Gross-Pitaevskii solver (split-step Fourier)."""

    def __init__(self, grid: Grid2D, V_arr: np.ndarray, physics: PhysicsConfig, dt: float):
        self.grid = grid
        self.V_arr = V_arr
        self.g = physics.g
        self.dt = dt
        self.Kx, self.Ky = grid.K_x, grid.K_y
        self.K2 = self.Kx**2 + self.Ky**2
        # Kinetic propagator
        self.K_prop = np.exp(-1j * 0.5 * self.K2 * dt)

    def get_initial_state(self, rho: np.ndarray, vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
        # Reconstruct psi from rho and velocity (phase gradient)
        psi = np.sqrt(rho)
        # Integrate velocity to get phase
        phase = np.zeros_like(rho)
        phase[1:, :] = np.cumsum(vx[1:, :] * self.grid.dx, axis=0)
        phase[:, 1:] += np.cumsum(vy[:, 1:] * self.grid.dy, axis=1)
        psi = psi * np.exp(1j * phase)
        return psi

    def step(self, psi: np.ndarray) -> np.ndarray:
        # Split-step: V/2 + g|psi|^2/2 -> K -> V/2 + g|psi|^2/2
        # Half nonlinear + potential step
        psi = psi * np.exp(-1j * 0.5 * self.dt * (self.V_arr + self.g * np.abs(psi)**2))
        # Kinetic step
        psi_k = fft2(psi)
        psi_k = psi_k * self.K_prop
        psi = ifft2(psi_k)
        # Half nonlinear + potential step
        psi = psi * np.exp(-1j * 0.5 * self.dt * (self.V_arr + self.g * np.abs(psi)**2))
        return psi


class Euler3DSolver(SolverStrategy):
    """3D Euler solver wrapper for quantum turbulence."""

    def __init__(self, grid: Grid3D, V_arr: np.ndarray, physics: PhysicsConfig, dt: float):
        from src.tools.hidrosolver import EulerSuperfluid3DSolver
        self.solver = EulerSuperfluid3DSolver(
            grid, V_arr,
            g=physics.g, dt=dt,
            quantum=physics.quantum,
            rho_vac=physics.rho_vac,
            rho_min=physics.rho_min
        )
        self.grid = grid
        self.V_arr = V_arr

    def get_initial_state(self, rho: np.ndarray, vx: np.ndarray, vy: np.ndarray, vz: np.ndarray) -> tuple:
        m0 = np.clip((rho - self.solver.rho_vac) / self.solver.rho_vac, 0.0, 1.0)
        return (rho, vx * m0, vy * m0, vz * m0)

    def step(self, state: tuple) -> tuple:
        return self.solver.step(*state)


# ============================================================
# Main Simulator Class
# ============================================================

class SuperfluidSimulator:
    """
    Unified superfluid simulator.

    Usage:
        config = SimConfig(model="vortex_dipole", ...)
        sim = SuperfluidSimulator(config)
        sim.run()
    """

    def __init__(self, config: SimConfig):
        self.config = config
        self.grid = config.grid.make_grid()
        self.X, self.Y = self.grid.X, self.grid.Y
        self.dx, self.dy = self.grid.dx, self.grid.dy
        self.dA = self.dx * self.dy

        # Build potential
        self.V_arr = self._build_potential()

        # Build solver
        self.solver = self._build_solver()

        # Build initial condition
        self.ic_builder = self._build_initial_condition()

        # State
        self.state = None
        self.t_snaps = []
        self.rho_snaps = []
        self.vx_snaps = []
        self.vy_snaps = []
        self.vz_snaps = []  # for 3D
        self.psi_snaps = []  # for GP

        # Diagnostics
        self.Kx, self.Ky = self.grid.K_x, self.grid.K_y
        self._ifft = lambda f: np.real(ifft2(f))
        self._vorticity = lambda ux, uy: self._ifft(1j * self.Kx * fft2(uy)) - self._ifft(1j * self.Ky * fft2(ux))

    def _build_potential(self) -> np.ndarray:
        """Build potential array based on model."""
        is_3d = self.config.grid.dimension == 3

        if self.config.model in ("vortex_dipole", "euler_2fluid"):
            if is_3d:
                V = HarmonicPotential3D(omega_x=self.config.physics.omega,
                                         omega_y=self.config.physics.omega,
                                         omega_z=self.config.physics.omega)
            else:
                V = HarmonicPotential2D(omega_x=self.config.physics.omega,
                                         omega_y=self.config.physics.omega)
        elif self.config.model == "bright_soliton":
            if is_3d:
                V = FreePotential3D()
            else:
                V = FreePotential2D()
        elif self.config.model in ("quantum_turbulence", "kolmogorov_turbulence"):
            V = FreePotential3D() if is_3d else FreePotential2D()
        else:
            V = FreePotential3D() if is_3d else FreePotential2D()

        if is_3d:
            return np.asarray(V.evaluate(self.grid))
        return np.asarray(V.evaluate(self.grid)) * np.ones_like(self.X)

    def _build_solver(self) -> SolverStrategy:
        dt = self.config.time.dt
        physics = self.config.physics
        is_3d = self.config.grid.dimension == 3

        if self.config.model in ("euler_2fluid", "vortex_dipole", "bright_soliton"):
            if is_3d:
                raise ValueError(f"Model {self.config.model} only supports 2D grids")
            return Euler2FluidSolver(self.grid, self.V_arr, physics, dt)
        elif self.config.model == "gp":
            physics.quantum = True  # GP requires quantum pressure
            if is_3d:
                raise ValueError("GP solver only supports 2D grids currently")
            return GPSolver(self.grid, self.V_arr, physics, dt)
        elif self.config.model in ("quantum_turbulence", "kolmogorov_turbulence"):
            if not is_3d:
                raise ValueError("Quantum turbulence requires 3D grid!")
            return Euler3DSolver(self.grid, self.V_arr, physics, dt)
        else:
            raise ValueError(f"Unknown model: {self.config.model}")

    def _build_initial_condition(self) -> InitialCondition:
        if self.config.model == "vortex_dipole":
            return VortexDipoleIC()
        elif self.config.model == "bright_soliton":
            return BrightSolitonIC()
        elif self.config.model == "gp":
            return GaussianWavepacketIC()
        elif self.config.model in ("quantum_turbulence", "kolmogorov_turbulence"):
            return QTInitialCondition(
                n_rings=self.config.physics.qt_n_rings,
                min_radius=self.config.physics.qt_min_radius,
                max_radius=self.config.physics.qt_max_radius,
                background_density=self.config.physics.qt_background_density,
                core_radius=self.config.physics.qt_core_radius,
                seed=42
            )
        elif self.config.model == "kolmogorov_turbulence":
            return KolmogorovQTIC(
                n_modes=self.config.physics.qt_n_modes,
                k_min=self.config.physics.qt_k_min,
                k_max=self.config.physics.qt_k_max,
                background_density=self.config.physics.qt_background_density,
                core_radius=self.config.physics.qt_core_radius,
                seed=42
            )
        else:
            return VortexDipoleIC()

    def _setup_initial_state(self):
        """Build and set initial state."""
        is_3d = self.config.grid.dimension == 3
        is_qt = self.config.model in ("quantum_turbulence", "kolmogorov_turbulence")

        if is_qt and is_3d:
            # 3D QT returns (rho, vx, vy, vz)
            rho, vx, vy, vz = self.ic_builder.build(self.grid, self.config.physics)
            self.state = self.solver.get_initial_state(rho, vx, vy, vz)
        else:
            # 2D models return (rho, vx, vy)
            rho, vx, vy = self.ic_builder.build(self.grid, self.config.physics)
            self.state = self.solver.get_initial_state(rho, vx, vy)

        # Save initial snapshot
        self.t_snaps.append(0.0)
        if isinstance(self.state, tuple):
            if len(self.state) == 4:  # 3D Euler (rho, vx, vy, vz)
                self.rho_snaps.append(self.state[0].astype(np.float32))
                self.vx_snaps.append(self.state[1].astype(np.float32))
                self.vy_snaps.append(self.state[2].astype(np.float32))
                self.vz_snaps = [self.state[3].astype(np.float32)]
            else:  # 2D Euler (rho, vx, vy)
                self.rho_snaps.append(self.state[0].astype(np.float32))
                self.vx_snaps.append(self.state[1].astype(np.float32))
                self.vy_snaps.append(self.state[2].astype(np.float32))
        else:  # GP - psi
            self.psi_snaps.append(self.state.astype(np.complex64))
            self.rho_snaps.append((np.abs(self.state)**2).astype(np.float32))
            # Compute velocity from phase
            phase = np.angle(self.state)
            vx = np.gradient(phase, self.dx, axis=0)
            vy = np.gradient(phase, self.dy, axis=1)
            self.vx_snaps.append(vx.astype(np.float32))
            self.vy_snaps.append(vy.astype(np.float32))

    def _energy(self, rho, vx, vy) -> float:
        e = 0.5 * rho * (vx**2 + vy**2) + 0.5 * self.config.physics.g * (rho**2) + self.V_arr * rho
        return float(e.sum() * self.dA)

    def _energy_3d(self, rho, vx, vy, vz) -> float:
        e = 0.5 * rho * (vx**2 + vy**2 + vz**2) + 0.5 * self.config.physics.g * (rho**2) + self.V_arr * rho
        return float(e.sum() * self.grid.dV)

    def _diagnostics(self, it: int, t: float):
        """Print diagnostics."""
        is_3d = self.config.grid.dimension == 3
        is_qt = self.config.model in ("quantum_turbulence", "kolmogorov_turbulence")

        if isinstance(self.state, tuple):
            if is_3d and len(self.state) == 4:
                rho, vx, vy, vz = self.state
            else:
                rho, vx, vy = self.state
        else:
            rho = np.abs(self.state)**2
            phase = np.angle(self.state)
            vx = np.gradient(phase, self.dx, axis=0)
            vy = np.gradient(phase, self.dy, axis=1)

        if is_3d:
            N = float(rho.sum() * self.grid.dV)
            dV = self.grid.dV
        else:
            N = float(rho.sum() * self.dA)
            dV = self.dA

        E = self._energy_3d(rho, vx, vy, vz if is_3d else None) if is_3d else self._energy(rho, vx, vy)

        if is_qt and is_3d:
            from src.tools.quantum_turbulence import compute_qt_diagnostics
            diag = compute_qt_diagnostics(t, rho, vx, vy, vz, self.grid)
            print(f"t={t:6.2f}  N={N:.3f}  E={E:.4f}  L/V={diag.vortex_line_density:.4f}  H={diag.helicity:.3f}")
        elif is_3d:
            # 3D enstrophy-like diagnostic
            w_max = 0.0
            if hasattr(self, '_N0'):
                print(f"t={t:6.2f}  N/N0={N/self._N0:.6f}  E/E0={E/self._E0:.5f}")
            else:
                self._N0, self._E0 = N, E
                print(f"t={t:6.2f}  N={N:.3f}  E={E:.3f}")
        else:
            w = self._vorticity(vx, vy)
            w_max = float(np.abs(w).max())
            if hasattr(self, '_N0'):
                print(f"t={t:6.2f}  N/N0={N/self._N0:.6f}  E/E0={E/self._E0:.5f}  w_max={w_max:.3f}")
            else:
                self._N0, self._E0 = N, E
                print(f"t={t:6.2f}  N={N:.3f}  E={E:.3f}  w_max={w_max:.3f}")

    def run(self, progress_callback: Optional[Callable[[int, float], None]] = None):
        """Run the simulation."""
        self._setup_initial_state()

        time_cfg = self.config.time
        num_steps = time_cfg.num_steps
        stride = max(1, num_steps // 300) if time_cfg.stride_snap <= 0 else time_cfg.stride_snap

        is_3d = self.config.grid.dimension == 3
        is_qt = self.config.model in ("quantum_turbulence", "kolmogorov_turbulence")

        t0 = time.time()

        for it in range(1, num_steps + 1):
            # Step
            self.state = self.solver.step(self.state)

            # Snapshot
            if it % stride == 0:
                t = it * time_cfg.dt
                self.t_snaps.append(t)

                if isinstance(self.state, tuple):  # Euler (2D or 3D)
                    if is_3d and len(self.state) == 4:  # 3D (rho, vx, vy, vz)
                        self.rho_snaps.append(self.state[0].astype(np.float32))
                        self.vx_snaps.append(self.state[1].astype(np.float32))
                        self.vy_snaps.append(self.state[2].astype(np.float32))
                        self.vz_snaps.append(self.state[3].astype(np.float32))
                    else:  # 2D (rho, vx, vy)
                        self.rho_snaps.append(self.state[0].astype(np.float32))
                        self.vx_snaps.append(self.state[1].astype(np.float32))
                        self.vy_snaps.append(self.state[2].astype(np.float32))
                else:  # GP
                    self.psi_snaps.append(self.state.astype(np.complex64))
                    self.rho_snaps.append((np.abs(self.state)**2).astype(np.float32))
                    phase = np.angle(self.state)
                    if is_3d:
                        vx = np.gradient(phase, self.grid.dx, axis=0)
                        vy = np.gradient(phase, self.grid.dy, axis=1)
                        vz = np.gradient(phase, self.grid.dz, axis=2)
                        self.vx_snaps.append(vx.astype(np.float32))
                        self.vy_snaps.append(vy.astype(np.float32))
                        self.vz_snaps.append(vz.astype(np.float32))
                    else:
                        vx = np.gradient(phase, self.dx, axis=0)
                        vy = np.gradient(phase, self.dy, axis=1)
                        self.vx_snaps.append(vx.astype(np.float32))
                        self.vy_snaps.append(vy.astype(np.float32))

            # Console output
            if it % time_cfg.n_out == 0 and (it // time_cfg.n_out) % 5 == 0:
                self._diagnostics(it, it * time_cfg.dt)

            if progress_callback:
                progress_callback(it, it * time_cfg.dt)

        print(f"Tiempo de calculo: {time.time() - t0:.1f} s")
        self.save()

    def save(self):
        """Save results to NPZ."""
        out_cfg = self.config.output
        os.makedirs(out_cfg.base_dir, exist_ok=True)
        out_path = os.path.join(out_cfg.base_dir, out_cfg.filename)

        is_3d = self.config.grid.dimension == 3

        if is_3d:
            save_dict = {
                "x": self.grid.X, "y": self.grid.Y, "z": self.grid.Z,
                "Lx": self.config.grid.Lx, "Ly": self.config.grid.Ly, "Lz": self.config.grid.Lz,
                "Nx": self.config.grid.Nx, "Ny": self.config.grid.Ny, "Nz": self.config.grid.Nz,
                "dx": self.grid.dx, "dy": self.grid.dy, "dz": self.grid.dz,
                "t_snaps": np.array(self.t_snaps),
                "rho_snaps": np.array(self.rho_snaps),
                "vx_snaps": np.array(self.vx_snaps),
                "vy_snaps": np.array(self.vy_snaps),
                "vz_snaps": np.array(self.vz_snaps),
                "dt": self.config.time.dt, "T": self.config.time.T,
                "g": self.config.physics.g,
                "model": self.config.model,
            }
        else:
            save_dict = {
                "x": self.X, "y": self.Y,
                "Lx": self.config.grid.Lx, "Ly": self.config.grid.Ly,
                "Nx": self.config.grid.Nx, "Ny": self.config.grid.Ny,
                "t_snaps": np.array(self.t_snaps),
                "rho_snaps": np.array(self.rho_snaps),
                "vx_snaps": np.array(self.vx_snaps),
                "vy_snaps": np.array(self.vy_snaps),
                "dt": self.config.time.dt, "T": self.config.time.T,
                "g": self.config.physics.g,
                "model": self.config.model,
            }

        # Add model-specific params
        phys = self.config.physics
        if self.config.model == "vortex_dipole":
            save_dict.update({
                "n": phys.n, "mu": phys.mu, "xi": phys.xi,
                "d": phys.d, "a_core": phys.a_core, "a1": phys.a1, "a2": phys.a2,
                "kappa": phys.kappa, "omega": phys.omega,
            })
        elif self.config.model == "bright_soliton":
            save_dict.update({
                "rho_fondo": phys.rho_fondo, "amp_pico": phys.amp_pico,
                "ancho_x": 1.0 / np.sqrt(abs(phys.g) * phys.amp_pico),
                "x0": phys.x0, "y0": phys.y0, "v0x": phys.v0x, "v0y": phys.v0y,
            })

        if self.config.output.compress:
            np.savez_compressed(out_path, **save_dict)
        else:
            np.savez(out_path, **save_dict)

        print(f"Guardado en: {out_path}")


# ============================================================
# Convenience Factory Functions
# ============================================================

def make_vortex_dipole_sim(
    Nx: int = 256, Ny: int = 256,
    Lx: float = 40.0, Ly: float = 40.0,
    dt: float = 0.025, T: float = 50.0,
    g: float = 1.0, n: float = 1.0,
    d: float = 8.0, a_core: float = 1.5,
    omega: float = 0.1,
    output_file: str = "dipole_hidro2d.npz"
) -> SuperfluidSimulator:
    """Create a vortex dipole simulation (Euler 2-fluid)."""
    config = SimConfig(
        grid=GridConfig(Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly),
        time=TimeConfig(dt=dt, T=T),
        physics=PhysicsConfig(g=g, n=n, d=d, a_core=a_core, omega=omega),
        output=OutputConfig(filename=output_file),
        model="vortex_dipole"
    )
    return SuperfluidSimulator(config)


def make_bright_soliton_sim(
    Nx: int = 128, Ny: int = 16,
    Lx: float = 40.0, Ly: float = 5.0,
    dt: float = 0.0025, T: float = 50.0,
    g: float = -1.0,
    rho_fondo: float = 1e-3, amp_pico: float = 0.8,
    x0: float = -8.0, v0x: float = 0.4,
    output_file: str = "bright_soliton.npz"
) -> SuperfluidSimulator:
    """Create a bright soliton simulation (quasi-1D).

    Note: dt=0.0025 (half of original) for stability with g<0.
    """
    config = SimConfig(
        grid=GridConfig(Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly),
        time=TimeConfig(dt=dt, T=T),
        physics=PhysicsConfig(
            g=g, rho_fondo=rho_fondo, amp_pico=amp_pico,
            x0=x0, v0x=v0x, quantum=True, rho_vac=1e-4, rho_min=1e-8
        ),
        output=OutputConfig(filename=output_file),
        model="bright_soliton"
    )
    return SuperfluidSimulator(config)


def make_gp_sim(
    Nx: int = 256, Ny: int = 256,
    Lx: float = 40.0, Ly: float = 40.0,
    dt: float = 0.005, T: float = 10.0,
    g: float = 1.0,
    initial_amplitude: float = 1.0,
    initial_width: float = 1.0,
    output_file: str = "gp_simulation.npz"
) -> SuperfluidSimulator:
    """Create a Gross-Pitaevskii simulation."""
    config = SimConfig(
        grid=GridConfig(Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly),
        time=TimeConfig(dt=dt, T=T),
        physics=PhysicsConfig(g=g, quantum=True),
        output=OutputConfig(filename=output_file),
        model="gp"
    )
    # Override IC builder
    sim = SuperfluidSimulator(config)
    sim.ic_builder = GaussianWavepacketIC(
        amplitude=initial_amplitude, width=initial_width
    )
    return sim


def make_quantum_turbulence_sim(
    Nx: int = 32, Ny: int = 32, Nz: int = 32,
    Lx: float = 16.0, Ly: float = 16.0, Lz: float = 16.0,
    dt: float = 0.01, T: float = 1.0,
    g: float = 1.0,
    n_rings: int = 30,
    min_radius: float = 2.0, max_radius: float = 8.0,
    background_density: float = 1.0,
    core_radius: float = 0.3,
    output_file: str = "quantum_turbulence.npz",
    quantum_pressure: bool = True
) -> SuperfluidSimulator:
    """Create a quantum turbulence simulation (3D Euler with vortex tangle)."""
    config = SimConfig(
        grid=GridConfig(Nx=Nx, Ny=Ny, Nz=Nz, Lx=Lx, Ly=Ly, Lz=Lz, dimension=3),
        time=TimeConfig(dt=dt, T=T),
        physics=PhysicsConfig(
            g=g, quantum=quantum_pressure,
            qt_n_rings=n_rings,
            qt_min_radius=min_radius,
            qt_max_radius=max_radius,
            qt_background_density=background_density,
            qt_core_radius=core_radius
        ),
        output=OutputConfig(filename=output_file),
        model="quantum_turbulence"
    )
    return SuperfluidSimulator(config)


def make_kolmogorov_turbulence_sim(
    Nx: int = 32, Ny: int = 32, Nz: int = 32,
    Lx: float = 16.0, Ly: float = 16.0, Lz: float = 16.0,
    dt: float = 0.01, T: float = 1.0,
    g: float = 1.0,
    n_modes: int = 50,
    k_min: float = 2.0, k_max: float = 20.0,
    background_density: float = 1.0,
    core_radius: float = 0.3,
    output_file: str = "kolmogorov_turbulence.npz",
    quantum_pressure: bool = True
) -> SuperfluidSimulator:
    """Create a quantum turbulence simulation with Kolmogorov energy spectrum."""
    config = SimConfig(
        grid=GridConfig(Nx=Nx, Ny=Ny, Nz=Nz, Lx=Lx, Ly=Ly, Lz=Lz, dimension=3),
        time=TimeConfig(dt=dt, T=T),
        physics=PhysicsConfig(
            g=g, quantum=quantum_pressure,
            qt_n_modes=n_modes,
            qt_k_min=k_min,
            qt_k_max=k_max,
            qt_background_density=background_density,
            qt_core_radius=core_radius
        ),
        output=OutputConfig(filename=output_file),
        model="kolmogorov_turbulence"
    )
    return SuperfluidSimulator(config)


# ============================================================
# CLI Entry Point
# ============================================================

def main():
    """CLI: python -m simulator vortex_dipole|bright_soliton|gp|quantum_turbulence|kolmogorov_turbulence [args]"""
    if len(sys.argv) < 2:
        print("Usage: python simulator.py <vortex_dipole|bright_soliton|gp|quantum_turbulence|kolmogorov_turbulence> [T]")
        print("Example: python simulator.py vortex_dipole 50.0")
        print("Example: python simulator.py quantum_turbulence 1.0")
        return

    model = sys.argv[1]
    T = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0

    if model == "vortex_dipole":
        sim = make_vortex_dipole_sim(T=T)
    elif model == "bright_soliton":
        sim = make_bright_soliton_sim(T=T)
    elif model == "gp":
        sim = make_gp_sim(T=T)
    elif model == "quantum_turbulence":
        sim = make_quantum_turbulence_sim(T=T)
    elif model == "kolmogorov_turbulence":
        sim = make_kolmogorov_turbulence_sim(T=T)
    else:
        print(f"Unknown model: {model}")
        return

    sim.run()


if __name__ == "__main__":
    main()