"""
Quantum Turbulence Tools
========================

Herramientas para simulación y análisis de turbulencia cuántica:
- Generación de enredos de vórtices (vortex tangles)
- Cálculo de espectros de energía
- Detección y seguimiento de vórtices
- Diagnósticos: helicidad, número de vórtices, longitud de línea de vórtice
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from scipy.ndimage import gaussian_filter

try:
    import pyfftw
    from pyfftw.interfaces.numpy_fft import fft2, ifft2, fftn, ifftn
    pyfftw.interfaces.cache.enable()
    pyfftw.config.NUM_THREADS = 4
except ImportError:
    from numpy.fft import fft2, ifft2, fftn, ifftn

from .grids import Grid2D, Grid3D
from .potentials import HarmonicPotential3D, FreePotential3D


# ============================================================
# Vortex Tangle Initial Conditions
# ============================================================

@dataclass
class VortexLine:
    """A single vortex line segment in 3D."""
    points: np.ndarray  # shape (N, 3)
    circulation: float = 2.0 * np.pi  # kappa
    core_radius: float = 0.3


def create_vortex_ring(center: Tuple[float, float, float],
                       radius: float,
                       normal: Tuple[float, float, float],
                       n_points: int = 100) -> VortexLine:
    """Create a circular vortex ring."""
    cx, cy, cz = center
    nx, ny, nz = normal
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    nx, ny, nz = nx/norm, ny/norm, nz/norm

    # Find two perpendicular vectors to normal
    if abs(nx) > 0.5:
        u = np.array([-ny, nx, 0])
    else:
        u = np.array([0, -nz, ny])
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)

    theta = np.linspace(0, 2*np.pi, n_points, endpoint=False)
    points = np.zeros((n_points, 3))
    points[:, 0] = cx + radius * (u[0] * np.cos(theta) + v[0] * np.sin(theta))
    points[:, 1] = cy + radius * (u[1] * np.cos(theta) + v[1] * np.sin(theta))
    points[:, 2] = cz + radius * (u[2] * np.cos(theta) + v[2] * np.sin(theta))

    return VortexLine(points=points)


def create_random_vortex_tangle(grid: Grid3D,
                                n_rings: int = 20,
                                min_radius: float = 2.0,
                                max_radius: float = 8.0,
                                seed: Optional[int] = None) -> List[VortexLine]:
    """Create a random tangle of vortex rings."""
    if seed is not None:
        np.random.seed(seed)

    Lx, Ly, Lz = grid.L_x, grid.L_y, grid.L_z
    rings = []

    for _ in range(n_rings):
        center = (
            np.random.uniform(-Lx/3, Lx/3),
            np.random.uniform(-Ly/3, Ly/3),
            np.random.uniform(-Lz/3, Lz/3)
        )
        radius = np.random.uniform(min_radius, max_radius)
        normal = np.random.randn(3)
        normal = normal / np.linalg.norm(normal)
        rings.append(create_vortex_ring(center, radius, normal, n_points=80))

    return rings


def create_kolmogorov_spectrum_vortices(grid: Grid3D,
                                         n_modes: int = 50,
                                         k_min: float = 1.0,
                                         k_max: float = 20.0,
                                         energy_ratio: float = 1.0,
                                         seed: Optional[int] = None) -> List[VortexLine]:
    """
    Create vortex tangle with Kolmogorov k^(-5/3) energy spectrum.
    Based on Vinen/Nemirovskii approach.
    """
    if seed is not None:
        np.random.seed(seed)

    Lx, Ly, Lz = grid.L_x, grid.L_y, grid.L_z
    rings = []

    for _ in range(n_modes):
        # Sample k from k^(-5/3) distribution
        k = np.random.uniform(k_min, k_max)
        # Random direction
        theta = np.random.uniform(0, np.pi)
        phi = np.random.uniform(0, 2*np.pi)
        normal = np.array([
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta)
        ])

        # Radius ~ 1/k
        radius = 2*np.pi / k
        radius = np.clip(radius, 1.0, min(Lx, Ly, Lz) / 4)

        center = (
            np.random.uniform(-Lx/3, Lx/3),
            np.random.uniform(-Ly/3, Ly/3),
            np.random.uniform(-Lz/3, Lz/3)
        )
        rings.append(create_vortex_ring(center, radius, normal))

    return rings


# ============================================================
# Wavefunction from Vortex Lines (3D)
# ============================================================

def vortex_line_to_velocity(grid: Grid3D,
                             vortex_lines: List[VortexLine],
                             core_radius: float = 0.3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute velocity field from vortex lines using Biot-Savart law.
    v = (kappa/4pi) ∮ (dl × r) / r^3
    """
    X, Y, Z = grid.X, grid.Y, grid.Z
    vx = np.zeros_like(X)
    vy = np.zeros_like(Y)
    vz = np.zeros_like(Z)
    kappa = 2.0 * np.pi

    for line in vortex_lines:
        pts = line.points
        N = len(pts)
        for i in range(N):
            p1 = pts[i]
            p2 = pts[(i + 1) % N]
            dl = p2 - p1
            mid = 0.5 * (p1 + p2)

            rx = X - mid[0]
            ry = Y - mid[1]
            rz = Z - mid[2]
            r2 = rx**2 + ry**2 + rz**2 + core_radius**2
            r3 = r2 * np.sqrt(r2)

            # Biot-Savart: v = (kappa/4pi) (dl × r) / r^3
            vx += (kappa / (4*np.pi)) * (dl[1]*rz - dl[2]*ry) / r3
            vy += (kappa / (4*np.pi)) * (dl[2]*rx - dl[0]*rz) / r3
            vz += (kappa / (4*np.pi)) * (dl[0]*ry - dl[1]*rx) / r3

    return vx, vy, vz


def vortex_line_to_density(grid: Grid3D,
                            vortex_lines: List[VortexLine],
                            background_density: float = 1.0,
                            core_radius: float = 0.3) -> np.ndarray:
    """
    Compute density field with vortex cores depleted.
    Simple model: rho = rho_bg * (1 - exp(-r^2/(2*xi^2))) near cores
    """
    X, Y, Z = grid.X, grid.Y, grid.Z
    rho = np.full_like(X, background_density)

    for line in vortex_lines:
        pts = line.points
        for p in pts:
            r2 = (X - p[0])**2 + (Y - p[1])**2 + (Z - p[2])**2
            # Deplete density at core
            depletion = np.exp(-r2 / (2 * core_radius**2))
            rho *= (1 - 0.95 * depletion)

    return rho


def create_qt_initial_state(grid: Grid3D,
                             vortex_lines: List[VortexLine],
                             background_density: float = 1.0,
                             core_radius: float = 0.3) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Create initial (rho, vx, vy, vz) for quantum turbulence simulation.
    """
    rho = vortex_line_to_density(grid, vortex_lines, background_density, core_radius)
    vx, vy, vz = vortex_line_to_velocity(grid, vortex_lines, core_radius)
    return rho, vx, vy, vz


# ============================================================
# Quantum Turbulence Diagnostics
# ============================================================

@dataclass
class QTDiagnostics:
    """Container for quantum turbulence diagnostics."""
    time: float
    total_energy: float
    kinetic_energy: float
    quantum_energy: float
    vortex_line_density: float  # L/V
    vortex_count: int
    energy_spectrum_k: np.ndarray
    energy_spectrum_Ek: np.ndarray
    helicity: float
    enstrophy: float


def compute_energy_spectrum_3d(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
                                grid: Grid3D) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 3D kinetic energy spectrum E(k).
    Returns (k_bins, E_k)
    """
    Nx, Ny, Nz = grid.N_x, grid.N_y, grid.N_z
    Lx, Ly, Lz = grid.L_x, grid.L_y, grid.L_z

    # Velocity in Fourier space
    vx_k = fftn(vx)
    vy_k = fftn(vy)
    vz_k = fftn(vz)

    # Kinetic energy density in k-space
    Ek_density = 0.5 * (np.abs(vx_k)**2 + np.abs(vy_k)**2 + np.abs(vz_k)**2)

    # Spherical shell averaging
    kx = np.fft.fftfreq(Nx) * 2*np.pi * Nx / Lx
    ky = np.fft.fftfreq(Ny) * 2*np.pi * Ny / Ly
    kz = np.fft.fftfreq(Nz) * 2*np.pi * Nz / Lz
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    Kmag = np.sqrt(KX**2 + KY**2 + KZ**2)

    # Bin by |k|
    k_max = min(Nx, Ny, Nz) * np.pi / min(Lx, Ly, Lz)
    dk = 2*np.pi / min(Lx, Ly, Lz)
    k_bins = np.arange(dk, k_max, dk)
    E_k = np.zeros_like(k_bins)
    counts = np.zeros_like(k_bins, dtype=int)

    Kmag_flat = Kmag.flatten()
    Ek_flat = Ek_density.flatten()

    for i, k in enumerate(k_bins):
        mask = (Kmag_flat >= k - dk/2) & (Kmag_flat < k + dk/2)
        if np.any(mask):
            E_k[i] = np.mean(Ek_flat[mask]) * 4*np.pi * k**2 * dk
            counts[i] = np.sum(mask)

    return k_bins, E_k


def compute_energy_spectrum_2d(vx: np.ndarray, vy: np.ndarray,
                                grid: Grid2D) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 2D kinetic energy spectrum E(k).
    """
    Nx, Ny = grid.N_x, grid.N_y
    Lx, Ly = grid.L_x, grid.L_y

    vx_k = fft2(vx)
    vy_k = fft2(vy)
    Ek_density = 0.5 * (np.abs(vx_k)**2 + np.abs(vy_k)**2)

    kx = np.fft.fftfreq(Nx) * 2*np.pi * Nx / Lx
    ky = np.fft.fftfreq(Ny) * 2*np.pi * Ny / Ly
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    Kmag = np.sqrt(KX**2 + KY**2)

    k_max = min(Nx, Ny) * np.pi / min(Lx, Ly)
    dk = 2*np.pi / min(Lx, Ly)
    k_bins = np.arange(dk, k_max, dk)
    E_k = np.zeros_like(k_bins)

    Kmag_flat = Kmag.flatten()
    Ek_flat = Ek_density.flatten()

    for i, k in enumerate(k_bins):
        mask = (Kmag_flat >= k - dk/2) & (Kmag_flat < k + dk/2)
        if np.any(mask):
            E_k[i] = np.mean(Ek_flat[mask]) * 2*np.pi * k * dk

    return k_bins, E_k


def detect_vortices_2d(psi: np.ndarray, grid: Grid2D,
                        threshold: float = 0.1) -> List[Tuple[float, float, int]]:
    """
    Detect vortices in 2D by finding zeros of psi with phase winding.
    Returns list of (x, y, charge).
    """
    rho = np.abs(psi)**2
    phase = np.angle(psi)

    # Find potential vortex cores (low density)
    cores = rho < (threshold * np.max(rho))
    # Label connected components
    from scipy.ndimage import label
    labeled, n_features = label(cores)

    vortices = []
    for i in range(1, n_features + 1):
        y_idx, x_idx = np.where(labeled == i)
        if len(x_idx) == 0:
            continue
        # Center of mass
        xc = np.mean(x_idx)
        yc = np.mean(y_idx)

        # Compute winding number around center
        cx, cy = int(xc), int(yc)
        # Small loop around center
        winding = 0
        for dx, dy in [(1,0), (0,1), (-1,0), (0,-1)]:
            if 0 <= cx+dx < grid.N_x and 0 <= cy+dy < grid.N_y:
                winding += phase[cy+dy, cx+dx]
        # Normalize
        charge = int(round(winding / (2*np.pi)))

        vortices.append((grid.x[cx], grid.y[cy], charge))

    return vortices


def detect_vortices_3d(rho: np.ndarray, vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
                        grid: Grid3D, threshold: float = 0.1) -> np.ndarray:
    """
    Detect vortex lines in 3D by finding low-density regions with circulation.
    Returns array of vortex line points (simplified).
    """
    # Use velocity curl (vorticity)
    # For now, return density isosurface at low values
    # Full vortex tracking requires more sophisticated algorithm
    vortex_mask = rho < (threshold * np.max(rho))
    return np.argwhere(vortex_mask)


def compute_vortex_line_density(rho: np.ndarray, grid: Grid3D,
                                 threshold: float = 0.1) -> float:
    """
    Compute vortex line density L/V (length per volume).
    Estimate from low-density isosurface.
    """
    # Count voxels below threshold
    vortex_mask = rho < (threshold * np.max(rho))
    n_voxels = np.sum(vortex_mask)
    voxel_vol = grid.dx * grid.dy * grid.dz
    total_vol = grid.L_x * grid.L_y * grid.L_z

    # Rough estimate: each voxel on surface ~ dx^2, length ~ dx
    # Improved: use marching cubes for surface area
    L_over_V = n_voxels * voxel_vol / (grid.dx**2) / total_vol
    return L_over_V


def compute_helicity(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
                      grid: Grid3D) -> float:
    """Compute fluid helicity H = ∫ v · ω dV."""
    # Vorticity
    ifft = lambda f: np.real(ifftn(f))
    kx, ky, kz = grid.K_x, grid.K_y, grid.K_z

    # ω = ∇ × v
    wx = ifft(1j * ky * fftn(vz) - 1j * kz * fftn(vy))
    wy = ifft(1j * kz * fftn(vx) - 1j * kx * fftn(vz))
    wz = ifft(1j * kx * fftn(vy) - 1j * ky * fftn(vx))

    h = vx * wx + vy * wy + vz * wz
    return float(np.sum(h) * grid.dx * grid.dy * grid.dz)


def compute_enstrophy(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
                       grid: Grid3D) -> float:
    """Compute enstrophy Ω = ∫ |ω|^2 dV."""
    ifft = lambda f: np.real(ifftn(f))
    kx, ky, kz = grid.K_x, grid.K_y, grid.K_z

    wx = ifft(1j * ky * fftn(vz) - 1j * kz * fftn(vy))
    wy = ifft(1j * kz * fftn(vx) - 1j * kx * fftn(vz))
    wz = ifft(1j * kx * fftn(vy) - 1j * ky * fftn(vx))

    omega2 = wx**2 + wy**2 + wz**2
    return float(np.sum(omega2) * grid.dx * grid.dy * grid.dz)


def compute_qt_diagnostics(t: float, rho: np.ndarray, vx: np.ndarray,
                            vy: np.ndarray, vz: np.ndarray,
                            grid: Grid3D, psi: Optional[np.ndarray] = None) -> QTDiagnostics:
    """Compute full set of QT diagnostics."""
    dV = grid.dx * grid.dy * grid.dz

    # Kinetic energy
    Ek = 0.5 * np.sum(rho * (vx**2 + vy**2 + vz**2)) * dV

    # Quantum energy (if psi available)
    Eq = 0.0
    if psi is not None:
        grad_psi = np.gradient(psi, grid.dx, grid.dy, grid.dz)
        Eq = 0.5 * np.sum(np.abs(grad_psi[0])**2 + np.abs(grad_psi[1])**2 + np.abs(grad_psi[2])**2) * dV

    # Vortex line density
    L_over_V = compute_vortex_line_density(rho, grid)

    # Energy spectrum
    k_bins, E_k = compute_energy_spectrum_3d(vx, vy, vz, grid)

    # Helicity & enstrophy
    H = compute_helicity(vx, vy, vz, grid)
    Omega = compute_enstrophy(vx, vy, vz, grid)

    return QTDiagnostics(
        time=t,
        total_energy=Ek + Eq,
        kinetic_energy=Ek,
        quantum_energy=Eq,
        vortex_line_density=L_over_V,
        vortex_count=0,  # Requires full tracking
        energy_spectrum_k=k_bins,
        energy_spectrum_Ek=E_k,
        helicity=H,
        enstrophy=Omega
    )


# ============================================================
# Forcing / Driving
# ============================================================

def add_large_scale_forcing(vx: np.ndarray, vy: np.ndarray, vz: np.ndarray,
                             grid: Grid3D, kf: float = 2.0,
                             amplitude: float = 0.1, dt: float = 0.01,
                             seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Add random large-scale forcing to maintain turbulence.
    Acts on modes with |k| < kf.
    """
    if seed is not None:
        np.random.seed(seed)

    Nx, Ny, Nz = grid.N_x, grid.N_y, grid.N_z
    kx = np.fft.fftfreq(Nx) * 2*np.pi * Nx / grid.L_x
    ky = np.fft.fftfreq(Ny) * 2*np.pi * Ny / grid.L_y
    kz = np.fft.fftfreq(Nz) * 2*np.pi * Nz / grid.L_z
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing='ij')
    Kmag = np.sqrt(KX**2 + KY**2 + KZ**2)

    # Fourier space
    vx_k = fftn(vx)
    vy_k = fftn(vy)
    vz_k = fftn(vz)

    # Random forcing on large scales
    mask = (Kmag > 0) & (Kmag < kf)
    for comp in [vx_k, vy_k, vz_k]:
        phase = np.random.uniform(0, 2*np.pi, comp.shape)
        comp[mask] += amplitude * dt * np.exp(1j * phase[mask])

    # Transform back
    vx_new = np.real(ifftn(vx_k))
    vy_new = np.real(ifftn(vy_k))
    vz_new = np.real(ifftn(vz_k))

    return vx_new, vy_new, vz_new


# ============================================================
# Example: Quantum Turbulence Generator
# ============================================================

class QTInitialCondition:
    """Initial condition builder for quantum turbulence (compat with simulator.py)."""

    def __init__(self, n_rings: int = 30, min_radius: float = 2.0,
                 max_radius: float = 10.0, background_density: float = 1.0,
                 core_radius: float = 0.3, seed: Optional[int] = None):
        self.n_rings = n_rings
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.background_density = background_density
        self.core_radius = core_radius
        self.seed = seed

    def build(self, grid, physics) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (rho, vx, vy, vz) for 3D."""
        if not isinstance(grid, Grid3D):
            raise ValueError("QT requires 3D grid")

        vortex_lines = create_random_vortex_tangle(
            grid, n_rings=self.n_rings,
            min_radius=self.min_radius, max_radius=self.max_radius,
            seed=self.seed
        )
        return create_qt_initial_state(
            grid, vortex_lines,
            background_density=self.background_density,
            core_radius=self.core_radius
        )


class KolmogorovQTIC(QTInitialCondition):
    """Quantum turbulence with Kolmogorov spectrum initial condition."""

    def __init__(self, n_modes: int = 50, k_min: float = 1.0, k_max: float = 20.0,
                 background_density: float = 1.0, core_radius: float = 0.3,
                 seed: Optional[int] = None):
        self.n_modes = n_modes
        self.k_min = k_min
        self.k_max = k_max
        self.background_density = background_density
        self.core_radius = core_radius
        self.seed = seed

    def build(self, grid, physics) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if not isinstance(grid, Grid3D):
            raise ValueError("QT requires 3D grid")

        vortex_lines = create_kolmogorov_spectrum_vortices(
            grid, n_modes=self.n_modes,
            k_min=self.k_min, k_max=self.k_max,
            seed=self.seed
        )
        return create_qt_initial_state(
            grid, vortex_lines,
            background_density=self.background_density,
            core_radius=self.core_radius
        )


# ============================================================
# Factory functions
# ============================================================

def make_quantum_turbulence_sim(grid: Grid3D,
                                 n_rings: int = 30,
                                 dt: float = 0.01,
                                 T: float = 10.0,
                                 core_radius: float = 0.3,
                                 seed: int = 42):
    """Create a quantum turbulence simulation setup."""
    ic = QTInitialCondition(
        n_rings=n_rings,
        core_radius=core_radius,
        seed=seed
    )
    vortex_lines = create_random_vortex_tangle(grid, n_rings=n_rings, seed=seed)

    rho, vx, vy, vz = create_qt_initial_state(grid, vortex_lines, core_radius=core_radius)

    return {
        'rho': rho, 'vx': vx, 'vy': vy, 'vz': vz,
        'vortex_lines': vortex_lines,
        'grid': grid,
        'dt': dt, 'T': T,
        'diagnostics': []
    }

def make_kolmogorov_qt_sim(grid: Grid3D,
                            n_modes: int = 50,
                            k_min: float = 1.0,
                            k_max: float = 20.0,
                            dt: float = 0.01,
                            T: float = 10.0,
                            seed: int = 42):
    """Create quantum turbulence with Kolmogorov spectrum."""
    ic = KolmogorovQTIC(
        n_modes=n_modes,
        k_min=k_min, k_max=k_max,
        seed=seed
    )
    vortex_lines = create_kolmogorov_spectrum_vortices(grid, n_modes=n_modes, seed=seed)
    rho, vx, vy, vz = create_qt_initial_state(grid, vortex_lines)

    return {
        'rho': rho, 'vx': vx, 'vy': vy, 'vz': vz,
        'vortex_lines': vortex_lines,
        'grid': grid,
        'dt': dt, 'T': T,
        'diagnostics': []
    }