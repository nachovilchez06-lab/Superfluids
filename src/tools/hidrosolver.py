import os
import sys
import time
import numpy as np

try:
    import pyfftw
    from pyfftw.interfaces.numpy_fft import fft2, ifft2, fftn, ifftn
    pyfftw.interfaces.cache.enable()
    pyfftw.config.NUM_THREADS = 4
except ImportError:
    from numpy.fft import fft2, ifft2, fftn, ifftn

from .grids import Grid2D, Grid3D
from .potentials import FreePotential2D, HarmonicPotential2D, FreePotential3D, HarmonicPotential3D


class EulerSuperfluid2DSolver:
    def __init__(self, grid, V_arr, g=1.0, dt=0.025, quantum=False, rho_vac=0.02, rho_min=1e-6):
        self.g, self.dt, self.quantum = g, dt, quantum
        self.rho_vac, self.rho_min = rho_vac, rho_min
        self.Kx, self.Ky = grid.K_x, grid.K_y
        self.K2 = self.Kx**2 + self.Ky**2
        kmax = max(float(np.abs(self.Kx).max()), float(np.abs(self.Ky).max()))
        self.filt = np.exp(-36.0 * (dt / 0.05) * (np.sqrt(self.K2) / kmax) ** 16)
        ax_x = 1 if grid.X[0, 1] != grid.X[0, 0] else 0
        self.dVx = np.gradient(V_arr, grid.dx, axis=ax_x)
        self.dVy = np.gradient(V_arr, grid.dy, axis=1 - ax_x)

    @staticmethod
    def _ifft(f):
        return np.real(ifft2(f))

    def rhs(self, rho, vx, vy):
        ifft = self._ifft
        vxh, vyh = fft2(vx), fft2(vy)
        mu = self.g * rho
        if self.quantum:
            s = np.sqrt(np.maximum(rho, self.rho_vac))
            mu = mu - 0.5 * ifft(-self.K2 * fft2(s)) / s
        muh = fft2(mu)
        Fx, Fy = fft2(rho * vx), fft2(rho * vy)
        drho = ifft(-1j * (self.Kx * Fx + self.Ky * Fy))
        vxx, vxy = ifft(1j * self.Kx * vxh), ifft(1j * self.Ky * vxh)
        vyx, vyy = ifft(1j * self.Kx * vyh), ifft(1j * self.Ky * vyh)
        dvx = -(vx * vxx + vy * vxy) - ifft(1j * self.Kx * muh) - self.dVx
        dvy = -(vx * vyx + vy * vyy) - ifft(1j * self.Ky * muh) - self.dVy
        return drho, dvx, dvy

    def step(self, rho, vx, vy):
        dt, s = self.dt, (rho, vx, vy)
        k1 = self.rhs(*s)
        k2 = self.rhs(*[u + 0.5 * dt * k for u, k in zip(s, k1)])
        k3 = self.rhs(*[u + 0.5 * dt * k for u, k in zip(s, k2)])
        k4 = self.rhs(*[u + dt * k for u, k in zip(s, k3)])
        new = [u + dt / 6.0 * (p + 2.0 * q + 2.0 * r + t) for u, p, q, r, t in zip(s, k1, k2, k3, k4)]
        rho, vx, vy = [self._ifft(self.filt * fft2(u)) for u in new]
        rho = np.maximum(rho, self.rho_min)
        m = np.clip((rho - self.rho_vac) / self.rho_vac, 0.0, 1.0)
        return rho, vx * m, vy * m


# ============================================================
# 3D Euler Solver for Quantum Turbulence
# ============================================================

class EulerSuperfluid3DSolver:
    """3D Euler solver for quantum turbulence / superfluid Navier-Stokes."""

    def __init__(self, grid: Grid3D, V_arr: np.ndarray,
                 g: float = 1.0, dt: float = 0.01,
                 quantum: bool = True, rho_vac: float = 0.02, rho_min: float = 1e-6):
        self.grid = grid
        self.g = g
        self.dt = dt
        self.quantum = quantum
        self.rho_vac = rho_vac
        self.rho_min = rho_min
        self.Kx, self.Ky, self.Kz = grid.K_x, grid.K_y, grid.K_z
        self.K2 = self.Kx**2 + self.Ky**2 + self.Kz**2
        kmax = max(float(np.abs(self.Kx).max()),
                   float(np.abs(self.Ky).max()),
                   float(np.abs(self.Kz).max()))
        self.filt = np.exp(-36.0 * (dt / 0.05) * (np.sqrt(self.K2) / kmax) ** 16)

        # Potential gradients
        self.dVx = np.gradient(V_arr, grid.dx, axis=0)
        self.dVy = np.gradient(V_arr, grid.dy, axis=1)
        self.dVz = np.gradient(V_arr, grid.dz, axis=2)

    @staticmethod
    def _ifft(f):
        return np.real(ifftn(f))

    def rhs(self, rho, vx, vy, vz):
        ifft = self._ifft
        vxh, vyh, vzh = fftn(vx), fftn(vy), fftn(vz)
        mu = self.g * rho
        if self.quantum:
            s = np.sqrt(np.maximum(rho, self.rho_vac))
            mu = mu - 0.5 * ifft(-self.K2 * fftn(s)) / s
        muh = fftn(mu)

        # Continuity: drho/dt = -∇·(rho v)
        Frho_vx = fftn(rho * vx)
        Frho_vy = fftn(rho * vy)
        Frho_vz = fftn(rho * vz)
        drho = ifft(-1j * (self.Kx * Frho_vx + self.Ky * Frho_vy + self.Kz * Frho_vz))

        # Velocity gradients
        vxx = ifft(1j * self.Kx * vxh)
        vxy = ifft(1j * self.Ky * vxh)
        vxz = ifft(1j * self.Kz * vxh)

        vyx = ifft(1j * self.Kx * vyh)
        vyy = ifft(1j * self.Ky * vyh)
        vyz = ifft(1j * self.Kz * vyh)

        vzx = ifft(1j * self.Kx * vzh)
        vzy = ifft(1j * self.Ky * vzh)
        vzz = ifft(1j * self.Kz * vzh)

        # Euler equation: dv/dt = -(v·∇)v - ∇μ - ∇V
        dvx = -(vx * vxx + vy * vxy + vz * vxz) - ifft(1j * self.Kx * muh) - self.dVx
        dvy = -(vx * vyx + vy * vyy + vz * vyz) - ifft(1j * self.Ky * muh) - self.dVy
        dvz = -(vx * vzx + vy * vzy + vz * vzz) - ifft(1j * self.Kz * muh) - self.dVz

        return drho, dvx, dvy, dvz

    def step(self, rho, vx, vy, vz):
        dt, s = self.dt, (rho, vx, vy, vz)
        k1 = self.rhs(*s)
        k2 = self.rhs(*[u + 0.5 * dt * k for u, k in zip(s, k1)])
        k3 = self.rhs(*[u + 0.5 * dt * k for u, k in zip(s, k2)])
        k4 = self.rhs(*[u + dt * k for u, k in zip(s, k3)])
        new = [u + dt / 6.0 * (p + 2.0 * q + 2.0 * r + t)
               for u, p, q, r, t in zip(s, k1, k2, k3, k4)]
        rho, vx, vy, vz = [self._ifft(self.filt * fftn(u)) for u in new]
        rho = np.maximum(rho, self.rho_min)
        m = np.clip((rho - self.rho_vac) / self.rho_vac, 0.0, 1.0)
        return rho, vx * m, vy * m, vz * m