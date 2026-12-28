import numpy as np
import pyfftw.interfaces.numpy_fft as fftw


class LandauHydrodynamic2DSolver:
    """
    Solver pseudoespectral RK4 para el modelo hidrodinámico de Landau (T=0):
        dt(rho) = -div(rho * vs)
        dt(vs)  = -grad(mu(rho) + 0.5 * |vs|^2)
    """

    def __init__(self, grid, dt: float, g: float = 1.0, workers: int = 1, dealias: bool = True):
        self.grid = grid
        self.dt = dt
        self.g = g
        self.workers = workers
        self.dealias = dealias

        if self.dealias:
            kx_max = np.max(np.abs(self.grid.k_x))
            ky_max = np.max(np.abs(self.grid.k_y))
            self.dealias_mask = (
                (np.abs(self.grid.K_x) <= (2.0 / 3.0) * kx_max) &
                (np.abs(self.grid.K_y) <= (2.0 / 3.0) * ky_max)
            )
        else:
            self.dealias_mask = np.ones(self.grid.shape, dtype=bool)

    def grad(self, campo: np.ndarray) -> np.ndarray:
        """Gradiente espectral exacto [d/dx, d/dy] usando pyFFTW."""
        f_hat = fftw.fft2(campo, workers=self.workers) * self.dealias_mask
        gx = fftw.ifft2(1j * self.grid.K_x * f_hat, workers=self.workers).real
        gy = fftw.ifft2(1j * self.grid.K_y * f_hat, workers=self.workers).real
        return np.stack([gx, gy], axis=0)

    def div(self, campo_vec: np.ndarray) -> np.ndarray:
        """Divergencia espectral exacta d(Fx)/dx + d(Fy)/dy usando pyFFTW."""
        fx_hat = fftw.fft2(campo_vec[0], workers=self.workers) * self.dealias_mask
        fy_hat = fftw.fft2(campo_vec[1], workers=self.workers) * self.dealias_mask
        return fftw.ifft2(1j * self.grid.K_x * fx_hat + 1j * self.grid.K_y * fy_hat, workers=self.workers).real

    def rhs(self, rho: np.ndarray, vs: np.ndarray):
        """Calcula [drho/dt, dvs/dt]."""
        drho_dt = -self.div(rho * vs)
        mu = self.g * rho
        dvs_dt = -self.grad(mu + 0.5 * (vs[0]**2 + vs[1]**2))
        return drho_dt, dvs_dt

    def step(self, rho: np.ndarray, vs: np.ndarray):
        """Avanza un paso temporal self.dt usando RK4."""
        dt = self.dt
        k1_r, k1_v = self.rhs(rho, vs)
        k2_r, k2_v = self.rhs(rho + 0.5 * dt * k1_r, vs + 0.5 * dt * k1_v)
        k3_r, k3_v = self.rhs(rho + 0.5 * dt * k2_r, vs + 0.5 * dt * k2_v)
        k4_r, k4_v = self.rhs(rho + dt * k3_r, vs + dt * k3_v)

        rho_next = rho + (dt / 6.0) * (k1_r + 2.0 * k2_r + 2.0 * k3_r + k4_r)
        vs_next = vs + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        return rho_next, vs_next
