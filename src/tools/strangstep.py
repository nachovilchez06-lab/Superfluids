import numpy as np
import pyfftw
import  pyfftw.interfaces.numpy_fft as fftw
from .wavefunction import WaveFunction1D, WaveFunction2D, WaveFunction3D

class StrangStep1DSolver:

    def __init__(self, grid, potential, dt: float, g=0.0, mu=0.0, hbar: float = 1.0, m: float = 1.0,dealias: bool = False,workers:int=1):
        self.grid = grid
        self.potential = potential
        self.g=g 
        self.mu=mu
        self.dt = dt
        self.hbar = hbar
        self.m = m
        self.dealias = dealias
        self.workers = workers
        self.V = self.potential.evaluate(self.grid)
        self.T_k = self.hbar ** 2 * self.grid.k ** 2 / (2.0 * self.m)
        self.U_V = None
        self.U_T = None
        self.dealias_mask = None

        self.update_operators()

    def update_operators(self):
        #Kinetic propagator in momentum space
        self.U_T = np.exp(-1j * self.T_k * self.dt / self.hbar)
        # Reiniciar mascara
        self.dealias_mask = None
        # Caso lineal
        if self.g == 0.0:
            self.U_V = np.exp(-1j * self.V * self.dt / (2.0 * self.hbar))
        else:
            self.U_V = None
        # Optional dealiasing mask for the kinetic propagator
        if self.dealias and self.g!= 0.0:
            self.dealias_mask=(
                np.abs(self.grid.k) <= (2.0 / 3.0) * np.max(np.abs(self.grid.k))
            )
    def effective_potential(self, psi):
        """Compute the effective potential including the nonlinear term."""
        density=np.abs(psi)**2
        if self.dealias and self.g != 0.0:
            density_k=fftw.fft(density,workers=self.workers)
            density_k*=self.dealias_mask
            
            density=fftw.ifft(density_k,workers=self.workers).real
        return self.V + self.g * density - self.mu
    def step(self, wavefunction: WaveFunction1D) -> WaveFunction1D:
        psi = wavefunction.psi.copy()

        # First half-step: potential + nonlinearity
        V_eff = self.effective_potential(psi)

        self.U_V = np.exp(
            -1j * V_eff * self.dt / (2.0 * self.hbar)
        )

        psi *= self.U_V

        # Full kinetic step
        psi_k = fftw.fft(
            psi, workers=self.workers
        )

        psi_k *= self.U_T

        psi = fftw.ifft(
            psi_k, workers=self.workers
        )

        # Second half-step: updated nonlinearity
        V_eff = self.effective_potential(psi)

        self.U_V = np.exp(
            -1j * V_eff * self.dt / (2.0 * self.hbar)
        )

        psi *= self.U_V
        return WaveFunction1D(self.grid, psi)

class StrangStep2DSolver:
    """
    2D Strang Split-Step Fourier Method (SSFM) solver for the time-dependent
    Schrödinger equation on a 2D spatial grid.

    The symmetric splitting operator is applied as:
        ψ(t+dt) = U_V · FFT2⁻¹[ U_T · FFT2[ U_V · ψ(t) ] ]

    where U_V = exp(-i·V·dt/(2ℏ)) and U_T = exp(-i·T_k·dt/ℏ).
    """

    def __init__(self, grid, potential, dt: float, hbar: float = 1.0, m: float = 1.0,g=0.0,mu=0.0,dealias: bool = False,workers:int=1):
        self.grid = grid
        self.potential = potential
        self.dt = dt
        self.hbar = hbar
        self.m = m
        self.V = self.potential.evaluate(self.grid)
        self.g=g
        self.mu=mu
        self.dealias = dealias
        self.workers = workers
        self.T_k = self.hbar**2 * (self.grid.K_x**2 + self.grid.K_y**2) / (2.0 * self.m)
        self.U_V = None
        self.U_T = None
        self.dealias_mask = None
        self.update_operators()

    def update_operators(self):
        """Pre-compute the position and momentum space propagators."""
        # Kinetic propagator in momentum space
        self.U_T = np.exp(-1j * self.T_k * self.dt / self.hbar)
        self.dealias_mask = None
        if self.g == 0.0:
            self.U_V = np.exp(-1j * self.V * self.dt / (2.0 * self.hbar))
        else:
            self.U_V = None
        # Mask for dealiasing in momentum space (2/3 rule)
        if self.dealias and self.g != 0.0:
            self.dealias_mask = (
                (np.abs(self.grid.K_x) <= (2.0 / 3.0) * np.max(np.abs(self.grid.K_x))) &
                (np.abs(self.grid.K_y) <= (2.0 / 3.0) * np.max(np.abs(self.grid.K_y)))
            )

    def effective_potential(self, psi):

        density = np.abs(psi)**2

        if self.dealias and self.g != 0.0:

            density_k = fftw.fft2(
                density, workers=self.workers
            )

            density_k *= self.dealias_mask

            density = fftw.ifft2(
                density_k, workers=self.workers
            ).real

        return self.V + self.g * density - self.mu
     
    def step(self, wavefunction: WaveFunction2D) :
        """Advance the wavefunction by one time step using SSFM."""
        psi = wavefunction.psi.copy()
                # First half-step
        V_eff = self.effective_potential(psi)

        self.U_V = np.exp(
            -1j * V_eff * self.dt / (2.0 * self.hbar)
        )

        psi *= self.U_V

        # Full kinetic step
        psi_k = fftw.fft2(
            psi, workers=self.workers
        )

        psi_k *= self.U_T

        psi = fftw.ifft2(
            psi_k, workers=self.workers
        )

        # Second half-step
        V_eff = self.effective_potential(psi)

        self.U_V = np.exp(
            -1j * V_eff * self.dt / (2.0 * self.hbar)
        )

        psi *= self.U_V

        return WaveFunction2D(self.grid, psi)
        
    def norm(self, wavefunction):
        return np.sum(np.abs(wavefunction.psi)**2) * self.grid.dx * self.grid.dy

    # ----------------------------------
    # ENERGY
    # ----------------------------------
    def energy(self, wavefunction):
        psi = wavefunction.psi
        psi_k = fftw.fft2(psi, workers=self.workers)

        kinetic = np.sum(self.T_k * np.abs(psi_k)**2) / psi.size
        potential = np.sum(self.V * np.abs(psi)**2)
        interaction = 0.5 * self.g * np.sum(np.abs(psi)**4)
        return kinetic + potential + interaction
class StrangStep3DSolver:
    """
    3D Split-Step Fourier Method (SSFM) solver for the time-dependent
    Schrödinger equation on a 3D spatial grid.

    The symmetric Lie-Trotter-Suzuki splitting is applied as:
        ψ(t+dt) = U_V/2 · IFFT3[ U_T · FFT3[ U_V/2 · ψ(t) ] ]

    where U_V = exp(-i·V·dt/(2ℏ)) and U_T = exp(-i·T_k·dt/ℏ),
    with T_k = ℏ²(K_x² + K_y² + K_z²) / (2m).

    This scheme is 2nd-order accurate in time (global error O(dt²)) and
    exactly unitary when no absorbing boundary is applied.

    Parameters
    ----------
    grid : Grid3D
        The 3D spatial grid.
    potential : Potential
        The potential energy operator V(x, y, z).
    dt : float
        Time step.
    hbar : float, default 1.0
        Reduced Planck constant (natural units).
    m : float, default 1.0
        Particle mass (natural units).
    workers : int, default 1
        Number of CPU threads for scipy FFT. -1 uses all available cores.
    """

    def __init__(self, grid, potential, dt: float, hbar: float = 1.0,
                 m: float = 1.0, workers: int = 1,g=0.0,mu=0.0,dealias: bool = False):
        self.grid = grid
        self.potential = potential
        self.dt = dt
        self.hbar = hbar
        self.m = m
        self.workers = workers
        self.g=g
        self.mu=mu
        self.dealias=dealias
        self.V = self.potential.evaluate(self.grid)
        self.T_k = (self.hbar ** 2 *
                    (self.grid.K_x ** 2 + self.grid.K_y ** 2 + self.grid.K_z ** 2) /
                    (2.0 * self.m))
        self.U_V = None
        self.U_T = None
        self.dealias_mask = None
        self.update_operators()

    def update_operators(self):
        """Pre-compute the position-space and momentum-space propagators."""
        # Position-space propagator
        # Kinetic propagator
        self.U_T = np.exp(
            -1j * self.T_k * self.dt / self.hbar
        )
        self.dealias_mask = None
        if self.g == 0.0:
            self.U_V = np.exp(
                -1j * self.V * self.dt / (2.0 * self.hbar)
            )
        else:
            self.U_V = None
        # Optional dealiasing mask
        if self.dealias and self.g != 0.0:

            mask_x = (
                np.abs(self.grid.K_x)
                <= (2.0 / 3.0) *
                np.max(np.abs(self.grid.K_x))
            )

            mask_y = (
                np.abs(self.grid.K_y)
                <= (2.0 / 3.0) *
                np.max(np.abs(self.grid.K_y))
            )

            mask_z = (
                np.abs(self.grid.K_z)
                <= (2.0 / 3.0) *
                np.max(np.abs(self.grid.K_z))
            )

            self.dealias_mask = mask_x & mask_y & mask_z

    def effective_potential(self, psi):

        density = np.abs(psi)**2

        if self.dealias and self.g != 0.0:

            density_k = fftw.fftn(
                density, workers=self.workers
            )

            density_k *= self.dealias_mask

            density = fftw.ifftn(
                density_k, workers=self.workers
            ).real

        return self.V + self.g * density - self.mu

    def step(self, wavefunction: WaveFunction3D):

        psi = wavefunction.psi.copy()

        # First half-step
        V_eff = self.effective_potential(psi)

        self.U_V = np.exp(
            -1j * V_eff * self.dt / (2.0 * self.hbar)
        )

        psi *= self.U_V

        # Full kinetic step
        psi_k = fftw.fftn(
            psi, workers=self.workers
        )

        psi_k *= self.U_T

        psi = fftw.ifftn(
            psi_k, workers=self.workers
        )

        # Second half-step
        V_eff = self.effective_potential(psi)

        self.U_V = np.exp(
            -1j * V_eff * self.dt / (2.0 * self.hbar)
        )

        psi *= self.U_V

        return WaveFunction3D(self.grid, psi)
    

