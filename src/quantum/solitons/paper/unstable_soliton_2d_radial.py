# Soliton inestable en 2D con pozo circular (split-step) y guardado de datos
import os
import sys
import numpy as np
import pyfftw
from src.tools.splistepsfourier import SplitStep2DSolver
from src.tools.grids import Grid2D
from src.tools.wavefunction import WaveFunction2D
from src.tools.potentials import FreePotential2D
from .stationarysoliton_1 import soliton

pyfftw.config.NUM_THREADS = 8
pyfftw.interfaces.cache.enable()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # ===========================================================
    # 1. MALLA Y PARÁMETROS DE LA SIMULACIÓN
    # ===========================================================
    Nx, Ny = 512, 512
    Lx, Ly = 60.0, 60.0
    grid = Grid2D(Nx, -Lx / 2, Lx / 2, Ny, -Ly / 2, Ly / 2)
    r = np.sqrt(grid.X**2 + grid.Y**2)
    R = 2.0
    rho = 0.55
    dt = 5e-3
    T_final = 100.0
    num_steps = int(T_final / dt)             # 20000 pasos
    skip_frames = 400                         # un frame cada 400 pasos
    num_frames = num_steps // skip_frames + 1 # 51 frames (incluye t = 0)

    # Dealiasing (regla 2/3)
    Kx_max = np.max(np.abs(grid.K_x))
    Ky_max = np.max(np.abs(grid.K_y))
    mask = (np.abs(grid.K_x) <= (2 / 3) * Kx_max) & (np.abs(grid.K_y) <= (2 / 3) * Ky_max)

    # No linealidad (región anular, con borde suavizado)
    def nolinealidad(r, rho):
        g = np.clip((R - r) / grid.dx + 0.5, 0, 1)
        if rho > 0:
            g = g - np.clip((rho - r) / grid.dx + 0.5, 0, 1)
        return g

    g = nolinealidad(r, rho)

    # ===========================================================
    # 2. CONDICIÓN INICIAL
    # ===========================================================
    mu = -0.0179
    eps = 0.08

    r1d, phi1d, N, phi0 = soliton(mu, rho)
    psi = np.interp(r, r1d, phi1d, right=0.0)
    psi = psi.astype(complex) * (1 + eps)
    wf_current = WaveFunction2D(grid, psi)

    norma_inicial = np.sqrt(np.sum(np.abs(phi0) ** 2) * grid.dx * grid.dy)
    print(f"Norma inicial calculada en el dominio: {norma_inicial:.6f}")

    # ===========================================================
    # 3. POTENCIAL Y SOLVER
    # ===========================================================
    potential = FreePotential2D()
    solver = SplitStep2DSolver(grid, potential, dt, hbar=1.0, m=1.0)

    # ===========================================================
    # 4. EVOLUCIÓN TEMPORAL
    # ===========================================================
    print("Calculando evolución temporal...")

    # Array preasignado: solo guardamos num_frames, no todos los pasos
    psi_array = np.empty((num_frames, Ny, Nx), dtype=np.complex128)
    times = np.zeros(num_frames)

    psi_array[0] = wf_current.psi
    times[0] = 0.0
    save_idx = 1

    for step in range(1, num_steps + 1):
        wf_current = solver.step(wf_current)

        if step % skip_frames == 0:
            psi_array[save_idx] = wf_current.psi
            times[save_idx] = step * dt
            save_idx += 1

    print(f"Simulación terminada. Frames guardados: {save_idx} de {num_frames}")
    print(f"Norma final: {wf_current.norm():.6f}")

    # ===========================================================
    # 5. GUARDADO DE DATOS
    # ===========================================================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(BASE_DIR, "Simulation data")
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "unstablesoliton1.npz")

    print(f"Guardando datos en '{file_path}'...")
    np.savez_compressed(
        file_path,
        psi=psi_array,                 # forma (num_frames, Ny, Nx), complex128
        times=times,
        X=grid.X,
        Y=grid.Y,
        Lx=Lx,
        Ly=Ly,
        dt=dt,
    )
    print(f"¡Datos guardados con éxito en '{file_path}'!")


if __name__ == "__main__":
    main()