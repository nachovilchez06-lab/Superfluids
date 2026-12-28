# Visualización de la simulación del solitón con delta en anillo
import os
import sys
import numpy as np
from src.tools.grids import Grid2D
from src.tools.wavefunction import WaveFunction2D
from src.tools.potentials import FreePotential2D
from src.tools.animation2d import WavePacketAnimator


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)


def cargar_y_animar():
    ruta = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "solitons", "paper", "delta_soliton.npz")

    print(f"Cargando datos desde '{ruta}'...")
    data = np.load(ruta)

    psi_array = data["psi"]        # (n_frames, Nx, Ny), complex64
    times = data["times"]
    Lx = float(data["Lx"])
    Ly = float(data["Ly"])
    mu = float(data["mu"])
    eps = float(data["eps"])
    R = float(data["R"])

    Nx, Ny = psi_array.shape[1], psi_array.shape[2]
    print(f"psi: {psi_array.shape}, dtype={psi_array.dtype}, frames={len(times)}, t_max={times[-1]:.2f}")

    # Reconstruir la malla y el potencial
    grid = Grid2D(Nx, -Lx/2, Lx/2, Ny, -Ly/2, Ly/2)
    potential = FreePotential2D()

    # Lista de WaveFunction2D requerida por el animador
    print("Reconstruyendo estados para la animación...")
    wf_series = [WaveFunction2D(grid, psi_snapshot) for psi_snapshot in psi_array]

    # Zoom: el solitón decae como exp(-k r), con k = sqrt(-2 mu)
    k = np.sqrt(-2 * mu)
    zoom = min(Lx / 2, max(6.0, 4.0 / k))   # unas 4 longitudes de decaimiento

    animator = WavePacketAnimator(
        wf_series=wf_series,
        times=times,
        grid=grid,
        potential=potential,
        theme='dark',
        log_scale=False,
        fps=30,
        title=f"Solitón en anillo (delta), μ = {mu}, R = {R}, ε = {eps}",
        zoom=zoom
    )

    animator.render()                                              # ventana interactiva
    # animator.render(os.path.join(BASE_DIR, "delta_soliton.mp4")) # o exportar a mp4
    print("¡Animación terminada!")


if __name__ == "__main__":
    cargar_y_animar()