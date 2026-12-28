# Visualization of the unstable soliton in 2D radial coordinates
import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)

import numpy as np
from src.tools.grids import Grid2D
from src.tools.wavefunction import WaveFunction2D
from src.tools.potentials import FreePotential2D
from src.tools.animation2d import WavePacketAnimator

ruta = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "solitons", "paper", "unstablesoliton1.npz")

print("Ruta:", ruta)
print("Existe:", os.path.exists(ruta))

data = np.load(ruta, allow_pickle=True)
for k in data.files:
    try:
        arr = data[k]
        print(f"{k:8s} dtype={arr.dtype}  shape={arr.shape}")
    except Exception as e:
        print(f"{k:8s} ERROR: {e}")

def cargar_y_animar():
    # Cargar el archivo comprimido
    print("Cargando datos desde el archivo .npz...")
    ruta = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "solitons", "paper", "unstablesoliton1.npz")
    data = np.load(ruta)

    data2 = np.load(ruta, allow_pickle=True)
    for k in data2.files:
        arr = data2[k]
        print(k, arr.dtype, arr.shape)
    psi_array = data["psi"]       # Forma: (num_steps+1, Nx, Ny)
    times = data["times"]
    Lx = float(data["Lx"])
    Ly = float(data["Ly"])
    
    Nx, Ny = psi_array.shape[1], psi_array.shape[2]
    
    # Reconstruir la malla y el potencial
    grid = Grid2D(Nx, -Lx/2, Lx/2, Ny, -Ly/2, Ly/2)
    potential = FreePotential2D()
    
    # Reconstruir la lista de objetos WaveFunction2D requeridos por el animador
    print("Reconstruyendo estados para la animación...")
    wf_series = [WaveFunction2D(grid, psi_snapshot) for psi_snapshot in psi_array]
    
    # Instanciar y renderizar el animador rápidamente
    print("Iniciando renderizado del vídeo con los datos cargados...")
    animator = WavePacketAnimator(
        wf_series=wf_series,
        times=times,
        grid=grid,
        potential=potential,
        theme='dark',
        log_scale=False,
        fps=30,
        title="Simulación de Solitón Inestable en 2D Radial",
    )
    
    animator.render()
    print("¡Animación generada con éxito desde el .npz!")

if __name__ == "__main__":
    cargar_y_animar()