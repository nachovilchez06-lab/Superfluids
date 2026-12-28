import os
import sys
import matplotlib
matplotlib.use('TkAgg')  # Evita la apertura de ventanas gráficas
import matplotlib.pyplot as plt
import numpy as np
from src.tools.grids import Grid2D
from src.tools.wavefunction import WaveFunction2D
from src.tools.potentials import FreePotential2D
from src.tools.animation2db import WavePacketAnimator

def cargar_y_animar():
    # Cargar el archivo comprimido
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, ROOT_DIR)

    DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "vortices")
    print("Cargando datos desde el archivo .npz...")
    ruta = os.path.join(DATA_DIR, "vort_realdipolefreeanti.npz")
    data = np.load(ruta)
    
    psi_array = data["psi_snaps"]       # Forma: (num_steps+1, Nx, Ny)
    times = data["t_snaps"]
    Lx = float(data["Lx"])
    Ly = float(data["Ly"])
    Nx = int(data["Nx"])
    Ny = int(data["Ny"])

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
        title="Simulación de Vórtices en 2D Radial",
    )
    
  # Detiene la ejecución aquí para ver si la imagen estática se dibuja
    animator.render()
    print("¡Animación generada con éxito desde el .npz!")

if __name__ == "__main__":
    cargar_y_animar()