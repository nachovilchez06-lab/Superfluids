import os

import numpy as np
from src.tools.grids import Grid2D
from src.tools.wavefunction import WaveFunction2D
from src.tools.potentials import FreePotential2D, HarmonicPotential2D
from src.tools.animation2db import WavePacketAnimator

def cargar_y_animar():
    # Cargar el archivo comprimido
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    print("Cargando datos desde el archivo .npz...")
    ruta = os.path.join(BASE_DIR, "Vortices", "vort_realsingleosc-1.npz")  # Ajusta la ruta según tu estructura de carpetas
    data = np.load(ruta)
        
    psi_array = data["psi_snaps"]       # Forma: (num_steps+1, Nx, Ny)
    times = data["t_snaps"]
    Lx = float(data["Lx"])
    Ly = float(data["Ly"])
    Nx=int(data["Nx"])
    Ny=int(data["Ny"])
    
    
    
    # Reconstruir la malla y el potencial
    grid = Grid2D(Nx, -Lx/2, Lx/2, Ny, -Ly/2, Ly/2)
    potential = HarmonicPotential2D()
    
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
        title="Simulación de Vórtices en 2D Radial",zoom=10
    )
    
    animator.render()
    print("¡Animación generada con éxito desde el .npz!")

if __name__ == "__main__":
    cargar_y_animar()

#Comprobar que ocurre con 2 vortices de mismo signo, que se repelen y se van a la periferia.
#Un solo vortex de carga 1 se queda en el centro, y uno de carga -1 se va a la periferia.
#Tambien en tiempo real e imaginario en ambos casos,1 y 2 vortices
# Mirar que coorue si uno es +1 y el otro -2
