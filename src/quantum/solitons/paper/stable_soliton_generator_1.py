# Stable soliton generator 1
# This script generates a stable soliton solution for a given chemical potential (mu) and radius
import os
import sys 
import numpy as np
import matplotlib.pyplot as plt
import pyfftw
from pyfftw.interfaces.numpy_fft import fft2, ifft2
from src.tools.splistepsfourier import SplitStep2DSolver
from src.tools.grids import Grid1D, Grid2D, Grid3D
from src.tools.wavefunction import WaveFunction2D
from src.tools.potentials import FreePotential2D
from .stationarysoliton_1 import soliton

pyfftw.config.NUM_THREADS = 8
pyfftw.interfaces.cache.enable()

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
        
    # ===========================================================
    # CONFIGURACIÓN DE CARPETA Y NOMBRE DE ARCHIVO
    # ===========================================================
    

    # Definir malla de puntos y parámetros de la simulación
    Nx, Ny = 512, 512
    Lx, Ly = 60.0, 60.0
    grid = Grid2D(Nx, -Lx/2, Lx/2, Ny, -Ly/2, Ly/2)
    r = np.sqrt(grid.X**2 + grid.Y**2)
    R = 2.0
    rho = 0
    dt = 5e-4
    num_steps = 500  # Guardará 500 pasos de tiempo

    Kx_max = np.max(np.abs(grid.K_x))
    Ky_max = np.max(np.abs(grid.K_y))
    Kx_dealias = (2/3) * Kx_max
    Ky_dealias = (2/3) * Ky_max
    mask = (np.abs(grid.K_x) <= Kx_dealias) & (np.abs(grid.K_y) <= Ky_dealias)

    # No linealidad
    def nolinealidad(r, rho):
        g = np.clip((R - r) / grid.dx + 0.5, 0, 1)            
        if rho > 0:                                        
            g = g - np.clip((rho - r) / grid.dx + 0.5, 0, 1)
        return g
    g = nolinealidad(r, rho)

    # 2. DEFINICIÓN DE LA CONDICIÓN INICIAL
    mu = -0.189
    eps = 0.01                                        

    r1d, phi1d, N, phi0 = soliton(mu, rho)        
    psi = np.interp(r, r1d, phi1d, right=0.0)     
    psi = psi.astype(complex) * (1 + eps)         
    wf_current = WaveFunction2D(grid, psi)

    norma_inicial = np.sqrt(np.sum(np.abs(phi0)**2) * grid.dx)
    print(f"Norma inicial calculada en el dominio: {norma_inicial:.6f}")

    # 3. POTENCIALES EXTERNOS Y SOLVER
    potential = FreePotential2D()
    solver = SplitStep2DSolver(grid, potential, dt, hbar=1.0, m=1.0)

    # 6. EVOLUCIÓN TEMPORAL
    print("Calculando evolución temporal...")
    
    psi_list = []
    times = []
    
    psi_list.append(wf_current.psi.copy())
    times.append(0.0)
    
    for step in range(1, num_steps + 1):
        wf_current = solver.step(wf_current)
        psi_list.append(wf_current.psi.copy())
        times.append(step * dt)

    print("Simulación terminada numéricamente.")
    print(f"Norma final: {wf_current.norm():.6f}")

    # ===========================================================
    # 7. GUARDADO DE DATOS EN LA CARPETA ESPECIFICADA
    # ===========================================================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(BASE_DIR, "Simulation data")
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "stablesoliton1.npz")

    print(f"Guardando datos en '{file_path}'...")
    np.savez_compressed(
    file_path,
    psi=np.array(psi_list),
    times=np.array(times),
    X=grid.X,
    Y=grid.Y,
    Lx=Lx,
    Ly=Ly,
    dt=dt
        )
    print(f"¡Datos guardados con éxito en '{file_path}'!")
   
    

if __name__ == "__main__":
    main()