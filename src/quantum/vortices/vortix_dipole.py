# Vortice dipolo de un GP
# Importar librerías necesarias
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import pyfftw
from pyfftw.interfaces.numpy_fft import fft2, ifft2
from src.tools.grids import Grid2D
from src.tools.wavefunction import WaveFunction2D
from src.tools.strangstep import StrangStep2DSolver
from src.tools.potentials import FreePotential2D,HarmonicPotential2D

pyfftw.interfaces.cache.enable()
pyfftw.config.NUM_THREADS = 4

def perfil_vortice(r, xi):
    """
    Calculate the vortex profile based on the distance from the vortex core and the healing length.
    """
    return np.tanh(r /(np.sqrt(2)* xi))


def paso_strang_imaginario(psi, V_arr, U_T_im, g, mu, dt_im, N_target, dx, dy, phase):
    
    psi = psi * np.exp(-(V_arr + g * np.abs(psi)**2 - mu) * dt_im / 2.0)
    psi = ifft2(U_T_im * fft2(psi))
    psi = psi * np.exp(-(V_arr + g * np.abs(psi)**2 - mu) * dt_im / 2.0)
    psi *= np.sqrt(N_target / (np.sum(np.abs(psi)**2) * dx * dy))   # renormalizar
    psi = np.abs(psi) * np.exp(1j * phase)                         # Reimponer la fase de los vórtices
    return psi


def main():
    if hasattr(sys.stdout, "reconfigure"):
         sys.stdout.reconfigure(encoding="utf-8")

    # --------------------------------------
    # MALLA
    # --------------------------------------
    Nx,Ny= 256,256
    Lx,Ly=90.0,90.0
    grid=Grid2D(Nx,-Lx/2,Lx/2,Ny,-Ly/2,Ly/2)
    x,y=grid.X,grid.Y                 # matrices (Nx, Ny)
    dx,dy=grid.dx,grid.dy

    # --------------------------------------
    # Parametros temporales
    # --------------------------------------
    dt=0.005
    T=80.0
    n_steps=int(T/dt)
    n_relax=3000
    dt_im=0.004

    # --------------------------------------
    # PARAMETROS DEL PROBLEMA
    # --------------------------------------
    g,n0=1.0,1.0
    mu=g*n0
    xi=1.0/np.sqrt(2*g*n0)
    d=10.0*xi # Separación entre vórtices

    # --------------------------------------
    # CONDICIONES INICIALES
    # --------------------------------------
    x1,x2=d/2.0, -d/2.0
    a1,a2=-1.0,1.0 # Cargas de los vórtices
    r1=np.hypot(x-x1,y)
    r2=np.hypot(x-x2,y)

    amplitude=perfil_vortice(r1,xi)**abs(a1)*perfil_vortice(r2,xi)**abs(a2)
    phase=a1*np.arctan2(y,x-x1)+a2*np.arctan2(y,x-x2)
    psi0=np.sqrt(n0)*amplitude*np.exp(1j*phase)
    N_target=np.sum(np.abs(psi0)**2)*dx*dy      # nº de partículas a mantener (sin raíz)

    V=FreePotential2D()
    #V=HarmonicPotential2D()
    V_arr=V.evaluate(grid)                      # potencial como array (o escalar)
    T_k=0.5*(grid.K_x**2+grid.K_y**2)           # energía cinética en k (ħ=m=1)

    # --------------------------------------
    # 1) Tiempo imaginario (t -> -i·tau): esquema de Strang en tiempo imaginario.
    #    La fase se vuelve a imponer en cada paso para que los vórtices no se aniquilen.
    # --------------------------------------
    U_T_im=np.exp(-T_k*dt_im)
    psi=psi0.copy()
    snaps_im = [(0.0, psi.copy())]
    stride_im = max(1, n_relax // 200)

    for k in range(1, n_relax + 1):
        psi = paso_strang_imaginario(
            psi, V_arr, U_T_im, g, mu, dt_im, N_target, dx, dy, phase
        )
        if k % stride_im == 0:
            snaps_im.append((k * dt_im, psi.copy()))

    wf=WaveFunction2D(grid, psi)

    # --------------------------------------
    # 2) Tiempo real (tu solver, sin cambios)
    # --------------------------------------
    solver = StrangStep2DSolver(grid, V, dt=dt, g=g, mu=mu, dealias=False, workers=4)
    snaps = [(0.0, wf.psi.copy())]

    for k in range(1, n_steps + 1):
        wf = solver.step(wf)
        if k % (n_steps // 600) == 0:
            snaps.append((k * dt, wf.psi.copy()))

    # --------------------------------------
    # CARPETA DE SALIDA
    # --------------------------------------
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    sys.path.insert(0, ROOT_DIR)

    DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "vortices")
    os.makedirs(DATA_DIR, exist_ok=True)
    file_path_im = os.path.join(DATA_DIR, "vort_imdipolefreeanti.npz")
    file_path = os.path.join(DATA_DIR, "vort_realdipolefreeanti.npz")

    print(f"Guardando datos de tiempo imaginario en '{file_path_im}'...")
    np.savez(
            file_path_im,
            x=x, y=y,Lx=Lx,Ly=Ly,Nx=Nx,Ny=Ny,
            t_snaps=np.array([s[0] for s in snaps_im]),
            psi_snaps=np.array([s[1] for s in snaps_im]),
            dt_im=dt_im, n_relax=n_relax, g=g, mu=mu, xi=xi, d=d
        )

    print(f"Guardando datos en '{file_path}'...")
    np.savez(
            file_path,
            x=x, y=y,Lx=Lx,Ly=Ly,Nx=Nx,Ny=Ny,
            t_snaps=np.array([s[0] for s in snaps]),        # tiempos
            psi_snaps=np.array([s[1] for s in snaps]),      # ψ en cada instante, shape (n_snaps, Nx, Ny)
            dt=dt, T=T, g=g, mu=mu, xi=xi, d=d
        )
    
    print(f"¡Datos guardados con éxito en '{file_path_im}' y '{file_path}'!")


if __name__ == "__main__":
    main()