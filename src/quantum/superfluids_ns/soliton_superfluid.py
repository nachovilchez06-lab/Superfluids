import os
import sys
import time
import numpy as np

try:
    import pyfftw
    from pyfftw.interfaces.numpy_fft import fft2, ifft2
    pyfftw.interfaces.cache.enable()
    pyfftw.config.NUM_THREADS = 4
except ImportError:
    from numpy.fft import fft2, ifft2

from src.tools.grids import Grid2D
from src.tools.potentials import FreePotential2D, HarmonicPotential2D
from src.tools.hidrosolver import EulerSuperfluid2DSolver

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # --------------------------------------
    # Parametros de la simulacion
    # --------------------------------------
    Nx, Ny = 128, 16            # CAMBIO: soliton cuasi-1D, no hace falta 256x256 (y con Nx=256 e rho_fondo bajo es inestable)
    Lx, Ly = 40.0, 5.0
    grid = Grid2D(Nx, -Lx / 2.0, Lx / 2.0, Ny, -Ly / 2.0, Ly / 2.0)
    X, Y = grid.X, grid.Y
    dx, dy = grid.dx, grid.dy
    dA = dx * dy

    # --------------------------------------
    # Parametros temporales
    # --------------------------------------
    dt = 0.005
    T = 50.0
    num_steps = int(round(T / dt))
    stride_snap = max(1, num_steps // 120)

    # --------------------------------------
    # Parametros del soliton brillante (g < 0)
    # --------------------------------------
    g = -1.0                    # Interaccion atractiva
    rho_fondo = 1e-3            # CAMBIO: fondo minimo (con g<0 un fondo grande es inestable)
    amp_pico = 0.8              # Altura del pico del soliton
    ancho_x = 1.0 / np.sqrt(abs(g) * amp_pico)   # CAMBIO: anchura exacta del soliton, l = 1/sqrt(|g| rho_pico)
    x0, y0 = -8.0, 0.0          # Posicion inicial
    v0x, v0y = 0.4, 0.0         # Velocidad inicial de propagacion

    # Perfil tipo sech^2 en densidad (CAMBIO: uniforme en y; un bulto finito en y colapsa en 2D)
    perfil = (1.0 / np.cosh((X - x0) / ancho_x)) ** 2
    rho = rho_fondo + amp_pico * perfil
    vx = np.full_like(X, v0x)
    vy = np.full_like(Y, v0y)

    V = FreePotential2D()       # CAMBIO: sin trampa (con HarmonicPotential2D el soliton oscila)
    V_arr = np.asarray(V.evaluate(grid)) * np.ones_like(X)
    # CAMBIO: quantum=True es imprescindible con g<0; rho_vac bajo para no apagar las colas
    solver = EulerSuperfluid2DSolver(grid, V_arr, g=g, dt=dt, quantum=True, rho_vac=1e-4, rho_min=1e-8)

    N0 = float(rho.sum() * dA)
    t_snaps = [0.0]
    rho_snaps = [rho.copy()]
    vx_snaps = [vx.copy()]
    vy_snaps = [vy.copy()]

    t0 = time.time()
    for it in range(1, num_steps + 1):
        rho, vx, vy = solver.step(rho, vx, vy)
        if it % stride_snap == 0:
            t_snaps.append(it * dt)
            rho_snaps.append(rho.copy())
            vx_snaps.append(vx.copy())
            vy_snaps.append(vy.copy())

    print(f"Tiempo de calculo: {time.time() - t0:.1f} s | N/N0 final: {rho.sum() * dA / N0:.6f}")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "Superfluids NS")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "soliton_brillante_ns.npz")

    np.savez_compressed(
        out_file,
        x=X, y=Y, Lx=Lx, Ly=Ly, Nx=Nx, Ny=Ny,
        t_snaps=np.array(t_snaps),
        rho_snaps=np.array(rho_snaps),
        vx_snaps=np.array(vx_snaps),
        vy_snaps=np.array(vy_snaps),
        dt=dt, T=T, g=g, rho_fondo=rho_fondo, amp_pico=amp_pico,
        ancho_x=ancho_x, x0=x0, y0=y0, v0x=v0x, v0y=v0y,
    )
    print(f"Guardado en: {out_file}")


if __name__ == "__main__":
    main()