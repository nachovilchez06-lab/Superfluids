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
    Nx, Ny = 256, 256
    Lx, Ly = 40.0, 40.0
    grid = Grid2D(Nx, -Lx / 2.0, Lx / 2.0, Ny, -Ly / 2.0, Ly / 2.0)
    X, Y = grid.X, grid.Y
    dx, dy = grid.dx, grid.dy
    dA = dx * dy
    Kx, Ky = grid.K_x, grid.K_y

    # --------------------------------------
    # Parametros temporales
    # --------------------------------------
    dt = 0.025
    T = float(sys.argv[1]) if len(sys.argv) > 1 else 50.0
    quantum = False
    num_steps = int(round(T / dt))
    n_out = 40
    stride_snap = max(1, num_steps // 300)

    # --------------------------------------
    # Parametros del problema (hbar = m = 1)
    # --------------------------------------
    kappa = 2.0 * np.pi
    g, n = 1.0, 1.0
    mu = g * n
    xi = 1.0 / np.sqrt(2.0 * g * n)
    d = 8.0 * xi
    a_core = 2.5 * xi           # CAMBIO: con 1.5*xi la velocidad en el nucleo es ~ la del sonido (Mach ~0.8-1)

    # --------------------------------------
    # Condiciones iniciales (dipolo +1 / -1)
    # --------------------------------------
    y1, y2 = d / 2.0, -d / 2.0
    a1, a2 = 1.0, -1.0
    omega = 0.1
    V = HarmonicPotential2D(omega_x=0.1, omega_y=0.1)
    V_arr = np.asarray(V.evaluate(grid)) * np.ones_like(X)

    def vortex_velocity(a, xc, yc):
        ddx, ddy = X - xc, Y - yc
        s = (ddx**2 + ddy**2) / (a_core**2)
        f = np.where(s > 1e-12, -np.expm1(-s) / np.where(s > 1e-12, s, 1.0), 1.0) / (a_core**2)
        c = a * kappa / (2.0 * np.pi)
        return -c * f * ddy, c * f * ddx

    v1x, v1y = vortex_velocity(a1, 0.0, y1)
    v2x, v2y = vortex_velocity(a2, 0.0, y2)
    vx, vy = v1x + v2x, v1y + v2y
    rho = np.maximum((mu - V_arr - 0.5 * (vx**2 + vy**2)) / g, 1e-6)

    solver = EulerSuperfluid2DSolver(grid, V_arr, g=g, dt=dt, quantum=quantum)
    m0 = np.clip((rho - solver.rho_vac) / solver.rho_vac, 0.0, 1.0)
    vx, vy = vx * m0, vy * m0

    ifft = lambda f: np.real(ifft2(f))
    vorticity = lambda ux, uy: ifft(1j * Kx * fft2(uy)) - ifft(1j * Ky * fft2(ux))

    def energy(r_arr, u_arr, v_arr):
        e = 0.5 * r_arr * (u_arr**2 + v_arr**2) + 0.5 * g * (r_arr**2) + V_arr * r_arr
        return float(e.sum() * dA)

    state = (rho, vx, vy)
    N0, E0 = float(state[0].sum() * dA), energy(*state)
    # CAMBIO: comprobacion rapida del tamano de la nube
    print(f"R_TF = {np.sqrt(2*mu/g)/omega:.1f} | rho_max = {rho.max():.3f} | N = {N0:.1f} | vortices en y = +-{d/2:.2f}")

    t_snaps = [0.0]
    rho_snaps = [state[0].astype(np.float32)]
    vx_snaps = [state[1].astype(np.float32)]
    vy_snaps = [state[2].astype(np.float32)]

    t0 = time.time()
    for it in range(num_steps + 1):
        if it % n_out == 0 and (it // n_out) % 5 == 0:
            w = vorticity(state[1], state[2])
            print(
                f"t={it*dt:6.2f}  N/N0={state[0].sum()*dA/N0:.6f}  "
                f"E/E0={energy(*state)/E0:.5f}  w_max={np.abs(w).max():.3f}"
            )
        if it < num_steps:
            state = solver.step(*state)
            if it % stride_snap == 0:
                t_snaps.append((it + 1) * dt)
                rho_snaps.append(state[0].astype(np.float32))
                vx_snaps.append(state[1].astype(np.float32))
                vy_snaps.append(state[2].astype(np.float32))

    print(f"Tiempo de calculo: {time.time() - t0:.1f} s")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "Superfluids NS", "Dipolo Hidro 2D")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "dipolo_hidro2d.npz")

    np.savez_compressed(
        out_file,
        x=X, y=Y, Lx=Lx, Ly=Ly, Nx=Nx, Ny=Ny,
        t_snaps=np.array(t_snaps),
        rho_snaps=np.array(rho_snaps),
        vx_snaps=np.array(vx_snaps),
        vy_snaps=np.array(vy_snaps),
        dt=dt, T=T, g=g, n=n, mu=mu, xi=xi, d=d, a_core=a_core, a1=a1, a2=a2,
    )
    print(f"Guardado en: {out_file}")


if __name__ == "__main__":
    main()