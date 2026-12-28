import os
import sys
import numpy as np
from pde import CartesianGrid, ScalarField, FieldCollection, PDE, CallbackTracker


def perfil_soliton(x, x0, kappa):
    """Perfil de amplitud de un solitón brillante: sech(kappa*(x - x0))."""
    return 1.0 / np.cosh(kappa * (x - x0))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # ============================================================
    # 0. RUTAS DE SALIDA
    # ============================================================
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
    OUT_DIR = os.path.join(ROOT, "data", "simulation_outputs", "quantum", "superfluids_ns")
    os.makedirs(OUT_DIR, exist_ok=True)
    OUT_FILE = os.path.join(OUT_DIR, "soliton_brillante_hydrodynamic_pypde.npz")

    # ============================================================
    # 1. PARÁMETROS FÍSICOS
    # ============================================================
    g = -1.0                    # interacción ATRACTIVA
    n = 1.0                     # densidad en el pico del solitón

    # Anchura del solitón: sech(kappa*(x-x0)) con kappa = sqrt(|g|*n)
    kappa = np.sqrt(abs(g) * n)
    x0 = 0.0

    # Velocidad del solitón: v0 = 2*pi*m/Lx para que la fase v0*x sea periódica
    m_fase = 1                  # m=0 -> solitón en reposo
    Lx_ = 40.0
    v0 = 2.0 * np.pi * m_fase / Lx_

    # ============================================================
    # 2. PARÁMETROS NUMÉRICOS
    # ============================================================
    Nx, Ny = 256, 256
    Lx, Ly = Lx_, 40.0

    timestep = 1e-3
    sim_time = 50.0
    log_every = 100
    log_dt = log_every * timestep

    rho_floor = 1e-4

    # ============================================================
    # 3. MALLA
    # ============================================================
    grid = CartesianGrid([[-Lx / 2, Lx / 2], [-Ly / 2, Ly / 2]], [Nx, Ny], periodic=True)
    x, y = grid.cell_coords[..., 0], grid.cell_coords[..., 1]

    # ============================================================
    # 4. CONDICIONES INICIALES: SOLITÓN BRILLANTE
    # ============================================================
    amplitude = perfil_soliton(x, x0, kappa)
    rho_data = np.maximum(n * amplitude ** 2, rho_floor)
    rho = ScalarField(grid, data=rho_data, label="rho")

    theta_data = v0 * x

    # vs = grad(theta) = cos(theta)*grad(sin(theta)) - sin(theta)*grad(cos(theta))
    c_field = ScalarField(grid, data=np.cos(theta_data))
    s_field = ScalarField(grid, data=np.sin(theta_data))
    vs = c_field * s_field.gradient(bc="periodic") - s_field * c_field.gradient(bc="periodic")
    vs.label = "vs"

    state = FieldCollection([rho, vs])

    # ============================================================
    # 5. ECUACIONES HIDRODINÁMICAS (IGUALES A LAS DEL VÓRTICE)
    # ============================================================
    eq = PDE(
        {
            "rho": "-divergence(rho * vs)",
            "vs": "-gradient(g * n + 0.5 * dot(vs, vs))",
        },
        consts={"g": g, "n": n},
        bc="periodic",
    )

    # ============================================================
    # 6. SOLVER Y EVOLUCIÓN TEMPORAL
    # ============================================================
    def imprimir_log(state, t):
        rg = state[0].data
        vg = state[1].data
        rmin = float(np.min(rg))
        rmax = float(np.max(rg))
        vmax = float(np.max(np.sqrt(vg[0] ** 2 + vg[1] ** 2)))
        iteracion = int(round(t / timestep))
        print(
            f"Iteración: {iteracion:6d} | Tiempo: {t:.5f} "
            f"| rho_min={rmin:.3e} | rho_max={rmax:.3f} | v_max={vmax:.3e}",
            flush=True,
        )
        if not (np.isfinite(rmin) and np.isfinite(rmax) and np.isfinite(vmax)):
            raise RuntimeError("NaN o Inf detectado, abortando.")

    trackers = [
        "progress",
        CallbackTracker(imprimir_log, interrupts=log_dt),
    ]

    try:
        final_state = eq.solve(state, t_range=sim_time, dt=timestep, solver="runge-kutta", tracker=trackers)
        t_final = sim_time
    except RuntimeError as e:
        print(e)
        final_state = state
        t_final = 0.0

    # ============================================================
    # 7. RESULTADOS
    # ============================================================
    np.savez(
        OUT_FILE,
        x=np.asarray(x).ravel(),
        y=np.asarray(y).ravel(),
        rho=np.array(final_state[0].data, copy=True),
        vx=np.array(final_state[1].data[0], copy=True),
        vy=np.array(final_state[1].data[1], copy=True),
        time=t_final,
        iteration=int(round(t_final / timestep)),
    )

    print("Simulación terminada. Guardado en:", OUT_FILE)


if __name__ == "__main__":
    main()
