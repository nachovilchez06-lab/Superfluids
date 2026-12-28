import os
import sys
import numpy as np
from pde import CartesianGrid, ScalarField, FieldCollection, PDE, MemoryStorage,CallbackTracker


def perfil_vortice(r, xi, eps=0.6):
    """Perfil suavizado de amplitud de un vórtice para evitar singularidades en r=0."""
    r_eff = np.sqrt(r**2 + eps**2)
    return np.tanh(r_eff / (np.sqrt(2) * xi))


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
    OUT_FILE = os.path.join(OUT_DIR, "superfluidvortices_NS_pypde.npz")

    # ============================================================
    # 1. PARÁMETROS FÍSICOS (SUPERFLUIDO SIN VISCOSIDAD)
    # ============================================================
    g = 1.0
    n = 1.0
    mu0 = g * n
    xi = 1.0 / np.sqrt(mu0)

    d = 8.0 * xi                     # separación entre vórtices
    a1, a2 = 1, -1                   # cargas topológicas
    x1, y1 = 0.0, -d / 2
    x2, y2 = 0.0, d / 2
    eps_core = 0.8 * xi              # regularización del núcleo en la condición inicial

    # ============================================================
    # 2. PARÁMETROS NUMÉRICOS
    # ============================================================
    Nx, Ny = 256, 256
    Lx, Ly = 100.0, 100.0

    timestep = 2e-3
    sim_time = 40.0
    save_dt = 250 * timestep         # equivalente a save_every = 250 (0.5 s)

    # ============================================================
    # 3. MALLA CARTESIANA PERIÓDICA EN PY-PDE
    # ============================================================
    grid = CartesianGrid([[-Lx / 2, Lx / 2], [-Ly / 2, Ly / 2]], [Nx, Ny], periodic=True)
    x, y = grid.cell_coords[..., 0], grid.cell_coords[..., 1]

    # ============================================================
    # 4. CONDICIONES INICIALES: PAREJA DE VÓRTICES
    # ============================================================
    r1 = np.sqrt((x - x1) ** 2 + (y - y1) ** 2)
    r2 = np.sqrt((x - x2) ** 2 + (y - y2) ** 2)

    amplitude = (perfil_vortice(r1, xi, eps=eps_core) ** abs(a1) *
                 perfil_vortice(r2, xi, eps=eps_core) ** abs(a2))
    rho_data = np.maximum(n * amplitude ** 2, 1e-2)
    rho = ScalarField(grid, data=rho_data, label="rho")

    theta = a1 * np.arctan2(y - y1, x - x1) + a2 * np.arctan2(y - y2, x - x2)

    # Cálculo del gradiente inicial
    c_field = ScalarField(grid, data=np.cos(theta))
    s_field = ScalarField(grid, data=np.sin(theta))
    vs0 = c_field * s_field.gradient(bc="periodic") - s_field * c_field.gradient(bc="periodic")

    # Amortiguamiento suave cerca del núcleo
    damp_core = np.minimum(1.0, (r1 / (2.0 * xi)) ** 2) * np.minimum(1.0, (r2 / (2.0 * xi)) ** 2)
    vs = vs0 * (0.2 + 0.8 * damp_core)
    vs.label = "vs"

    # Agrupar ambos campos (el orden debe coincidir con el diccionario de PDE)
    state = FieldCollection([rho, vs])

    # ============================================================
    # 5. ECUACIONES EN TEXTO (SINTAXIS TIPO DEDALUS)
    # ============================================================
    eq = PDE(
        {
            "rho": "-divergence(rho * vs)",
            "vs": "-gradient(g * n + 0.5 * dot(vs, vs))",
        },
        consts={"g": g,"n":n},
        bc="periodic",
    )

    # ============================================================
    # 6. SOLVER Y EVOLUCIÓN TEMPORAL (RK4)
    # ============================================================
    storage = MemoryStorage()

    def imprimir_log(state, t):
        rg = state[0].data
        vg = state[1].data
        rmin = float(np.min(rg))
        rmax = float(np.max(rg))
        vmax = float(np.max(np.sqrt(vg[0] ** 2 + vg[1] ** 2)))
        print(f"Tiempo: {t:8.3f} | rho_min={rmin:.3e} | rho_max={rmax:.3f} | v_max={vmax:.3e}", flush=True)

    trackers = [
        "progress",
        storage.tracker(save_dt),CallbackTracker(imprimir_log,interrupts=save_dt)
    ]

    eq.solve(state, t_range=sim_time, dt=timestep, solver="runge-kutta", tracker=trackers)

    # ============================================================
    # 7. GUARDAR RESULTADOS (.NPZ IDÉNTICO AL ORIGINAL)
    # ============================================================
    t_array = np.array(storage.times)
    rho_array = np.array([f[0].data for f in storage])
    vs_array = np.array([f[1].data for f in storage])

    np.savez(
        OUT_FILE,
        x=x.ravel(),
        y=y.ravel(),
        rho=rho_array,
        vs=vs_array,
        t=t_array,
    )

    print("Simulación terminada. Guardado en:", OUT_FILE)


if __name__ == "__main__":
    main()
