import os
import sys

import numpy as np
from pde import CartesianGrid, ScalarField, FieldCollection, PDE, MemoryStorage, CallbackTracker

# ====================================================================
# MODELO DE LANDAU: PARTE NORMAL CON CONSERVACIÓN DE MASA
# (sin P, T ni s; sin superfluido v_s = 0; corriente j = rho_n * v_n)
#
#   dt(rho_n) + div(rho_n * v_n) = 0
#   dt(v_n) + (v_n . grad) v_n = (eta / rho_n) * lap(v_n)
#
# Versión con py-pde (diferencias finitas de 2º orden en malla periódica).
# ====================================================================

# ---------------- Selección del problema ----------------
PROBLEMA = 1          # 

# "transversal"  : v_n = (0, sin(k x))  -> (v_n . grad) v_n = 0 y div(v_n) = 0
# "longitudinal" : v_n = (sin(k x), 0)  -> empina la onda y acopla compresión de rho_n
DIRECCION_IC = "transversal"

# Problema 2 (eta = 0): con diferencias finitas centradas y SIN viscosidad,
# el choque hace diverger la simulación poco después de t*.
#   NU_CHOQUE = 0.0   -> eta = 0 estricto; simula hasta 0.95 t
NU_CHOQUE = 0.0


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
    OUT_FILE = os.path.join(OUT_DIR, f"landau_normal_problema{PROBLEMA}.npz")

    # ============================================================
    # 1. PARÁMETROS FÍSICOS
    # ============================================================
    L = 1.0                                
    m_modo = 2                             # modo: sin(m pi x / L). Debe ser PAR 
    A0 = 1.0                               # amplitud inicial de v_n
    rho_n0 = 1.0                           # densidad normal inicial uniforme
    eta = 0.05 if PROBLEMA == 1 else 0.0   # viscosidad dinámica 

    if PROBLEMA == 2 and NU_CHOQUE > 0:
        eta = NU_CHOQUE * rho_n0
        print(f"AVISO: problema 2 con viscosidad numérica nu0 = {NU_CHOQUE} (no es eta = 0).")

    nu0 = eta / rho_n0
    k = m_modo * np.pi / L

    if m_modo % 2 != 0:
        raise ValueError("Con condiciones periódicas en [0, L], m debe ser par.")

    # ============================================================
    # 2. PARÁMETROS NUMÉRICOS
    # ============================================================
    Nx, Ny = 128, 128

    timestep = 1e-3
    tolerancia = 1e-6
    if PROBLEMA == 1:
        sim_time = 25.0
    else:
        t_choque = 1.0 / (A0 * k)
        sim_time = (1.5 if nu0 > 0 else 0.95) * t_choque
        print(f"Tiempo de formación del choque t* = {t_choque:.4f}")

    n_frames = 100
    save_dt = sim_time / n_frames
    log_dt = sim_time / 100

    # ============================================================
    # 3. MALLA PERIÓDICA
    # ============================================================
    grid = CartesianGrid([[0, L], [0, L]], [Nx, Ny], periodic=True)
    x, y = grid.axes_coords

    # ============================================================
    # 4. CONDICIÓN INICIAL: (vx, vy, rho_n)
    # ============================================================
    X = x[:, None] * np.ones((1, Ny))
    if DIRECCION_IC == "transversal":
        vx0 = np.zeros((Nx, Ny))
        vy0 = A0 * np.sin(k * X)
    elif DIRECCION_IC == "longitudinal":
        vx0 = A0 * np.sin(k * X)
        vy0 = np.zeros((Nx, Ny))
    else:
        raise ValueError("DIRECCION_IC debe ser 'transversal' o 'longitudinal'")

    rho_n_init = np.full((Nx, Ny), rho_n0)
    masa_inicial = float(np.sum(rho_n_init) * grid.discretization[0] * grid.discretization[1])

    state = FieldCollection([
        ScalarField(grid, vx0, label="vx"),
        ScalarField(grid, vy0, label="vy"),
        ScalarField(grid, rho_n_init, label="rho_n"),
    ])

    # ============================================================
    # 5. ECUACIONES: MOMENTO DE PARTE NORMAL + CONSERVACIÓN DE MASA
    #    dt(rho_n) = -div(rho_n * v_n)
    #    dt(v_n)   = -(v_n . grad) v_n + (eta / rho_n) * lap(v_n)
    # ============================================================
    eq = PDE(
        {
            "vx": "(eta / rho_n) * laplace(vx) - vx * d_dx(vx) - vy * d_dy(vx)",
            "vy": "(eta / rho_n) * laplace(vy) - vx * d_dx(vy) - vy * d_dy(vy)",
            "rho_n": "-d_dx(rho_n * vx) - d_dy(rho_n * vy)",
        },
        consts={"eta": eta},
        bc="periodic",
    )

    # ============================================================
    # 6. TRACKERS
    # ============================================================
    storage = MemoryStorage()

    def log(campos, t):
        d = campos.data  # (3, Nx, Ny): vx, vy, rho_n
        vmax = float(np.max(np.sqrt(d[0] ** 2 + d[1] ** 2)))
        masa_actual = float(np.sum(d[2]) * grid.discretization[0] * grid.discretization[1])
        err_masa = abs(masa_actual - masa_inicial) / masa_inicial
        linea = (
            f"Tiempo: {t:.5f} | |v_n|_max={vmax:.5e} | "
            f"rho_n=[{np.min(d[2]):.4f}, {np.max(d[2]):.4f}] | err_masa={err_masa:.2e}"
        )
        if PROBLEMA == 1 and DIRECCION_IC == "transversal":
            exacta = A0 * np.sin(k * X) * np.exp(-nu0 * k ** 2 * t)
            linea += f" | error vs exacta={np.max(np.abs(d[1] - exacta)):.2e}"
        print(linea, flush=True)
        if not np.isfinite(vmax) or not np.isfinite(masa_actual):
            raise RuntimeError("NaN detectado, abortando.")

    try:
        trackers = [storage.tracker(interrupts=save_dt),
                    CallbackTracker(log, interrupts=log_dt)]
    except TypeError:
        trackers = [storage.tracker(interval=save_dt),
                    CallbackTracker(log, interval=log_dt)]

    # ============================================================
    # 7. EVOLUCIÓN TEMPORAL
    # ============================================================
    kw = dict(t_range=sim_time, dt=timestep, adaptive=True, tolerance=tolerancia,
              tracker=trackers)
    try:
        try:
            eq.solve(state, solver="runge-kutta", **kw)
        except ValueError:
            eq.solve(state, solver="explicit", scheme="runge-kutta", **kw)
    except RuntimeError as e:
        print(e)

    # ============================================================
    # 8. GUARDADO DE RESULTADOS (incluye corriente de masa j = rho_n * v_n)
    # ============================================================
    data_arr = np.array([f.data for f in storage])  # (nt, 3, Nx, Ny)
    v_arr = data_arr[:, :2, :, :]                   # (nt, 2, Nx, Ny)
    rho_n_arr = data_arr[:, 2, :, :]                # (nt, Nx, Ny)
    j_arr = rho_n_arr[:, None, :, :] * v_arr        # (nt, 2, Nx, Ny): j = rho_n * v_n
    t_arr = np.array(storage.times, dtype=float)

    np.savez(
        OUT_FILE,
        x=np.asarray(x).ravel(),
        y=np.asarray(y).ravel(),
        v=v_arr,
        rho_n=rho_n_arr,
        j=j_arr,
        t=t_arr,
        L=L,
        m_modo=m_modo,
        rho_n0=rho_n0,
        eta=eta,
        nu0=nu0,
    )
    print(f"{len(t_arr)} frames | t = {t_arr[0]:.3f} -> {t_arr[-1]:.3f}")
    print("Simulación terminada. Guardado en:", OUT_FILE)


if __name__ == "__main__":
    main()