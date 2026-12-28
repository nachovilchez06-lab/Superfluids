# Animacion, promedio, factor de estructura y espacio-tiempo para una Gamma elegida

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

from src.tools.grids import Grid1D
from src.tools.wavefunction import WaveFunction1D
from src.tools.potentials import FreePotential1D, HarmonicPotential1D, GaussianBarrierPotential1D
from src.tools.animation1d import WavePacketAnimator1D
from src.tools.spacetime_animator import SpaceTimeMapAnimator1D
plt.style.use("dark_background")


# ==========================================================
# FICHEROS
# ==========================================================

NOMBRE = "brillante_Gamma_1e-02_gauss.npz"
#NOMBRE = "brillante_Gamma_1e+00_gauss.npz"
#NOMBRE = "brillante_Gamma_1e+02_gauss.npz"
NOMBRE_REF = "brillante_Gamma_0e+00_gauss.npz"

GAMMA = 0.01

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)

DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "solitons", "noise")
ruta = os.path.join(DATA_DIR, NOMBRE)
ruta_ref = os.path.join(DATA_DIR, NOMBRE_REF)

print("Ruta:", ruta, "| Existe:", os.path.exists(ruta))
print("Ruta referencia:", ruta_ref, "| Existe:", os.path.exists(ruta_ref))


def cargar_y_animar():

    # ======================================================
    # 1. CARGA
    # ======================================================
    data = np.load(ruta)
    data_ref = np.load(ruta_ref)

    psi_array = data["psi_unica"]
    psi_ref = data_ref["psi_unica"]
    psi_mean_array = data["psi_mean"]

    times = data["times"]
    L = float(data["L"])
    g = float(data["g"])
    N = psi_array.shape[1]

    print("Claves:", data.files)
    print("psi_unica:", psi_array.shape)

    # ======================================================
    # 2. MALLA Y POTENCIAL
    # ======================================================
    grid = Grid1D(N, -L/2, L/2)
    x = grid.x
    k = data["k"]
    potential = GaussianBarrierPotential1D(x0=0,V0=5.5,sigma=0.25)

    # ======================================================
    # 3. DENSIDADES
    # ======================================================
    rho = np.abs(psi_array)**2
    rho_ref = np.abs(psi_ref)**2

    # ======================================================
    # 4. OBSERVABLE PROMEDIO |<psi>|(x,t)
    # ======================================================
    plt.figure(figsize=(8, 5))
    plt.imshow(
        np.abs(psi_mean_array),
        aspect="auto",
        extent=[x[0], x[-1], times[-1], times[0]]
    )
    plt.colorbar()
    plt.xlabel("x")
    plt.ylabel("t")
    plt.title(rf"$|\langle\psi\rangle|$, $\Gamma={GAMMA:g}$")

    # ======================================================
    # 5. FACTOR DE ESTRUCTURA
    # ======================================================
    Sk = data["Sk_mean"]

    plt.figure(figsize=(8, 5))
    mask_k = k > 0

    for idx_t in [1, len(times)//3, 2*len(times)//3, len(times)-2]:
        plt.loglog(k[mask_k], Sk[idx_t, mask_k], label=f"t={times[idx_t]:.2f}")

    plt.xlabel("k")
    plt.ylabel(r"$S(k)$")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.title(rf"Factor de estructura (Log-Log), $\Gamma={GAMMA:g}$")


    # ======================================================
    # 8. ANIMACION DE UNA REALIZACION
    # ======================================================
    wf_series = [WaveFunction1D(grid, psi) for psi in psi_array]

    animator = WavePacketAnimator1D(
        wf_series=wf_series,
        times=times,
        grid=grid,
        potential=potential,
        theme="dark",
        log_scale=False,
        fps=30,
        title=f"Soliton brillante con barrera gaussiana con ruido, Gamma={GAMMA:g}"
    )
    animator.render()

    # ======================================================
    # 9. ANIMACION DEL OBSERVABLE PROMEDIO <psi>
    # ======================================================
    wf_series_mean = [WaveFunction1D(grid, psi) for psi in psi_mean_array]

    animator_mean = WavePacketAnimator1D(
        wf_series=wf_series_mean,
        times=times,
        grid=grid,
        potential=potential,
        theme="dark",
        log_scale=False,
        fps=30,
        title=f"Promedio <psi> del soliton brillante, Gamma={GAMMA:g}"
    )
    animator_mean.render()
    # ======================================================
    # 9b. CONSTRUCCION DEL MAPA ESPACIO-TIEMPO |<psi>|(x,t)
    # ======================================================
    construccion = SpaceTimeMapAnimator1D(
        field=psi_mean_array,
        times=times,
        grid=grid,
        theme="dark",
        fps=30,
        title=rf"$|\langle\psi\rangle|$, $\Gamma={GAMMA:g}$"
    )
    construccion.render()
    
    # ======================================================
    # 10. MOSTRAR TODO
    # ======================================================
    plt.show()


if __name__ == "__main__":
    cargar_y_animar()