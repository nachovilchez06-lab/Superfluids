# Simulación GP/NLSE con ruido aditivo
# Guarda un NPZ por cada Gamma

import numpy as np
import sys, os
import pyfftw

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)

from src.tools.grids import Grid1D
from src.tools.wavefunction import WaveFunction1D
from src.tools.strangstep import StrangStep1DSolver
from src.tools.potentials import FreePotential1D,InfiniteWellPotential1D,HarmonicPotential1D,GaussianBarrierPotential1D

pyfftw.config.NUM_THREADS = 1
pyfftw.interfaces.cache.enable()


# ==================================================
# RUIDO
# ==================================================

def ruido(rng, shape, Gamma, dt, dx):

    eta = (
        rng.standard_normal(shape)
        +
        1j*rng.standard_normal(shape)
    )/np.sqrt(2)

    return np.sqrt(Gamma/(dt*dx))*eta


# ==================================================
# MAIN
# ==================================================

def main():

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # ------------------------------------------
    # MALLA
    # ------------------------------------------

    N = 256
    L = 40.0

    grid = Grid1D(
        N,
        -L/2,
        L/2
    )

    x = grid.x
    dx = grid.dx

    # ------------------------------------------
    # TIEMPO
    # ------------------------------------------

    dt = 1e-3
    T = 20.0

    n_steps = int(T/dt)


    # ------------------------------------------
    # CASO
    # ------------------------------------------

    CASO = "lineal"
    VELOCIDAD = 2.0

    mu0 = 0.0

    if CASO == "brillante":

        g = -2.0

        kappa = 1.5
        x0 = -8.0

        psi_espacial = (
            kappa/np.sqrt(abs(g))
        )/np.cosh(
            kappa*(x-x0)
        )

        psi0 = (
            psi_espacial
            *
            np.exp(1j*VELOCIDAD*x)
        ).astype(np.complex128)

    elif CASO == "oscuro":

        g = 2.0

        rho0 = 1.0

        mu0 = g*rho0
        x0=-7
        c=np.sqrt(rho0*g)
        v=0.5*c
        beta = np.sqrt(1.0 - (v / c)**2)
        xi = (x - x0) * c * beta
        psi_espacial = np.sqrt(rho0) * (beta * np.tanh(xi) + 1j * (v / c))
        psi0 = psi_espacial.astype(np.complex128)

    

    elif CASO == "lineal":

        g = 0.0

        psi_espacial = (
            (1.0/np.pi)**0.25
            *
            np.exp(-x**2/2)
        )

        psi0 = (
            psi_espacial
            *
            np.exp(1j*VELOCIDAD*x)
        ).astype(np.complex128)

        norma = np.sqrt(
            np.sum(np.abs(psi0)**2)*dx
        )

        psi0 /= norma

    else:

        raise ValueError(
            "CASO incorrecto"
        )

    # ------------------------------------------
    # PARAMETROS ESTADISTICOS
    # ------------------------------------------

    gammas = [1e-2,0, 1.0, 1e2]

    R = 50

    save_every = 100

    n_save = n_steps // save_every + 1

    times = (
        np.arange(n_save)
        *
        save_every
        *
        dt
    )

   

    rng = np.random.default_rng(1)

    #potencial = FreePotential1D()
    #potencial= HarmonicPotential1D()
    potencial=InfiniteWellPotential1D(x_left=-L/2,x_right=L/2)
    #potencial=GaussianBarrierPotential1D(x0=0,V0=5.5,sigma=0.25) # Brillante
    #potencial=GaussianBarrierPotential1D(x0=0,V0=0.8,sigma=0.4) # Oscuro
    # ==================================================
    # BUCLE EN GAMMA
    # ==================================================

    for Gamma in gammas:

        print()
        print(f"Gamma = {Gamma:.2e}")

        psi_mean = np.zeros(
            (n_save, N),
            dtype=np.complex128
        )

        Sk_mean = np.zeros(
            (n_save, N)
        )

        psi_unica = np.zeros(
            (n_save, N),
            dtype=np.complex128
        )

        # --------------------------------------
        # REALIZACIONES
        # --------------------------------------

        for r in range(R):

            print(
                f"Realización {r+1}/{R}",
                end="\r"
            )

            wf = WaveFunction1D(
                grid,
                psi0.copy()
            )

            solver = StrangStep1DSolver(
                grid,
                potencial,
                dt,
                g,
                mu0
            )

            contador = 0

            for n in range(n_steps):

                # Evolución determinista

                wf = solver.step(wf)

                # Ruido

                wf.psi += (
                    ruido(
                        rng,
                        N,
                        Gamma,
                        dt,
                        dx
                    )*dt
                )

                # Guardado

                if n % save_every == 0:

                    psi_mean[contador] += wf.psi

                    psi_k = np.fft.fft(
                        wf.psi
                    )

                    Sk_mean[contador] += (
                        np.abs(psi_k)**2
                    )

                    if r == 0:

                        psi_unica[
                            contador
                        ] = wf.psi.copy()

                    contador += 1

        # --------------------------------------
        # PROMEDIOS
        # --------------------------------------

        psi_mean /= R
        Sk_mean /= R



# --------------------------------------
# CARPETA DE SALIDA
# --------------------------------------

        output_dir = os.path.join(
        ROOT_DIR,
        "data", "simulation_outputs", "quantum", "solitons", "noise"
)

        os.makedirs(
        output_dir,
        exist_ok=True
)

# --------------------------------------
# NOMBRE DEL FICHERO
# --------------------------------------

        nombre = f"{CASO}_Gamma_{Gamma:.0e}_caja.npz"

        file_path = os.path.join(
    output_dir,
    nombre
)

# --------------------------------------
# GUARDAR
# --------------------------------------

        print(f"Guardando Gamma = {Gamma}")
        print(f"Guardando datos en '{file_path}'...")

        np.savez(

    file_path,

    x=x,
    k=grid.k,
    times=times,

    psi0=psi0,

    psi_mean=psi_mean,

    Sk_mean=Sk_mean,

    psi_unica=psi_unica,

    Gamma=Gamma,

    R=R,

    g=g,

    mu0=mu0,

    N=N,

    L=L,

    dt=dt,

    T=T,

    CASO=CASO

)

        print(f"¡Datos guardados con éxito en '{file_path}'!")

if __name__ == "__main__":
    main()