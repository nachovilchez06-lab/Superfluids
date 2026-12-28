#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generador de series con ruido aditivo para el apartado noise/ de solitones.

Para cada combinacion (soliton, potencial, gamma) guarda un .npz con las claves
que esperan los lectores ruido_*.py:

    psi_unica, psi_mean, Sk_mean, times, k, L, g, Gamma, N, dt, T, CASO, mu0, psi0

y su par de referencia (gamma = 0) con el mismo nombre terminando en
Gamma_0e+00_<sufijo>.npz.

Los ficheros se guardan en:
    data/simulation_outputs/quantum/solitons/noise/

Combinaciones generadas (sufijo -> (g, potencial, x0 de la inicial)):
    brillante_libre   : g=-2, FreePotential,          soliton brillante en x0=-8
    brillante_osc     : g=-2, HarmonicPotential,      soliton brillante en x0=-8
    brillante_gauss   : g=-2, GaussianBarrier(5.5,.25),soliton brillante en x0=-8
    oscuro_libre      : g=+2, FreePotential,          soliton oscuro v=0.5c
    oscuro_osc        : g=+2, HarmonicPotential,      soliton oscuro v=0.5c
    oscuro_gauss      : g=+2, GaussianBarrier(0.8,.4), soliton oscuro v=0.5c
    lineal_caja       : g=0,  InfiniteWell(-L/2,L/2), gaussiana centrada
    lineal_libre      : g=0,  FreePotential,          gaussiana centrada
    lineal_osc        : g=0,  HarmonicPotential,      gaussiana centrada

Ejecucion:
    python src/quantum/solitons/noise/ruido_sim.py
"""
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)

from src.tools.grids import Grid1D
from src.tools.wavefunction import WaveFunction1D
from src.tools.strangstep import StrangStep1DSolver
from src.tools.potentials import (
    FreePotential1D,
    HarmonicPotential1D,
    InfiniteWellPotential1D,
    GaussianBarrierPotential1D,
)

import pyfftw
pyfftw.config.NUM_THREADS = 1
pyfftw.interfaces.cache.enable()

# ----------------------------------------------------------------------------
# Parametros de la simulacion (compatibles con los lectores ruido_*.py)
# ----------------------------------------------------------------------------
N = 256
L = 40.0
VELOCIDAD = 2.0

dt = 1e-3
T = 20.0
n_steps = int(T / dt)
save_every = 100
n_save = n_steps // save_every + 1
times = np.arange(n_save) * save_every * dt

# Realizaciones estadisticas y gammas a generar (incluye gamma=0 como referencia).
R = 50
gammas = [1e-2, 0.0]

# Descripcion de cada combinacion que un lector ruido_*.py espera leer.
# (tipo, subtipo) -> (g, potencial, descripcion inicial "caso")
#   tipo      : brillante | oscuro | lineal  -> aparece en el nombre del fichero
#   subtipo   : libre | osc | gauss | caja   -> aparece en el nombre del fichero
#   caso      : usado para construir la condicion inicial
COMBINACIONES = {
    ("brillante", "libre"): (
        -2.0,
        FreePotential1D(),
        "brillante",
    ),
    ("brillante", "osc"): (
        -2.0,
        HarmonicPotential1D(),
        "brillante",
    ),
    ("brillante", "gauss"): (
        -2.0,
        GaussianBarrierPotential1D(V0=5.5, x0=0.0, sigma=0.25),
        "brillante",
    ),
    ("oscuro", "libre"): (
        2.0,
        FreePotential1D(),
        "oscuro",
    ),
    ("oscuro", "osc"): (
        2.0,
        HarmonicPotential1D(),
        "oscuro",
    ),
    ("oscuro", "gauss"): (
        2.0,
        GaussianBarrierPotential1D(V0=0.8, x0=0.0, sigma=0.4),
        "oscuro",
    ),
    ("lineal", "caja"): (
        0.0,
        InfiniteWellPotential1D(x_left=-L / 2, x_right=L / 2),
        "lineal",
    ),
    ("lineal", "libre"): (
        0.0,
        FreePotential1D(),
        "lineal",
    ),
    ("lineal", "osc"): (
        0.0,
        HarmonicPotential1D(),
        "lineal",
    ),
}


def ruido(rng, shape, Gamma, dt, dx):
    """Ruido blanco aditivo complejo escalado por Gamma/(dt*dx)."""
    eta = (
        rng.standard_normal(shape)
        + 1j * rng.standard_normal(shape)
    ) / np.sqrt(2.0)
    return np.sqrt(Gamma / (dt * dx)) * eta


def inicial_psi(grid, x, dx, caso, g, VELOCIDAD=VELOCIDAD):
    """Condicion inicial psi0 segun el tipo de soliton."""
    if caso == "brillante":
        kappa = 1.5
        x0 = -8.0
        psi_espacial = (kappa / np.sqrt(abs(g))) / np.cosh(kappa * (x - x0))
        psi0 = (psi_espacial * np.exp(1j * VELOCIDAD * x)).astype(np.complex128)
    elif caso == "oscuro":
        rho0 = 1.0
        mu0 = g * rho0
        x0 = -7.0
        c = np.sqrt(rho0 * g)
        v = 0.5 * c
        beta = np.sqrt(1.0 - (v / c) ** 2)
        xi = (x - x0) * c * beta
        psi_espacial = np.sqrt(rho0) * (beta * np.tanh(xi) + 1j * (v / c))
        psi0 = psi_espacial.astype(np.complex128)
    elif caso == "lineal":
        psi_espacial = (1.0 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2)
        psi0 = (psi_espacial * np.exp(1j * VELOCIDAD * x)).astype(np.complex128)
        norma = np.sqrt(np.sum(np.abs(psi0) ** 2) * dx)
        psi0 /= norma
    else:
        raise ValueError(f"Caso desconocido: {caso}")
    return psi0


def run_combinacion(sufijo, g, potencial, caso, rng):
    """Evoluciona R realizaciones y devuelve los arrays promediados."""
    grid = Grid1D(N, -L / 2, L / 2)
    x = grid.x
    dx = grid.dx
    k = grid.k

    psi0 = inicial_psi(grid, x, dx, caso, g)
    mu0 = 0.0

    wf = WaveFunction1D(grid, psi0.copy())
    solver = StrangStep1DSolver(grid, potencial, dt, g=g, mu=mu0)

    psi_mean = np.zeros((n_save, N), dtype=np.complex128)
    Sk_mean = np.zeros((n_save, N))
    psi_unica = np.zeros((n_save, N), dtype=np.complex128)

    for r in range(R):
        wf.psi = psi0.copy()
        solver = StrangStep1DSolver(grid, potencial, dt, g=g, mu=mu0)
        contador = 0
        for n in range(n_steps):
            wf = solver.step(wf)
            if Gamma_for_run > 0:
                wf.psi += ruido(rng, N, Gamma_for_run, dt, dx) * dt
            if n % save_every == 0:
                psi_mean[contador] += wf.psi
                psi_k = np.fft.fft(wf.psi)
                Sk_mean[contador] += np.abs(psi_k) ** 2
                if r == 0:
                    psi_unica[contador] = wf.psi.copy()
                contador += 1

    psi_mean /= R
    Sk_mean /= R

    return dict(
        x=x,
        k=k,
        times=times,
        psi0=psi0,
        psi_mean=psi_mean,
        Sk_mean=Sk_mean,
        psi_unica=psi_unica,
        g=g,
        mu0=mu0,
        N=N,
        L=L,
        dt=dt,
        T=T,
        CASO=caso,
    )


# Scope para que run_combinacion vea la gamma actual.
Gamma_for_run = 0.0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    DATA_DIR = os.path.join(
        ROOT_DIR, "data", "simulation_outputs", "quantum", "solitons", "noise"
    )
    os.makedirs(DATA_DIR, exist_ok=True)

    rng = np.random.default_rng(1)

    for (tipo, subtipo), (g, potencial, caso) in COMBINACIONES.items():
        for Gamma in gammas:
            global Gamma_for_run
            Gamma_for_run = Gamma

            nombre_tipo = f"{tipo}_Gamma_{Gamma:.0e}_{subtipo}"
            print(f"\n=== {nombre_tipo} | caso={caso} g={g} ===")
            data = run_combinacion(nombre_tipo, g, potencial, caso, rng)

            Gamma_tag = f"{Gamma:.0e}"
            nombre = f"{tipo}_Gamma_{Gamma_tag}_{subtipo}.npz"

            file_path = os.path.join(DATA_DIR, nombre)
            print(f"Guardando en '{file_path}'...")
            np.savez(file_path, **data)
            print(f"  OK: {nombre}  (psi_unica {data['psi_unica'].shape})")

    print("\nTodos los .npz de noise generados en:", DATA_DIR)


if __name__ == "__main__":
    main()
