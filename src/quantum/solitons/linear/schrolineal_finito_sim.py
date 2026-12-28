#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ecuación de Schrödinger no lineal (g=0, pozo con paredes) -- simulador con StrangSplitStep.
Guarda los resultados en quantum/solitons/linear/schro_lineal_g0.0_finito.npz
para que schrolineal_finito.py los anime/visualice.
"""
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)

from src.tools.grids import Grid1D
from src.tools.wavefunction import WaveFunction1D
from src.tools.strangstep import StrangStep1DSolver
from src.tools.potentials import InfiniteWellPotential1D

import pyfftw
pyfftw.interfaces.cache.enable()

# ------------------------------
# Parametros
# ------------------------------
N = 256
L = 40.0
x_min = -L / 2
x_max = L / 2

g = 0.0  # caso lineal

dt = 1e-3
T = 20.0
n_steps = int(T / dt)
save_every = 100
n_save = n_steps // save_every + 1
times = np.arange(n_save) * save_every * dt

# ------------------------------
# Condicion inicial: paquete gaussiano centrado
# ------------------------------
grid = Grid1D(N, x_min, x_max)
x = grid.x
dx = grid.dx

psi_espacial = (1.0 / np.pi) ** 0.25 * np.exp(-x ** 2 / 2)
VELOCIDAD = 2.0
psi0 = (psi_espacial * np.exp(1j * VELOCIDAD * x)).astype(np.complex128)

# Normalizar
norma = np.sqrt(np.sum(np.abs(psi0) ** 2) * dx)
psi0 /= norma

# ------------------------------
# Integracion con pozo de potencial finito
# ------------------------------
potencial = InfiniteWellPotential1D(x_left=-L / 2, x_right=L / 2)
solver = StrangStep1DSolver(grid, potencial, dt, g=g, mu=0.0)

wf = WaveFunction1D(grid, psi0.copy())

psi = np.zeros((n_save, N), dtype=np.complex128)
psi[0] = wf.psi.copy()

contador = 1
for n in range(1, n_steps + 1):
    wf = solver.step(wf)
    if n % save_every == 0:
        psi[contador] = wf.psi.copy()
        contador += 1

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "solitons", "linear")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "schro_lineal_g0.0_finito.npz")

np.savez(
    output_path,
    x=x,
    t=times,
    psi=psi,
    V=potencial.evaluate(grid),
    g=g,
    L=L,
    N=N,
    dt=dt,
    T=T,
)

print(f"Guardado en '{output_path}'")
