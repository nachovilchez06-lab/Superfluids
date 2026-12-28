#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Solitón oscuro en oscilador armónico (g=2) -- simulador con StrangSplitStep.
Guarda los resultados en quantum/solitons/dark/schro_oscuro_g2.0_osc.npz
para que schrooscuro_osc.py los anime/visualice.
"""
import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)

from src.tools.grids import Grid1D
from src.tools.wavefunction import WaveFunction1D
from src.tools.strangstep import StrangStep1DSolver
from src.tools.potentials import HarmonicPotential1D

import pyfftw
pyfftw.interfaces.cache.enable()

# ------------------------------
# Parametros
# ------------------------------
N = 256
L = 40.0
x_min = -L / 2
x_max = L / 2

g = 2.0  # soliton oscuro repulsivo

dt = 1e-3
T = 20.0
n_steps = int(T / dt)
save_every = 100
n_save = n_steps // save_every + 1
times = np.arange(n_save) * save_every * dt

# ------------------------------
# Condicion inicial: solit?n oscuro en oscilador armonico
# ------------------------------
grid = Grid1D(N, x_min, x_max)
x = grid.x
dx = grid.dx

rho0 = 1.0
x0 = -7.0
c = np.sqrt(rho0 * g)
v = 0.5 * c
beta = np.sqrt(1.0 - (v / c) ** 2)
xi = (x - x0) * c * beta

psi_espacial = np.sqrt(rho0) * (beta * np.tanh(xi) + 1j * (v / c))
psi0 = psi_espacial.astype(np.complex128)

# ------------------------------
# Integracion con potencial armonico
# ------------------------------
potencial = HarmonicPotential1D(omega=1.0, x0=0.0, m=1.0)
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
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "solitons", "dark")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "schro_oscuro_g2.0_osc.npz")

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
