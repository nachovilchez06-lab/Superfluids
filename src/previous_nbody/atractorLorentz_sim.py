#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Atractor de Lorentz -- simulador con rk4 de tools.integradores.
Guarda los resultados en atractor.npz para que atractorLorentz.py los grafique.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.integradores import rk4

# ------------------------------
# Parámetros de Lorenz
# ------------------------------
sigma = 10.0
rho = 28.0
beta = 8.0 / 3.0

def lorenz(state, _t):
    x, y, z = state
    dx = sigma * (y - x)
    dy = x * (rho - z) - y
    dz = x * y - beta * z
    return np.array([dx, dy, dz])

# Condiciones iniciales y tiempo
state0 = np.array([1.0, 1.0, 1.0], dtype=float)
t_start = 0.0
t_end = 50.0
n_steps = 20000
dt = (t_end - t_start) / n_steps
t = np.linspace(t_start, t_end, n_steps + 1)

# ------------------------------
# Integración con rk4 de tools.integradores
# ------------------------------
tray = rk4(lorenz, t, state0, dt)

x = tray[:, 0]
y = tray[:, 1]
z = tray[:, 2]

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "atractor.npz")

np.savez(
    output_path,
    t=t, x=x, y=y, z=z,
    sigma=sigma, rho=rho, beta=beta,
    dpi=100, animate=True, frame_step=10, trail=200
)

print(f"Guardado en '{output_path}'")
