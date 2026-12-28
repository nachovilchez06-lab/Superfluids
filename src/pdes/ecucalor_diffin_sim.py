#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ecuación del calor no lineal (diferencias finitas, 1D) -- simulador con euler1 de tools.integradores.
Guarda los resultados en ecucalor_diffin.npz para que ecucalorbonito.py los visualice.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.integradores import euler1

# ------------------------------
# Parametros iniciales
# ------------------------------
L = 5
N = 20
x = np.linspace(0, L, N)
dx = L / (N - 1)  # Paso espacial

T0 = 25
k = 12  # Coeficiente difusion
dt = 0.4 * dx**2 / k  # Paso temporal que asegura estabilidad
tmax = 20  # segundos
t = np.arange(0, tmax + dt, dt)

# Condiciones de contorno:
Tx = 15
TL = 60
# Condiciones iniciales:
u0 = np.ones(N) * T0  # Genera matriz con T0 del tamaño N
u0[0] = Tx
u0[-1] = TL  # Condiciones contorno

# Derivada centrada espacial
def calor(u, _t):
    dudt = np.zeros_like(u)
    for i in range(1, N - 1):
        dudt[i] = k * (u[i + 1] - 2 * u[i] + u[i - 1]) / (dx**2)
    return dudt


U = euler1(calor, t, u0)  # Temporal derivative calculus, that coincide with upwind euler

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "pdes")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "ecucalor_diffin.npz")

np.savez(
    output_path,
    t=t,
    x=x,
    U=U,
    L=L,
    N=N,
    T0=T0,
    k=k,
    dt=dt,
    tmax=tmax,
    Tx=Tx,
    TL=TL,
)

print(f"Guardado en '{output_path}'")
