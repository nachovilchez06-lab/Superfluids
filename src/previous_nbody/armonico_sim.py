#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Oscilador armónico -- simulador con rk4 de tools.integradores.
Guarda los resultados en armonico.npz para que armonico.py los grafique.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.integradores import rk4

# ------------------------------
# Parámetros
# ------------------------------
k = 1.0          # constante de resorte (N/m)
m = 1.0          # masa (kg)
w = np.sqrt(k / m)

# Condiciones iniciales
x0 = 1.0         # posición inicial (m)
v0 = 0.0         # velocidad inicial (m/s)

# Integración
T = 50.0         # tiempo total (s)
dt = 0.01
timestep = int(T / dt)
t = np.linspace(0, T, timestep + 1)

# Arrays de salida
x = np.empty(timestep + 1)
v = np.empty(timestep + 1)
a = np.empty(timestep + 1)
xr = np.empty(timestep + 1)   # solución exacta de referencia
vr = np.empty(timestep + 1)
ar = np.empty(timestep + 1)

x[0] = x0
v[0] = v0
a[0] = -k * x0 / m

# Solución analítica de referencia
xr = x0 * np.cos(w * t)
vr = -x0 * w * np.sin(w * t)
ar = -x0 * w**2 * np.cos(w * t)

# ------------------------------
# Ecuación del oscilador armónico
#   x' = v
#   v' = -k*x / m
# ------------------------------
def f_armonico(state, _t):
    x_i, v_i = state
    return np.array([v_i, -k * x_i / m])

# ------------------------------
# Integración con rk4 de tools.integradores
# ------------------------------
y0 = np.array([x0, v0], dtype=float)
tray = rk4(f_armonico, t, y0, dt)

x = tray[:, 0]
v = tray[:, 1]
a = -k * x / m

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "armonico.npz")

np.savez(
    output_path,
    t=t,
    x=x, v=v, a=a,
    xr=xr, vr=vr, ar=ar,
    k=k, m=m, w=w, x0=x0, v0=v0, T=T, dt=dt
)

print(f"Guardado en '{output_path}'")
