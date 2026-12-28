#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problema de los N cuerpos -- simulador con leapfrog de tools.integradores.
Guarda los resultados en problemaNcuerpos.npz para que problemaNcuerpos.py los grafique/anime.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.integradores import leapfrog

# ------------------------------
# PROBLEMA N CUERPOS
# ------------------------------
N = 22
D = 3
masas = np.ones(N, dtype=float)
masas[0] = 50

# Parametros del problema:
G_SI = 6.67e-11
G = G_SI * 1e-9 * (86400 ** 2)
G = 1

# centrar en el centro de masas
r0 = np.zeros((N, D), dtype=float)
v0 = np.zeros((N, D), dtype=float)

for i in range(1, N):
    ang = 2 * np.pi * i / (N - 1)
    r0[i, 0] = np.cos(ang)
    r0[i, 1] = np.sin(ang)
    r = np.sqrt(r0[i, 0] ** 2 + r0[i, 1] ** 2)  # Modulo distancia
    v = np.sqrt(G * masas[0] / r)  # Velocidad orbital
    # velocidad tangencial para moverlos un poco
    v0[i, 0] = -v * np.sin(ang)
    v0[i, 1] = v * np.cos(ang)

Rcm = np.sum(masas[:, None] * r0, axis=0) / np.sum(masas)
Vcm = np.sum(masas[:, None] * v0, axis=0) / np.sum(masas)
r0 -= Rcm
v0 -= Vcm

# Parametros numericos:
h = 1e-3
T = 10
t = np.arange(0, T + h, h)
# Opcionales
dpi = 140
trail = 2000
frame_step = max(1, len(t) // 2000)
save_fig = True
animate = True

# Metodo numerico:


def aceleraciones_grav(r):
    a = np.zeros_like(r)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            rij = r[j] - r[i]
            d2 = np.dot(rij, rij) + 1e-6
            inv_r3 = d2 ** (-1.5)
            a[i] += G * masas[j] * rij * inv_r3
    return a


R, V = leapfrog(r0, v0, t, aceleraciones_grav, h)

X = R[:, :, 0]
Y = R[:, :, 1] if D >= 2 else None
Z = R[:, :, 2] if D >= 3 else None

x_traj = R[:, :, 0]
y_traj = R[:, :, 1]
z_traj = R[:, :, 2]

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "problemaNcuerpos.npz")

np.savez(
    output_path,
    t=t,
    X=X, Y=Y, Z=Z,
    N=N, D=D,
    masas=masas, G=G, G_SI=G_SI, h=h, T=T,
    dpi=dpi, animate=animate, frame_step=frame_step, trail=trail,
)

print(f"Guardado en '{output_path}'")
