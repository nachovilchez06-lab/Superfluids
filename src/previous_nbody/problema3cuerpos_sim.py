#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problema de los tres cuerpos (Sol--Tierra--Luna) -- simulador con leapfrog de tools.integradores.
Guarda los resultados en 3cuerpos.npz para que problema3cuerpos.py los grafique/anime.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.integradores import leapfrog

# ------------------------------
# PROBLEMA 3 CUERPOS
# ------------------------------
m1 = 1.989e30
m2 = 5.972e24
m3 = 7.35e22
masas = np.array([m1, m2, m3], dtype=float)

# Parametros del problema:
G_SI = 6.67e-11
G = G_SI * 1e-9 * (86400 ** 2)

# Estado inicial del cuerpo 1 (sol)
x1 = 0
y1 = 0
z1 = 0
r1 = np.array([x1, y1, z1], dtype=float)
vx1 = 0
vy1 = 0
vz1 = 0
v1 = np.array([vx1, vy1, vz1], dtype=float)

# Estado inicial del cuerpo 2 (tierra)
x2 = 1.5e8
y2 = 0
z2 = 0
r2 = np.array([x2, y2, z2], dtype=float)
rt = np.sqrt(x2 ** 2 + y2 ** 2 + z2 ** 2)
vx2 = 0
vy2 = np.sqrt(G * m1 / rt)
vz2 = 0
v2 = np.array([vx2, vy2, vz2], dtype=float)

# Estado inicial del cuerpo 3 (luna)
x3 = x2 + 384400
y3 = 0
z3 = 0
r3 = np.array([x3, y3, z3], dtype=float)
rl = np.sqrt(x3 ** 2 + y3 ** 2 + z3 ** 2)
vx3 = 0
vy3 = np.sqrt(G * (m2 + m3) / 384400) + vy2
vz3 = 0
v3 = np.array([vx3, vy3, vz3], dtype=float)

# Parametros numericos:
h = 1e-3
T = 100
t = np.arange(0, T + h, h)
# Opcionales
dpi = 140
trail = 2000
frame_step = max(1, len(t) // 2000)
save_fig = True
animate = True

# Metodo numerico:


def aceleraciones_grav(r, eps=1e-12):
    a = np.zeros_like(r)
    for i in range(3):
        acc_i = np.zeros(3, dtype=float)
        for j in range(3):
            if i == j:
                continue
            rij = r[j] - r[i]
            d2 = np.dot(rij, rij) + eps
            inv_r3 = d2 ** (-1.5)
            acc_i += G * masas[j] * rij * inv_r3
        a[i] = acc_i
    return a


# Estados iniciales en vectores apilados
r0 = np.vstack([r1, r2, r3])
v0 = np.vstack([v1, v2, v3])

# Integración
R, V = leapfrog(r0, v0, t, aceleraciones_grav, h)

# Trayectorias por cuerpo
x1_traj, y1_traj, z1_traj = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
x2_traj, y2_traj, z2_traj = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
x3_traj, y3_traj, z3_traj = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "3cuerpos.npz")

np.savez(
    output_path,
    t=t,
    x1_traj=x1_traj, y1_traj=y1_traj, z1_traj=z1_traj,
    x2_traj=x2_traj, y2_traj=y2_traj, z2_traj=z2_traj,
    x3_traj=x3_traj, y3_traj=y3_traj, z3_traj=z3_traj,
    G=G, G_SI=G_SI, m1=m1, m2=m2, m3=m3,
    h=h, T=T,
    dpi=dpi, animate=animate, frame_step=frame_step, trail=trail,
)

print(f"Guardado en '{output_path}'")
