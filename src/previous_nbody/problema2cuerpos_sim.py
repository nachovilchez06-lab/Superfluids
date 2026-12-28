#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Problema de los dos cuerpos (Sol--Tierra) -- simulador con leapfrog de tools.integradores.
Guarda los resultados en 2cuerpos.npz para que problema2cuerpos.py los grafique/anime.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.integradores import leapfrog

# ------------------------------
# PROBLEMA 2 CUERPOS
# ------------------------------
m1 = 1.989e30
m2 = 5.972e24
masas = np.array([m1, m2], dtype=float)

# Parametros del problema:
G_SI = 6.67e-11
G = G_SI * 1e-9 * (86400 ** 2)  # G para planetas visible

# Estado inicial del cuerpo 1 (sol)
x1 = 0
y1 = 0
z1 = 0
r1 = np.array([x1, y1, z1], dtype=float)
vx1 = 0
vy1 = 0
vz1 = 0

# Estado inicial del cuerpo 2 (tierra)
x2 = 1.5e8
y2 = 0
z2 = 0
r2 = np.array([x2, y2, z2], dtype=float)
r = np.sqrt(x2 ** 2 + y2 ** 2 + z2 ** 2)
vx2 = 0
vy2 = np.sqrt(m1 * G / r)
vz2 = 0

v2 = np.array([vx2, vy2, vz2], dtype=float)
v1 = -(m2 / m1) * v2  # Movimiento minimo del sol

# Parametros numericos:
h = 0.01
T = 365
t = np.arange(0, T + h, h)
# Opcionales
dpi = 140
trail = 2000
frame_step = max(1, len(t) // 2000)
save_fig = True
animate = True

# Metodo numerico:


def aceleraciones_grav(r, eps=1e-12):
    r12 = r[1] - r[0]
    d2 = np.dot(r12, r12)
    d3 = ((d2 + eps ** 2) ** 1.5)

    a1 = G * masas[1] * r12 / d3
    a2 = -G * masas[0] * r12 / d3
    return np.vstack([a1, a2])


r0 = np.vstack([r1, r2])
v0 = np.vstack([v1, v2])


R, V = leapfrog(r0, v0, t, aceleraciones_grav, h)
x1_traj, y1_traj, z1_traj = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
x2_traj, y2_traj, z2_traj = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "2cuerpos.npz")

np.savez(
    output_path,
    t=t,
    x1_traj=x1_traj, y1_traj=y1_traj, z1_traj=z1_traj,
    x2_traj=x2_traj, y2_traj=y2_traj, z2_traj=z2_traj,
    G=G, G_SI=G_SI, m1=m1, m2=m2, r=r,
    h=h, T=T,
    dpi=dpi, animate=animate, frame_step=frame_step, trail=trail,
)

print(f"Guardado en '{output_path}'")
