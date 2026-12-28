#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Modelo Kuramoto sobre red Erdős--Rényi.
Guarda los resultados en redcompleja.npz para que erdos.py los grafique.
"""
import os
import sys
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
try:
    from src.tools.integradores import rk4  # disponible si se quiere usar en lugar de solve_ivp
except Exception:
    rk4 = None

# ------------------------------
# Parametros del problema
# ------------------------------
N = 200
k = 4
sigmamax = 10  # Factor de acoplo
sigma = np.linspace(0, sigmamax, 20)  # Vector del acoplo

# Fases:
w = np.random.normal(0, 1, N)
# Condicion inicial:
theta0 = np.random.uniform(0, 2 * np.pi, N)
# Parametros temporales:
h = 0.05
T = 20
t = np.arange(0, T + h, h)


def erdos_network(N, k):
    p = k / (N - 1)
    A = (np.random.rand(N, N) < p)
    A = np.triu(A, 1)  # El k=1 asegura que la diagonal es nula
    A = A + A.T

    return A.astype(float)


def erdos(theta, A, w, sigma):
    diff = theta[None, :] - theta[:, None]  # (1,N)-(N,1)
    M = np.sin(diff)
    interaction = (A * M).sum(axis=1)

    return w + sigma * interaction


def erdos2(theta, A, w, sigma):
    s2 = np.sin(theta)
    c = np.cos(theta)
    As = A @ s2
    Ac = A @ c
    return w + sigma * (As * c - Ac * s2)


# Matriz de adyacencia:
A = erdos_network(N, k)

# Establecer todo constante menos el tiempo y theta
Rf = []  # Generar vector de resultados
for s in sigma:

    def f(t, theta):
        return erdos(theta, A, w, s)

    sol = solve_ivp(f, (0, T), theta0, t_eval=t, method="RK45")
    theta = sol.y.T
    # theta = rk4(f, t, theta0.copy(), h)
    theta = np.mod(theta, 2 * np.pi)
    Rt = np.abs(np.exp(1j * theta).sum(axis=1)) / N

    sta = len(t) // 4
    rn = Rt[-sta:].mean()
    Rf.append(rn)

Rf = np.array(Rf)

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "redcompleja.npz")

np.savez(
    output_path,
    sigma=sigma,
    Rf=Rf,
    N=N,
    k=k,
    w=w,
    theta0=theta0,
    t=t,
    A=A,
)

print(f"Guardado en '{output_path}'")
