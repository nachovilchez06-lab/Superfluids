#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ecuación del calor (1D, FFT) -- simulador con euler2 de tools.integradores.
Guarda los resultados en ecucalor2.npz para que ecucalor3D.py los visualice.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.tools.integradores import euler2

import pyfftw
import pyfftw.interfaces.numpy_fft as fftw
pyfftw.interfaces.cache.enable()

# ------------------------------
# Parametros iniciales
# ------------------------------
L = 2**5
N = 128
x = np.linspace(0, L, N, endpoint=False)
dx = L / N  # Paso espacial

kappa = 0.1  # Coeficiente difusión
dt = 1e-2  # Paso temporal que asegura estabilidad
tmax = 200  # segundos
t = np.arange(0, tmax + dt, dt)

# Condiciones iniciales:
u0 = 1 + np.sin(2 * np.pi * x / L)

# Numeros de onda
k = 2 * np.pi * fftw.fftfreq(N, d=dx)

# Derivada:
def calor(u, _t):
    u_h = fftw.fft(u)  # BC impuestas por FFT
    u_xx_h = -(k**2) * u_h
    u_xx = np.real(fftw.ifft(u_xx_h))
    return kappa * u_xx


U = euler2(calor, t, u0)
u_final = U[-1]

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "pdes")
os.makedirs(DATA_DIR, exist_ok=True)
output_path = os.path.join(DATA_DIR, "ecucalor2.npz")

np.savez(
    output_path,
    t=t,
    x=x,
    U=U,
    u_final=u_final,
    L=L,
    N=N,
    kappa=kappa,
    dt=dt,
    tmax=tmax,
)

print(f"Guardado en '{output_path}'")
