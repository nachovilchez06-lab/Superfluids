#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Transformada de Fourier -- simulador (código original de transformada.txt + funciones adicionales).
Guarda los resultados en trasformada.npz para que transformada.py los grafique.
"""
import os
import numpy as np

# PyFFTW como en el código original
import pyfftw
import pyfftw.interfaces.numpy_fft as fftw
pyfftw.interfaces.cache.enable()

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)

# ------------------------------
# Dominio x común (igual que transformada.txt)
# ------------------------------
x = np.linspace(0, 1, 1024, endpoint=False)
dx = x[1] - x[0]

# ------------------------------
# Truncación de coeficientes Fourier (igual que transformada.txt)
# ------------------------------
M = 20
def trunc(fft_coeficientes, M):
    F_trunc = np.zeros_like(fft_coeficientes)
    F_trunc[:M] = fft_coeficientes[:M]
    F_trunc[-M:] = fft_coeficientes[-M:]
    return F_trunc

# ------------------------------
# FUNCIONES ORIGINALES de transformada.txt
# ------------------------------
# Función paso:
p = np.where(x < 0.5, 1.0, 0)
# Función t(x):
t = x.copy()
# Función exponencial:
e = np.exp(x)

# Transformada de Fourier normal
fft_p = fftw.fft(p)
fft_t = fftw.fft(t)
fft_e = fftw.fft(e)

# Series Fourier (truncadas)
p_fourier = np.real(fftw.ifft(trunc(fft_p, M)))
t_fourier = np.real(fftw.ifft(trunc(fft_t, M)))
e_fourier = np.real(fftw.ifft(trunc(fft_e, M)))

# ------------------------------
# FUNCIONES ADICIONALES
# ------------------------------
# Señal compuesta: dos sinusoides + ruido
signal_composed = np.sin(2 * np.pi * 1.5 * x) + 0.5 * np.sin(2 * np.pi * 4.0 * x)
signal_composed += 0.1 * np.random.default_rng(42).standard_normal(len(x))

# Exponencial decayente
signal_decay = np.exp(-0.5 * x)

# Rampa triangular
signal_triangle = np.where(x < 0.5, x, 1 - x)

# Escalón unitario (Heaviside)
signal_heaviside = np.where(x >= 0.5, 1.0, 0.0)

# ------------------------------
# Transformadas de las funciones adicionales
# ------------------------------
fft_composed = fftw.fft(signal_composed)
fft_decay = fftw.fft(signal_decay)
fft_triangle = fftw.fft(signal_triangle)
fft_heaviside = fftw.fft(signal_heaviside)

composed_fourier = np.real(fftw.ifft(trunc(fft_composed, M)))
decay_fourier = np.real(fftw.ifft(trunc(fft_decay, M)))
triangle_fourier = np.real(fftw.ifft(trunc(fft_triangle, M)))
heaviside_fourier = np.real(fftw.ifft(trunc(fft_heaviside, M)))

# ------------------------------
# Guardado en .npz (sin compresión)
# ------------------------------
output_path = os.path.join(DATA_DIR, "transformada2.npz")

np.savez(
    output_path,
    x=x,
    M=M,
    # Originales
    p=p, t=t, e=e,
    p_fourier=p_fourier, t_fourier=t_fourier, e_fourier=e_fourier,
    fft_p=fft_p, fft_t=fft_t, fft_e=fft_e,
    # Adicionales
    signal_composed=signal_composed,
    signal_decay=signal_decay,
    signal_triangle=signal_triangle,
    signal_heaviside=signal_heaviside,
    composed_fourier=composed_fourier,
    decay_fourier=decay_fourier,
    triangle_fourier=triangle_fourier,
    heaviside_fourier=heaviside_fourier,
    fft_composed=fft_composed,
    fft_decay=fft_decay,
    fft_triangle=fft_triangle,
    fft_heaviside=fft_heaviside,
    n=len(x),
)

print(f"Guardado en '{output_path}'")
