# Espectro de Bogoliubov para un sistema de Bose-Einstein condensado
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pyfftw
from pyfftw.interfaces import numpy_fft as fftw
from src.tools.grids import Grid1D

pyfftw.interfaces.cache.enable()
pyfftw.config.NUM_THREADS = 8


def main():
  if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

  # 1. Definición de la malla de puntos en el espacio
  N = 256
  L = 20.0
  grid = Grid1D(N, -L / 2, L / 2)

  # 2. Parámetros del sistema
  n = 1.0  # Densidad de partículas
  g = 1.0  # Interacción entre partículas
  mu = g * n  # Potencial químico

  # Estado fundamental del sistema
  psi0 = np.sqrt(n) * np.ones_like(grid.x, dtype=np.complex128)
  print(
      "Norma de la función de onda inicial:",
      np.sum(np.abs(psi0) ** 2) * grid.dx,
  )

  # 3. Malla temporal
  dt = 0.003
  T = 200.0
  save_every = 20
  eps = 1e-3 * np.sqrt(n)
  num_steps = int(T / dt)
  num_save = num_steps // save_every
  dt_save = dt * save_every
  t = np.arange(num_save) * dt_save

  # Fórmula teórica de Bogoliubov
  def bogoliubov(k):
    ek = k**2 / 2.0  # hbar = 1, m = 1
    return np.sqrt(ek * (ek + 2 * g * n))

  # 4. Cálculo de frecuencia por modo (paso de Strang no lineal para GPE)
  def frecuencia_modo(m):
    k0 = 2 * np.pi * m / L
    psi_arr = (np.sqrt(n) + eps * np.cos(k0 * grid.x)).astype(np.complex128)
    print(f"Calculando modo m={m} (k0={k0:.3f})...")

    U_T = np.exp(-1j * (grid.k**2 / 2.0) * dt)

    uk = np.zeros(num_save)
    save_idx = 0

    for i in range(num_steps):
      if i % save_every == 0 and save_idx < num_save:
        delta = psi_arr * np.exp(1j * mu * t[save_idx]) - np.sqrt(n)
        uk[save_idx] = 2 * np.mean(delta.real * np.cos(k0 * grid.x))
        save_idx += 1

      psi_arr *= np.exp(-1j * (g * np.abs(psi_arr) ** 2) * (dt / 2.0))
      psi_arr = fftw.ifft(fftw.fft(psi_arr) * U_T)
      psi_arr *= np.exp(-1j * (g * np.abs(psi_arr) ** 2) * (dt / 2.0))

    pad = 16
    U = np.abs(np.fft.rfft(uk - uk.mean(), n=pad * num_save))
    w = 2 * np.pi * np.fft.rfftfreq(pad * num_save, d=dt_save)
    return k0, w[np.argmax(U)]

  # 5. Barrido de modos (corregida la lista de modos)
  modos = [1, 2, 3, 4, 6, 8, 10, 13, 16, 20, 25, 30]
  ks, ws = [0.0], [0.0]

  for m in modos:
    k0, w_sim = frecuencia_modo(m)
    ks.append(k0)
    ws.append(w_sim)
    print(
        f"m={m:2d}  k={k0:.3f}  w_sim={w_sim:.4f}  w_teo={bogoliubov(k0):.4f}"
    )

  modos_totales = np.array([0] + modos)
  ks = np.array(ks)
  ws = np.array(ws)
  w_teo_vals = bogoliubov(ks)

  # 6. Guardado de los resultados
  BASE_DIR = os.path.dirname(os.path.abspath(__file__))
  output_dir = os.path.join(BASE_DIR, "..", "Simulation data")
  os.makedirs(output_dir, exist_ok=True)
  file_path = os.path.normpath(os.path.join(output_dir, "Bogoliubov.npz"))

  print(f"Guardando datos en '{file_path}'...")
  np.savez_compressed(
      file_path,
      modos=modos_totales,
      ks=ks,
      ws_sim=ws,
      ws_teo=w_teo_vals,
      N=N,
      L=L,
      n=n,
      g=g,
      mu=mu,
      eps=eps,
      dt=dt,
      T=T,
  )
  print("¡Datos guardados!")

  


if __name__ == "__main__":
  main()
