import os
import matplotlib.pyplot as plt
import numpy as np

# 1. Cargar el archivo Bogoliubov.npz
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.normpath(
    os.path.join(BASE_DIR, "..", "Simulation data", "Bogoliubov.npz")
)
data = np.load(file_path)

# 2. Extraer los pares (k, w) y los parametros
ks = data["ks"]
ws_sim = data["ws_sim"]
ws_teo = data["ws_teo"]

# g y n: si los guardaste en el npz se leen de ahi; si no, usa los de tu simulacion
g = float(data["g"]) if "g" in data.files else 1.0
n = float(data["n"]) if "n" in data.files else 1.0
mu = g * n
c = np.sqrt(g * n)                     # velocidad del sonido (m = 1)

# 3. Curvas teoricas en una malla fina de k (mas suaves que los pocos ks simulados)
kk = np.linspace(0, ks.max() * 1.05, 400)
ek = kk**2 / 2
w_bog = np.sqrt(ek * (ek + 2 * g * n))   # Bogoliubov
w_fonon = c * kk                         # limite k pequeno
w_libre = ek + mu                        # limite k grande (particula libre desplazada)

# 4. Graficar
plt.figure(figsize=(8, 5))
plt.plot(kk, w_bog, "b-", linewidth=2, label=r"Bogoliubov $\omega_k$")
plt.plot(kk, w_fonon, "g--", linewidth=1.5, label=r"Fonón $ck$")
plt.plot(kk, w_libre, "m--", linewidth=1.5, label=r"Partícula libre $\epsilon_k+gn$")
plt.plot(ks, ws_sim, "ro", markersize=6, label=r"Simulación $(k, \omega)$")
plt.axvline(np.sqrt(2) * c, color="gray", linestyle=":", label=r"$k\xi=1$")  # 1/xi = sqrt(2) m c

plt.ylim(0, 1.1 * ws_sim.max())
plt.xlabel(r"Momento $k$")
plt.ylabel(r"Frecuencia $\omega$")
plt.title("Espectro de Bogoliúbov")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig("plot_bogoliubov.png", dpi=120)
plt.show()
