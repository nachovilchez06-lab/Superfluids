# =============================================================================
# Simulación: Solitón oscuro, libre
# Lee el .npz guardado por la integración y anima |ψ|^2 vs x
# Además muestra gráficas espacio-tiempo de |ψ|² y fase
# =============================================================================
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation

# -----------------------------------------------------------
# Lectura del npz
# -----------------------------------------------------------


print(os.getcwd())

print(os.listdir(".."))
print(os.listdir("../.."))
ruta_carpeta = os.path.join("..", "..", "Simulation data")

print(os.listdir(ruta_carpeta))
print(os.getcwd())
ruta = os.path.join("..","..", "Simulation data", "schro_oscuro_v2.0_g2.0_libre_strang.npz")
print(os.path.abspath(ruta))
print(os.path.exists(ruta))
d = np.load(ruta)
print(os.path.abspath(ruta))
print(os.path.exists(ruta))
x, t, psi, V = d["x"], d["t"], d["psi"], d["V"]
g, L = float(d["g"]), float(d["L"])
n = min(len(t), len(psi))                  # por si t y psi difieren en un frame
t, psi = t[:n], psi[:n]
rho = np.abs(psi)**2  # Densidad de probabilidad
phase = np.angle(psi)  # Fase de la función de onda
print(f"Leído {ruta}: {n} frames | g = {g} | N = {len(x)} | T = {t[-1]:.3f}")

# ==========================================================================
# ANIMACIÓN PRINCIPAL: Densidad de probabilidad |ψ|² vs x (animada)
# ==========================================================================
print("\nGenerando animación de densidad de probabilidad...")

# Configuración de estilo para animación
plt.style.use("dark_background")
plt.rcParams.update({
    "figure.facecolor": "#0b0b12",
    "axes.facecolor": "#0b0b12",
    "savefig.facecolor": "#0b0b12",
    "grid.color": "#333344"
})

FPS = 20
STEP = 1
GUARDAR = False

# Figura para la animación de |ψ|²
fig_anim = plt.figure(figsize=(10, 6))
ax_anim = fig_anim.add_subplot(111)
ymax_rho = 1.15 * rho.max()
ax_anim.set_xlim(x[0], x[-1])
ax_anim.set_ylim(0, ymax_rho)
ax_anim.set_xlabel("x", fontsize=12)
ax_anim.set_ylabel(r"$|\psi(x,t)|^2$", fontsize=12)
ax_anim.grid(True, alpha=0.3)

# Elementos de la animación
ax_anim.plot(x, rho[0], "--", color="cyan", lw=1.5, alpha=0.8, label="t=0")
linea_anim, = ax_anim.plot([], [], color="#00ff00", lw=2.5, label=r"$|\psi|^2$")
relleno_anim = [None]
ax_anim.legend(loc="upper right")
titulo_anim = ax_anim.set_title("")

def animar_densidad(frame_idx):
    """Actualiza la animación de densidad de probabilidad"""
    i = frame_idx * STEP
    linea_anim.set_data(x, rho[i])

    if relleno_anim[0] is not None:
        relleno_anim[0].remove()
    relleno_anim[0] = ax_anim.fill_between(x, rho[i], color="#00ff00", alpha=0.4)

    titulo_anim.set_text(f"Solitón oscuro libre\n"
                        f"Densidad de probabilidad |ψ|² vs x\n"
                        f"g = {g:.3f} | t = {t[i]:.3f}")
    return linea_anim,

# Crear animación
frames_anim = range(0, n // STEP, 1)
ani = animation.FuncAnimation(fig_anim, animar_densidad, frames=frames_anim,
                              interval=1000/FPS, blit=False, repeat=True)

if GUARDAR:
    base_anim = "schrooscuro_libre_densidad"
    if animation.writers.is_available("ffmpeg"):
        ani.save(base_anim + ".mp4", writer="ffmpeg", fps=FPS, dpi=150)
    else:
        ani.save(base_anim + ".gif", writer="pillow", fps=FPS, dpi=100)
    print(f"Animación guardada: {base_anim}")

# ==========================================================================
# VISUALIZACIÓN ESTÁTICA: Gráficas espacio-tiempo
# ==========================================================================
print("Generando gráficas espacio-tiempo...")

fig_static = plt.figure(figsize=(12, 10))
fig_static.suptitle(f"Solitón oscuro libre (g = {g:.3f}) - Análisis espacio-tiempo",
                    fontsize=16, fontweight='bold')

# Subplot 1: |ψ|² espacio-tiempo
ax1 = fig_static.add_subplot(2, 1, 1)
T, X = np.meshgrid(t, x, indexing='ij')
im1 = ax1.pcolormesh(T, X, rho, shading='auto', cmap='hot',
                     vmin=0, vmax=rho.max()*1.2)
ax1.set_ylabel('x', fontsize=12)
ax1.set_title('Densidad de probabilidad |ψ|²', fontsize=14, fontweight='bold')
cbar1 = plt.colorbar(im1, ax=ax1)
cbar1.set_label(r'$|\psi|^2$', fontsize=12)

# Subplot 2: Fase espacio-tiempo
ax2 = fig_static.add_subplot(2, 1, 2)
im2 = ax2.pcolormesh(T, X, phase, shading='auto', cmap='hsv',
                     vmin=-np.pi, vmax=np.pi)
ax2.set_xlabel('t', fontsize=12)
ax2.set_ylabel('x', fontsize=12)
ax2.set_title('Fase de ψ (radianes)', fontsize=14, fontweight='bold')
cbar2 = plt.colorbar(im2, ax=ax2)
cbar2.set_label('Fase de ψ', fontsize=12)

plt.tight_layout()

# ==========================================================================
# MOSTRAR TODO
# ==========================================================================
print("\n=== VISUALIZACIONES LISTAS ===")
print("1. Ventana de animación: |psi|^2 vs x (temporal)")
print("2. Ventana estática: Gráficas espacio-tiempo de |psi|^2 y fase")
print("\nCierra las ventanas para terminar el programa.\n")

# Mostrar ambas figuras
plt.show()

# Mensaje final informativo
print("Visualizacion completada.")
print("- Animacion muestra evolucion temporal de |psi|^2 en posicion x")
print("- Grafica superior: |psi|^2 espacio-tiempo (coloresHot = alta densidad)")
print("- Grafica inferior: Fase espacio-tiempo (coloresHSV = ciclo de fase -pi a pi)")
print("- El soliton oscuro mantiene su forma mientras se propaga")