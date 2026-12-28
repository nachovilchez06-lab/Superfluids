import matplotlib.pyplot as plt
import numpy as np
import os
import sys

#No tocar este espacio,funciona y no se porque al marcar variables como desconocidas

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
os.makedirs(DATA_DIR, exist_ok=True)

sys.path.insert(0, ROOT_DIR)
from src.tools.integradores import rk4


# ============================================================
#  SIMULACIÓN CON RK4 (genera y guarda armonico.npz)
# ============================================================
k = 1.0          # constante de resorte (N/m)
m = 1.0          # masa (kg)
w = np.sqrt(k / m)

x0 = 1.0         # posición inicial (m)
v0 = 0.0         # velocidad inicial (m/s)
T = 50.0         # tiempo total (s)
dt = 0.01
n = int(T / dt)
t = np.linspace(0, T, n + 1)

def f_armonico(state, _t):
    x_i, v_i = state
    return np.array([v_i, -k * x_i / m])

y0 = np.array([x0, v0], dtype=float)
tray = rk4(f_armonico, t, y0, dt)

x = tray[:, 0]
v = tray[:, 1]
a = -k * x / m

# Solución de referencia
xr = x0 * np.cos(w * t)
vr = -x0 * w * np.sin(w * t)
ar = -x0 * w**2 * np.cos(w * t)

# Guardar en .npz (sin compresión)
output_path = os.path.join(DATA_DIR, "armonico.npz")
np.savez(
    output_path,
    t=t,
    x=x, v=v, a=a,
    xr=xr, vr=vr, ar=ar,
    k=k, m=m, w=w, x0=x0, v0=v0, T=T, dt=dt
)

print(f"Guardado en '{output_path}'")

# Cargar para graficar (mismos datos que se acabaron de guardar)
data = np.load(output_path)
t = data["t"]
x = data["x"]
v = data["v"]
a = data["a"]
xr = data["xr"]
vr = data["vr"]
ar = data["ar"]


# 4) Gráficas
plt.figure(figsize=(8, 8))
# Grafica del espacio
plt.subplot(2, 2, 1)
plt.plot(t, xr, alpha=0.9, label='RK4')
plt.plot(t, x, alpha=0.9, label='Euler', color='orange', linestyle='--')
plt.xlabel('Tiempo t [s]')
plt.ylabel('Posición x(t) [m]')
plt.title('Posición vs tiempo')
plt.legend(); plt.grid(True, ls=':')

plt.subplot(2, 2, 2)
plt.plot(t, vr, alpha=0.9, label='RK4')
plt.plot(t, v, alpha=0.9, label='Euler', color='orange', linestyle='--')
plt.xlabel('Tiempo t [s]')
plt.ylabel('Velocidad v(t) [m/s]')
plt.title('Velocidad vs tiempo')
plt.legend(); plt.grid(True, ls=':')

plt.subplot(2, 2, 3)
plt.plot(t, ar, alpha=0.9, label='RK4')
plt.plot(t, a, alpha=0.9, label='Euler', color='orange', linestyle='--')
plt.xlabel('Tiempo t [s]')
plt.ylabel('Aceleración a(t) [m/s²]')
plt.title('Aceleración vs tiempo')
plt.legend(); plt.grid(True, ls=':')

plt.tight_layout()
plt.show()


# ============================================================
#  ANIMACIÓN: evolución temporal del oscilador armónico
# ============================================================
from matplotlib.animation import FuncAnimation

fig_anim = plt.figure(figsize=(10, 4))

# Subplot 1: movimiento físico de la masa sobre el resorte
ax1 = fig_anim.add_subplot(1, 2, 1)
ax1.set_xlim(-1.5, 1.5)
ax1.set_ylim(-0.5, 0.5)
ax1.set_xlabel('Posición x [m]')
ax1.set_title('Evolución temporal - Movimiento del oscilador')
ax1.grid(True, ls=':')
# Base fija y resorte (línea horizontal)
ax1.plot([-1.2, 1.2], [0, 0], 'k-', lw=2)
# Punto de la masa
mass_point, = ax1.plot([], [], 'o', ms=20, color='C0', alpha=0.9)
# Línea que indica posición actual
pos_line, = ax1.plot([], [], 'r-', lw=2, alpha=0.7)
time_txt = ax1.text(0.02, 0.90, '', transform=ax1.transAxes, fontsize=10)

# Subplot 2: posición vs tiempo en tiempo real
ax2 = fig_anim.add_subplot(1, 2, 2)
ax2.set_xlim(0, T)
ax2.set_ylim(min(x.min(), xr.min()) - 0.2, max(x.max(), xr.max()) + 0.2)
ax2.set_xlabel('Tiempo t [s]')
ax2.set_ylabel('Posición x [m]')
ax2.set_title('Posición vs tiempo (evolución)')
ax2.grid(True, ls=':')
ax2.plot(t, xr, 'k--', lw=1, alpha=0.5, label='Referencia')
line_pos, = ax2.plot([], [], 'C1-', lw=2, label='RK4')
ax2.legend()

frame_step = max(1, n // 500)  # máximo 500 frames
idxs = np.arange(0, n + 1, frame_step)


def init():
    mass_point.set_data([], [])
    pos_line.set_data([], [])
    time_txt.set_text('')
    line_pos.set_data([], [])
    return mass_point, pos_line, time_txt, line_pos


def update(i):
    j = idxs[i]
    xi = x[j]
    ti = t[j]
    # Masa en su posición actual sobre el resorte
    mass_point.set_data([xi], [0])
    # Línea desde la base hasta la masa (visual del resorte/posición)
    pos_line.set_data([0, xi], [0, 0])
    time_txt.set_text(f't = {ti:.2f} s')
    # Curva de posición vs tiempo hasta el instante actual
    line_pos.set_data(t[:j], x[:j])
    return mass_point, pos_line, time_txt, line_pos


ani = FuncAnimation(fig_anim, update, frames=len(idxs),
                    init_func=init, interval=20, blit=False)

plt.show()
