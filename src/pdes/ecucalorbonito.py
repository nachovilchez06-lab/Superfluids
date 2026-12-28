import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d import Axes3D

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "pdes")

# ── leer simulación desde .npz ───────────────────────────────────────────
data = np.load(os.path.join(DATA_DIR, "ecucalor_diffin.npz"))
t = data["t"]
x = data["x"]
U = data["U"]


# de esos frames coger 300 repartidos uniformemente
n_frames = 300
idx      = np.linspace(0, len(t) - 1, n_frames, dtype=int)
U_anim   = U[idx]
t_anim   = t[idx]

# ── ESTILO ────────────────────────────────────────────────────────────────────
#plt.style.use("dark_background")
fig, ax = plt.subplots(figsize=(10, 5))
#fig.patch.set_facecolor("#0d0d0d")
#ax.set_facecolor("#0d0d0d")

u_min = U_anim.min()
u_max = U_anim.max()
pad   = 0.15 * (u_max - u_min) if u_max != u_min else 0.1
ax.set_ylim(u_min - pad, u_max + pad)
ax.set_xlim(x[0], x[-1])

ax.set_title("Ecuación del calor no lineal  ",
             fontsize=13)
ax.set_xlabel("x", fontsize=11, color="#aaaaaa")
ax.set_ylabel("u(x, t)", fontsize=11, color="#aaaaaa")

ax.tick_params(colors="#aaaaaa")
for spine in ax.spines.values():
    spine.set_edgecolor("#333333")

# ── LÍNEA CON GRADIENTE DE COLOR ─────────────────────────────────────────────
cmap = plt.cm.magma
norm = mcolors.Normalize(vmin=u_min, vmax=u_max)

def make_segments(x, y):
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    return np.concatenate([points[:-1], points[1:]], axis=1)

segs = make_segments(x, U_anim[0])
lc   = LineCollection(segs, cmap=cmap, norm=norm, linewidth=2.5, alpha=0.95)
lc.set_array(U_anim[0])
ax.add_collection(lc)

# Línea de brillo encima (blanca tenue) — no cambia en el update, solo la lc
line_glow, = ax.plot(x, U_anim[0], color="white", lw=0.5, alpha=0.3)

# Texto de tiempo
time_text = ax.text(0.02, 0.93, '', transform=ax.transAxes,
                    fontsize=11, color="white",
                    bbox=dict(facecolor="#222222", edgecolor="#555555",
                              boxstyle="round,pad=0.3"))

# Colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, pad=0.02)
cbar.set_label("u(x, t)", color="#aaaaaa")
cbar.ax.yaxis.set_tick_params(color="#aaaaaa")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaaaaa")

# ── UPDATE ────────────────────────────────────────────────────────────────────
def update(frame):
    y    = U_anim[frame]
    segs = make_segments(x, y)
    lc.set_segments(segs)
    lc.set_array(y)
    line_glow.set_ydata(y)
    time_text.set_text(f"t = {t_anim[frame]:.2f} s")
    return lc, line_glow, time_text

ani = animation.FuncAnimation(
    fig, update, frames=n_frames, interval=30, blit=True)


plt.tight_layout()
plt.show()
X,T=np.meshgrid(x,t)
fig,ax=plt.subplots(figsize=(10,5), subplot_kw=dict(projection="3d"))
surf=ax.plot_surface(X,T, U, cmap="magma")
fig.colorbar(surf,ax=ax,label="u(x, t)")
ax.set_title("Ecuación del calor no lineal  ", fontsize=13)
ax.set_xlabel("x", fontsize=11, color="#aaaaaa")
ax.set_ylabel("t", fontsize=11, color="#aaaaaa")
ax.set_zlabel("u(x, t)", fontsize=11, color="#aaaaaa")
plt.show()
