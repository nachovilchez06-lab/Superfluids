import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.colors as mcolors
from mpl_toolkits.mplot3d import Axes3D

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "pdes")

# ── leer simulación desde .npz ───────────────────────────────────────────
data = np.load(os.path.join(DATA_DIR, "ecucalor2.npz"))
t = data["t"]
x = data["x"]
U = data["U"]

# ── Submuestreo ───────────────────────────────────────────────
N_SURF = 80
N_ANIM = 200

idx_surf = np.linspace(0, len(t) - 1, N_SURF, dtype=int)
idx_anim = np.linspace(0, len(t) - 1, N_ANIM, dtype=int)

U_surf = U[idx_surf]
t_surf = t[idx_surf]

U_anim = U[idx_anim]   # ✅ CORREGIDO
t_anim = t[idx_anim]

# ── ESTILO ────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "figure.dpi": 140,
})

DARK = "#080810"
cmap = plt.get_cmap("inferno")

u_min = U_surf.min()
u_max = U_surf.max()
u_pad = 0.06 * (u_max - u_min)
norm = mcolors.Normalize(vmin=u_min, vmax=u_max)

# ── FIGURA ────────────────────────────────────────────────────
fig = plt.figure(figsize=(11, 8), facecolor=DARK)
ax = fig.add_subplot(111, projection="3d")

ax.set_facecolor(DARK)

ax.view_init(elev=30, azim=-120)
ax.set_box_aspect((1.8, 1.2, 0.8))

# ── COLORES EJES ──────────────────────────────────────────────
ax.xaxis.label.set_color('white')
ax.yaxis.label.set_color('white')
ax.zaxis.label.set_color('white')
ax.tick_params(colors='white')

ax.xaxis.pane.set_edgecolor('white')
ax.yaxis.pane.set_edgecolor('white')
ax.zaxis.pane.set_edgecolor('white')

ax.xaxis.pane.fill = False
ax.yaxis.pane.fill = False
ax.zaxis.pane.fill = False

# ── TÍTULO ────────────────────────────────────────────────────
ax.set_title("Evolución u(x,t) — estado final", color="white", pad=20)

# ── MALLA ─────────────────────────────────────────────────────
X_grid, T_grid = np.meshgrid(x, t_surf)
face_colors = cmap(norm(U_surf))

surf = ax.plot_surface(
    X_grid, T_grid, U_surf,
    facecolors=face_colors,
    linewidth=0,
    shade=False,
    alpha=0.8
)

# ── SLICES ────────────────────────────────────────────────────
for i in range(0, len(t_surf), len(t_surf)//10):
    ax.plot(
        x,
        [t_surf[i]] * len(x),
        U_surf[i],
        color="white",
        alpha=0.15,
        lw=0.8
    )

# ── ESTADO FINAL DESTACADO ────────────────────────────────────
ax.plot(
    x,
    [t[-1]] * len(x),
    U[-1],
    color="cyan",
    lw=3
)

# ── LÍMITES ───────────────────────────────────────────────────
ax.set_xlim(x[0], x[-1])
ax.set_ylim(t_surf[0], t_surf[-1])
ax.set_zlim(u_min - u_pad, u_max + u_pad)

ax.set_xlabel("x")
ax.set_ylabel("t")
ax.set_zlabel("u(x,t)")

# ── LÍNEAS ANIMADAS ───────────────────────────────────────────
line_front, = ax.plot([], [], [], lw=3, color="white")
line_proj, = ax.plot([], [], [], lw=1, color="#5555AA", ls="--", alpha=0.6)

z_floor = u_min - u_pad

time_text = ax.text2D(
    0.02, 0.9, "",
    transform=ax.transAxes,
    color="white"
)

# ── UPDATE ────────────────────────────────────────────────────
def update(frame):
    t_now = t_anim[frame]
    u_now = U_anim[frame]

    line_front.set_data_3d(x, [t_now]*len(x), u_now)
    line_proj.set_data_3d(x, [t_now]*len(x), [z_floor]*len(x))

    time_text.set_text(f"t = {t_now:.3f}")

    return line_front, line_proj, time_text

# ── ANIMACIÓN ─────────────────────────────────────────────────
ani = animation.FuncAnimation(
    fig, update,
    frames=N_ANIM,
    interval=40,
)

plt.tight_layout()
plt.show()