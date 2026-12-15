import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors
import numpy as np

# ── leer simulación ───────────────────────────────────────────
with open('convnonlineal.txt', 'r') as f:
    exec(f.read())

nframes = min(U_fd.shape[0], U_fft.shape[0])
U_fd    = U_fd[:nframes]
U_fft   = U_fft[:nframes]
t       = t[:nframes]
L_dom   = x[-1] + (x[1] - x[0])

# ── estilo ────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family"        : "serif",
    "font.serif"         : ["Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset"   : "cm",
    "axes.spines.top"    : False,
    "axes.spines.right"  : False,
    "axes.linewidth"     : 0.6,
    "xtick.direction"    : "in",
    "ytick.direction"    : "in",
    "xtick.major.size"   : 4,
    "ytick.major.size"   : 4,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "figure.dpi"         : 140,
})

DARK     = "#0D0D14"
cmap_fd  = plt.get_cmap("plasma")
cmap_fft = plt.get_cmap("cool")

# ── figura ────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 6.5), facecolor=DARK)
gs  = gridspec.GridSpec(
    2, 2,
    left=0.07, right=0.97, top=0.88, bottom=0.10,
    hspace=0.55, wspace=0.32,
    height_ratios=[3, 1],
)

ax_main = fig.add_subplot(gs[0, :])
ax_fd   = fig.add_subplot(gs[1, 0])
ax_fft  = fig.add_subplot(gs[1, 1])

for ax in (ax_main, ax_fd, ax_fft):
    ax.set_facecolor("#12121E")
    for sp in ax.spines.values():
        sp.set_color("#3A3A5C")
    ax.tick_params(colors="#AAAACC", labelsize=8)
    ax.xaxis.label.set_color("#AAAACC")
    ax.yaxis.label.set_color("#AAAACC")
    ax.grid(color="#2A2A44", linestyle=":", linewidth=0.4)

# ── títulos ───────────────────────────────────────────────────
fig.text(0.50, 0.955,
         r"Ecuación de convección no lineal 1D: $\partial_t u + u\,\partial_x u = \nu\,\partial_{xx} u$",
         ha="center", fontsize=15, color="white",
         fontweight="bold", fontfamily="serif")
fig.text(0.50, 0.915,
         rf"$\mu = {mu:.3f}$   ·   $N = {len(x)}$   ·   $L = 2\pi$   ·   "
         rf"$\Delta t = {dt:.5f}$   ·   $t_{{\max}} = {t[-1]:.1f}$",
         ha="center", fontsize=9, color="#8888BB", fontfamily="serif")

# ── cola de trazas ────────────────────────────────────────────
TRAIL = 30

def make_trail(ax, cmap):
    lc = LineCollection([], cmap=cmap, linewidth=1.0,
                        norm=mcolors.Normalize(0, 1))
    ax.add_collection(lc)
    return lc

lc_fd  = make_trail(ax_main, cmap_fd)
lc_fft = make_trail(ax_main, cmap_fft)

# líneas actuales
line_fd,  = ax_main.plot([], [], lw=2.2, color=cmap_fd(0.85),
                         solid_capstyle="round", zorder=5)
line_fft, = ax_main.plot([], [], lw=2.2, color=cmap_fft(0.6),
                         ls="--", dashes=(6, 3), solid_capstyle="round", zorder=4)

# etiquetas flotantes sobre cada curva
label_fd  = ax_main.text(0, 0, "FD",
                          fontsize=8, color=cmap_fd(0.95),
                          fontfamily="serif", zorder=6,
                          bbox=dict(fc="#0D0D14", ec="none", pad=1.5))
label_fft = ax_main.text(0, 0, "FFT / RK4",
                          fontsize=8, color=cmap_fft(0.5),
                          fontfamily="serif", zorder=6,
                          bbox=dict(fc="#0D0D14", ec="none", pad=1.5))

ax_main.set_xlim(x[0], x[-1])
ypad = 0.12
ymin = min(U_fd.min(), U_fft.min()) - ypad
ymax = max(U_fd.max(), U_fft.max()) + ypad + 0.15
ax_main.set_ylim(ymin, ymax)
ax_main.set_xlabel(r"$x$", fontsize=11)
ax_main.set_ylabel(r"$u(x,\,t)$", fontsize=11)
ax_main.set_xticks(np.linspace(0, L_dom, 5))
ax_main.set_xticklabels(
    [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"],
    color="#AAAACC", fontsize=9)

ax_main.legend(
    handles=[
        Line2D([0],[0], color=cmap_fd(0.85),  lw=2.2,
               label="Diferencias finitas"),
        Line2D([0],[0], color=cmap_fft(0.6),  lw=2.2, ls="--",
               label="Fourier / RK4"),
    ],
    loc="upper right", fontsize=9,
    facecolor="#1A1A2E", edgecolor="#3A3A5C",
    labelcolor="#DDDDFF", handlelength=2.4,
)

time_text = ax_main.text(
    0.015, 0.93, r"$t = 0.000$",
    transform=ax_main.transAxes, fontsize=11,
    va="top", color="white", fontfamily="serif",
    bbox=dict(boxstyle="round,pad=0.4", fc="#1A1A2E", ec="#4A4A7A", lw=0.8),
)

# ── paneles inferiores: norma L2 ──────────────────────────────
norm_fd  = np.array([np.sqrt(np.trapezoid(U_fd[i]**2,  x)) for i in range(nframes)])
norm_fft = np.array([np.sqrt(np.trapezoid(U_fft[i]**2, x)) for i in range(nframes)])
ymax_norm = max(norm_fd.max(), norm_fft.max()) * 1.15

for ax, norm, cmap, titulo in (
    (ax_fd,  norm_fd,  cmap_fd,  "Norma $L^2$ — FD"),
    (ax_fft, norm_fft, cmap_fft, "Norma $L^2$ — Fourier / RK4"),
):
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, ymax_norm)
    ax.set_xlabel(r"$t$", fontsize=9)
    ax.set_ylabel(r"$\|u\|_{L^2}$", fontsize=9)
    ax.set_title(titulo, fontsize=8, color="#AAAACC", pad=4)

line_norm_fd,  = ax_fd.plot([], [],  lw=1.4, color=cmap_fd(0.85))
line_norm_fft, = ax_fft.plot([], [], lw=1.4, color=cmap_fft(0.6))

# etiquetas de valor actual en paneles inferiores
val_fd  = ax_fd.text(0.97, 0.85, "",
                      transform=ax_fd.transAxes,
                      fontsize=8, color=cmap_fd(0.95),
                      ha="right", fontfamily="serif",
                      bbox=dict(fc="#12121E", ec="none", pad=1))
val_fft = ax_fft.text(0.97, 0.85, "",
                       transform=ax_fft.transAxes,
                       fontsize=8, color=cmap_fft(0.5),
                       ha="right", fontfamily="serif",
                       bbox=dict(fc="#12121E", ec="none", pad=1))

fig.text(0.02, 0.01, "Fig. 1  ·  Simulación numérica",
         fontsize=7, color="#555577", style="italic")

# ── update ────────────────────────────────────────────────────
history_fd  = []
history_fft = []

def update(frame):
    history_fd.append(U_fd[frame].copy())
    history_fft.append(U_fft[frame].copy())
    if len(history_fd)  > TRAIL: history_fd.pop(0)
    if len(history_fft) > TRAIL: history_fft.pop(0)

    n_trail = len(history_fd)

    def build_lc(history, lc):
        segs, colors = [], []
        for k, u in enumerate(history):
            alpha = (k + 1) / n_trail
            pts   = np.column_stack([x, u])
            segs.append(np.stack([pts[:-1], pts[1:]], axis=1))
            colors.extend([alpha] * (len(x) - 1))
        lc.set_segments(np.vstack(segs))
        lc.set_array(np.array(colors))

    build_lc(history_fd,  lc_fd)
    build_lc(history_fft, lc_fft)

    u_fd  = U_fd[frame]
    u_fft = U_fft[frame]

    line_fd.set_data(x, u_fd)
    line_fft.set_data(x, u_fft)

    # etiquetas flotantes: siguen el máximo de cada curva
    idx_fd  = np.argmax(u_fd)
    idx_fft = np.argmax(u_fft)
    label_fd.set_position( (x[idx_fd],  u_fd[idx_fd]  + 0.04))
    label_fft.set_position((x[idx_fft], u_fft[idx_fft] + 0.04))

    time_text.set_text(rf"$t = {t[frame]:.3f}$")

    line_norm_fd.set_data(t[:frame+1],  norm_fd[:frame+1])
    line_norm_fft.set_data(t[:frame+1], norm_fft[:frame+1])

    val_fd.set_text( rf"$\|u\|_{{L^2}} = {norm_fd[frame]:.4f}$")
    val_fft.set_text(rf"$\|u\|_{{L^2}} = {norm_fft[frame]:.4f}$")

    return (line_fd, line_fft, lc_fd, lc_fft,
            label_fd, label_fft, time_text,
            line_norm_fd, line_norm_fft,
            val_fd, val_fft)

ani = FuncAnimation(fig, update, frames=nframes,
                    interval=20, blit=True, repeat=True)

plt.show()