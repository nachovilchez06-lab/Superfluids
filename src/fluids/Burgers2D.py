import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

# ═══════════════════════════════════════════════════════════════════════════
# LEER  –  exec inyecta: U_fd, U_fft, t, x, y, c, dt, Nx, Ny, L
# ═══════════════════════════════════════════════════════════════════════════
exec(open("burgers2D.txt").read())

print("U_fd  shape:", U_fd.shape)
print("U_fft shape:", U_fft.shape)

nframes = min(U_fd.shape[0], U_fft.shape[0])
U_fd   = U_fd[:nframes]
U_fft  = U_fft[:nframes]
t      = t[:nframes]

L_dom  = x[-1] + (x[1] - x[0])
EXTENT = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]

# ── métricas ──────────────────────────────────────────────────────────────
dA       = (x[1] - x[0]) * (y[1] - y[0])
norm_fd  = np.sqrt(np.sum(U_fd**2,  axis=(1, 2)) * dA)
norm_fft = np.sqrt(np.sum(U_fft**2, axis=(1, 2)) * dA)
err_linf = np.max(np.abs(U_fd - U_fft), axis=(1, 2))

# ═══════════════════════════════════════════════════════════════════════════
# ESTILO
# ═══════════════════════════════════════════════════════════════════════════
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
    "figure.dpi"         : 130,
})

DARK      = "#0D0D14"
PANEL_BG  = "#12121E"
GRID_COL  = "#2A2A44"
TICK_COL  = "#AAAACC"
SPINE_COL = "#3A3A5C"

CMAP_FD  = "plasma"
CMAP_FFT = "cool"
COL_FD   = plt.get_cmap(CMAP_FD)(0.85)
COL_FFT  = plt.get_cmap(CMAP_FFT)(0.6)
COL_ERR  = "#FF6B6B"

TICKS_XY  = np.linspace(0, L_dom, 5)
LABELS_XY = [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]

# ═══════════════════════════════════════════════════════════════════════════
# FIGURA  2×3
#   fila 0: [campo FD]   [campo FFT]   [|FD − FFT|]
#   fila 1: [norma FD]   [norma FFT]   [error L∞(t)]
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(15, 7.5), facecolor=DARK)

gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    left=0.055, right=0.97, top=0.87, bottom=0.09,
    hspace=0.52, wspace=0.38,
    height_ratios=[3.2, 1.8],
)

ax_fd   = fig.add_subplot(gs[0, 0])
ax_fft  = fig.add_subplot(gs[0, 1])
ax_diff = fig.add_subplot(gs[0, 2])
ax_nfd  = fig.add_subplot(gs[1, 0])
ax_nfft = fig.add_subplot(gs[1, 1])
ax_err  = fig.add_subplot(gs[1, 2])

for ax in (ax_fd, ax_fft, ax_diff, ax_nfd, ax_nfft, ax_err):
    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_color(SPINE_COL)
    ax.tick_params(colors=TICK_COL, labelsize=8)
    ax.xaxis.label.set_color(TICK_COL)
    ax.yaxis.label.set_color(TICK_COL)
    ax.grid(color=GRID_COL, linestyle=":", linewidth=0.35, zorder=0)

# ── títulos globales ───────────────────────────────────────────────────────
fig.text(0.50, 0.955,
         r"Burgers 2D: $\partial_t u + u\partial_x u + u\partial_y u = \nu\,(\partial_x^2 u + \partial_y^2 u)$",
         ha="center", fontsize=15, color="white",
         fontweight="bold", fontfamily="serif")
fig.text(0.50, 0.912,
         rf"$\nu = {mu:.3f}$   ·   $N_x = N_y = {Nx}$   ·   "
         rf"$L = 2\pi$   ·   $\Delta t = {dt:.4f}$   ·   "
         rf"$t_{{\max}} = {t[-1]:.1f}$",
         ha="center", fontsize=9.5, color="#8888BB", fontfamily="serif")

# ── títulos campos 2D ─────────────────────────────────────────────────────
for ax, title, col in (
    (ax_fd,   "Diferencias Finitas",              COL_FD),
    (ax_fft,  "Fourier / RK4",                    COL_FFT),
    (ax_diff, r"$|u_{\rm FD} - u_{\rm FFT}|$",    COL_ERR),
):
    ax.set_title(title, fontsize=10, color=col, pad=5, fontfamily="serif")
    ax.set_xlabel(r"$x$", fontsize=10)
    ax.set_ylabel(r"$y$", fontsize=10)
    ax.set_xticks(TICKS_XY);  ax.set_xticklabels(LABELS_XY, fontsize=7.5, color=TICK_COL)
    ax.set_yticks(TICKS_XY);  ax.set_yticklabels(LABELS_XY, fontsize=7.5, color=TICK_COL)

# ── imágenes iniciales ─────────────────────────────────────────────────────
vmin     = float(min(U_fd.min(), U_fft.min()))
vmax     = float(max(U_fd.max(), U_fft.max()))
err_vmax = float(err_linf.max()) if err_linf.max() > 0 else 1.0

im_fd   = ax_fd.imshow(U_fd[0],  origin="lower", extent=EXTENT,
                        cmap=CMAP_FD,  vmin=vmin, vmax=vmax,
                        aspect="auto", interpolation="bilinear")
im_fft  = ax_fft.imshow(U_fft[0], origin="lower", extent=EXTENT,
                         cmap=CMAP_FFT, vmin=vmin, vmax=vmax,
                         aspect="auto", interpolation="bilinear")
im_diff = ax_diff.imshow(np.abs(U_fd[0] - U_fft[0]), origin="lower", extent=EXTENT,
                          cmap="hot", vmin=0, vmax=err_vmax,
                          aspect="auto", interpolation="bilinear")

# ── colorbars ──────────────────────────────────────────────────────────────
def add_cbar(fig, im, ax, label):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.yaxis.set_tick_params(color=TICK_COL, labelcolor=TICK_COL, labelsize=7)
    cb.set_label(label, color=TICK_COL, fontsize=8)
    cb.outline.set_edgecolor(SPINE_COL)

add_cbar(fig, im_fd,   ax_fd,   r"$u$")
add_cbar(fig, im_fft,  ax_fft,  r"$u$")
add_cbar(fig, im_diff, ax_diff, r"$|\Delta u|$")

# ── etiqueta de tiempo ─────────────────────────────────────────────────────
time_text = ax_fd.text(
    0.03, 0.95, r"$t = 0.000$",
    transform=ax_fd.transAxes, fontsize=11,
    va="top", color="white", fontfamily="serif",
    bbox=dict(boxstyle="round,pad=0.35", fc="#1A1A2E", ec="#4A4A7A", lw=0.8),
    zorder=10,
)

# ── normas L² ─────────────────────────────────────────────────────────────
ymax_norm = max(norm_fd.max(), norm_fft.max()) * 1.18

for ax, norm, col, title in (
    (ax_nfd,  norm_fd,  COL_FD,  r"Norma $L^2$ — FD"),
    (ax_nfft, norm_fft, COL_FFT, r"Norma $L^2$ — Fourier / RK4"),
):
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(0, ymax_norm)
    ax.set_xlabel(r"$t$", fontsize=9)
    ax.set_ylabel(r"$\|u\|_{L^2}$", fontsize=9)
    ax.set_title(title, fontsize=8, color=TICK_COL, pad=4, fontfamily="serif")

line_nfd,  = ax_nfd.plot( [], [], lw=1.5, color=COL_FD)
line_nfft, = ax_nfft.plot([], [], lw=1.5, color=COL_FFT)

val_nfd  = ax_nfd.text(0.97, 0.83, "", transform=ax_nfd.transAxes,
                        fontsize=8, color=COL_FD, ha="right",
                        bbox=dict(fc=PANEL_BG, ec="none", pad=1))
val_nfft = ax_nfft.text(0.97, 0.83, "", transform=ax_nfft.transAxes,
                         fontsize=8, color=COL_FFT, ha="right",
                         bbox=dict(fc=PANEL_BG, ec="none", pad=1))

# ── error L∞(t) ───────────────────────────────────────────────────────────
ax_err.set_xlim(t[0], t[-1])
ax_err.set_ylim(0, err_linf.max() * 1.18 if err_linf.max() > 0 else 1.0)
ax_err.set_xlabel(r"$t$", fontsize=9)
ax_err.set_ylabel(r"$\|u_{\rm FD}-u_{\rm FFT}\|_\infty$", fontsize=8)
ax_err.set_title(r"Error $L^\infty$ instantáneo", fontsize=8,
                  color=TICK_COL, pad=4, fontfamily="serif")

line_err, = ax_err.plot([], [], lw=1.5, color=COL_ERR)
val_err   = ax_err.text(0.97, 0.83, "", transform=ax_err.transAxes,
                         fontsize=8, color=COL_ERR, ha="right",
                         bbox=dict(fc=PANEL_BG, ec="none", pad=1))

# ── leyenda global ─────────────────────────────────────────────────────────
fig.legend(
    handles=[
        Line2D([0],[0], color=COL_FD,  lw=2.2, label="Diferencias finitas"),
        Line2D([0],[0], color=COL_FFT, lw=2.2, label="Fourier / RK4"),
        Line2D([0],[0], color=COL_ERR, lw=2.2, label=r"Error $L^\infty$"),
    ],
    loc="upper right", bbox_to_anchor=(0.97, 0.97),
    fontsize=9, facecolor="#1A1A2E", edgecolor=SPINE_COL,
    labelcolor="#DDDDFF", handlelength=2.2,
)

fig.text(0.02, 0.01,
         r"Fig. 1  ·  Burgers 2D  ·  Simulación numérica comparativa",
         fontsize=7, color="#555577", style="italic")

# ═══════════════════════════════════════════════════════════════════════════
# ANIMACIÓN  –  solo set_data(), cero cálculo
# ═══════════════════════════════════════════════════════════════════════════
def update(frame):
    im_fd.set_data(U_fd[frame])
    im_fft.set_data(U_fft[frame])
    im_diff.set_data(np.abs(U_fd[frame] - U_fft[frame]))

    time_text.set_text(rf"$t = {t[frame]:.3f}$")

    line_nfd.set_data( t[:frame+1], norm_fd[:frame+1])
    line_nfft.set_data(t[:frame+1], norm_fft[:frame+1])
    val_nfd.set_text( rf"$\|u\|_{{L^2}} = {norm_fd[frame]:.4f}$")
    val_nfft.set_text(rf"$\|u\|_{{L^2}} = {norm_fft[frame]:.4f}$")

    line_err.set_data(t[:frame+1], err_linf[:frame+1])
    val_err.set_text(rf"$\|e\|_\infty = {err_linf[frame]:.5f}$")

    return (im_fd, im_fft, im_diff,
            time_text,
            line_nfd, line_nfft,
            val_nfd,  val_nfft,
            line_err, val_err)

STRIDE = max(1, nframes // 250)
ani = FuncAnimation(fig, update,
                    frames=range(0, nframes, STRIDE),
                    interval=40, blit=True, repeat=True)

plt.show()