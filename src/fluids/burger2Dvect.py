import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

# ═══════════════════════════════════════════════════════════════════════════
# CARGA DEL .npz generado por burgers2D.py
# ═══════════════════════════════════════════════════════════════════════════

data = np.load("burgers2D_datos.npz")

U_fd = data["U_fd"]
V_fd = data["V_fd"]

U_fft = data["U_fft"]
V_fft = data["V_fft"]

t_fd = data["t_fd"]
t_fft = data["t_fft"]

x = data["x"]
y = data["y"]

dt = data["dt"]
Nx = data["Nx"]
Ny = data["Ny"]
Lx = data["Lx"]
Ly = data["Ly"]
mu = data["mu"]
print("U_fd  shape:", U_fd.shape)
print("U_fft shape:", U_fft.shape)
print("V_fd  shape:", V_fd.shape)
print("V_fft shape:", V_fft.shape)

# Alinear al minimo de frames entre los dos metodos
nframes = min(U_fd.shape[0], U_fft.shape[0])
U_fd  = U_fd[:nframes];   V_fd  = V_fd[:nframes]
U_fft = U_fft[:nframes];  V_fft = V_fft[:nframes]
t_fd  = t_fd[:nframes]
t_fft = t_fft[:nframes]
t     = t_fft   # vector de tiempo de referencia para los ejes

L_dom  = float(x[-1]) + float(x[1] - x[0])
EXTENT = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]

# ── módulo de velocidad ───────────────────────────────────────────────────
speed_fd  = np.sqrt(U_fd**2  + V_fd**2)
speed_fft = np.sqrt(U_fft**2 + V_fft**2)

# ── métricas ──────────────────────────────────────────────────────────────
dA = float((x[1]-x[0]) * (y[1]-y[0]))

def l2(arr):
    return np.sqrt(np.sum(arr**2, axis=(1,2)) * dA)

norm_u_fd   = l2(U_fd);    norm_u_fft  = l2(U_fft)
norm_v_fd   = l2(V_fd);    norm_v_fft  = l2(V_fft)
norm_sp_fd  = l2(speed_fd); norm_sp_fft = l2(speed_fft)

err_u    = np.max(np.abs(U_fd  - U_fft),           axis=(1,2))
err_v    = np.max(np.abs(V_fd  - V_fft),           axis=(1,2))
err_linf = np.max(np.abs(speed_fd - speed_fft),    axis=(1,2))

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

CMAP_FD   = "plasma"
CMAP_FFT  = "cool"
CMAP_SP   = "inferno"
CMAP_ERR  = "hot"

COL_FD    = plt.get_cmap(CMAP_FD)(0.85)
COL_FFT   = plt.get_cmap(CMAP_FFT)(0.6)
COL_SP    = plt.get_cmap(CMAP_SP)(0.75)
COL_ERR   = "#FF6B6B"
COL_V     = "#6BFF9E"

TICKS_XY  = np.linspace(0, L_dom, 5)
LABELS_XY = [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]

# ═══════════════════════════════════════════════════════════════════════════
# FIGURA  4 filas × 3 cols
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(15, 8.5), facecolor=DARK)

gs = gridspec.GridSpec(
    4, 3,
    figure=fig,
    left=0.055, right=0.97, top=0.85, bottom=0.06,
    hspace=0.50, wspace=0.38,
    height_ratios=[2.8, 2.8, 2.8, 2.0],
)

ax_sp_fd   = fig.add_subplot(gs[0, 0]);  ax_sp_fft  = fig.add_subplot(gs[0, 1])
ax_sp_diff = fig.add_subplot(gs[0, 2])
ax_u_fd    = fig.add_subplot(gs[1, 0]);  ax_u_fft   = fig.add_subplot(gs[1, 1])
ax_u_diff  = fig.add_subplot(gs[1, 2])
ax_v_fd    = fig.add_subplot(gs[2, 0]);  ax_v_fft   = fig.add_subplot(gs[2, 1])
ax_v_diff  = fig.add_subplot(gs[2, 2])
ax_nsp     = fig.add_subplot(gs[3, 0]);  ax_nuv     = fig.add_subplot(gs[3, 1])
ax_err     = fig.add_subplot(gs[3, 2])

all_axes = (ax_sp_fd, ax_sp_fft, ax_sp_diff,
            ax_u_fd,  ax_u_fft,  ax_u_diff,
            ax_v_fd,  ax_v_fft,  ax_v_diff,
            ax_nsp,   ax_nuv,    ax_err)

for ax in all_axes:
    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_color(SPINE_COL)
    ax.tick_params(colors=TICK_COL, labelsize=7.5)
    ax.xaxis.label.set_color(TICK_COL)
    ax.yaxis.label.set_color(TICK_COL)
    ax.grid(color=GRID_COL, linestyle=":", linewidth=0.35, zorder=0)
fig.text(0.50, 0.965,
         r"Burgers 2D vectorial",
         ha="center", fontsize=15, color="white",
         fontweight="bold", fontfamily="serif")
fig.text(0.50, 0.925,
         r"$\partial_t u + u\,\partial_x u + v\,\partial_y u = \nu\nabla^2 u$",
         ha="center", fontsize=10, color="#CCCCFF",
         fontfamily="serif")
fig.text(0.50, 0.885,
         r"$\partial_t v + u\,\partial_x v + v\,\partial_y v = \nu\nabla^2 v$",
         ha="center", fontsize=10, color="#CCCCFF",
         fontfamily="serif")

fig.text(0.05, 0.92,
         rf"$N_x = N_y = {Nx}$   ·   $L = 2\pi$   ·   "
         rf"$\Delta t_{{\rm rep}} = {dt:.4f}$   ·   $t_{{\max}} = {t[-1]:.1f}$",
         ha="left", fontsize=9.5, color="#8888BB", fontfamily="serif")

def setup_2d(ax):
    ax.set_xlabel(r"$x$", fontsize=9)
    ax.set_ylabel(r"$y$", fontsize=9)
    ax.set_xticks(TICKS_XY); ax.set_xticklabels(LABELS_XY, fontsize=7, color=TICK_COL)
    ax.set_yticks(TICKS_XY); ax.set_yticklabels(LABELS_XY, fontsize=7, color=TICK_COL)

for ax in (ax_sp_fd, ax_sp_fft, ax_sp_diff,
           ax_u_fd,  ax_u_fft,  ax_u_diff,
           ax_v_fd,  ax_v_fft,  ax_v_diff):
    setup_2d(ax)

row_labels = [
    (ax_sp_fd,   r"$|\mathbf{u}|$ — FD",                            COL_SP),
    (ax_sp_fft,  r"$|\mathbf{u}|$ — Fourier/RK4",                   COL_SP),
    (ax_sp_diff, r"$||\mathbf{u}|_{\rm FD}-|\mathbf{u}|_{\rm FFT}|$", COL_ERR),
    (ax_u_fd,    r"$u$ — FD",                                        COL_FD),
    (ax_u_fft,   r"$u$ — Fourier/RK4",                               COL_FFT),
    (ax_u_diff,  r"$|u_{\rm FD}-u_{\rm FFT}|$",                      COL_ERR),
    (ax_v_fd,    r"$v$ — FD",                                        COL_V),
    (ax_v_fft,   r"$v$ — Fourier/RK4",                               COL_V),
    (ax_v_diff,  r"$|v_{\rm FD}-v_{\rm FFT}|$",                      COL_ERR),
]
for ax, title, col in row_labels:
    ax.set_title(title, fontsize=9, color=col, pad=4, fontfamily="serif")

sp_vmin  = float(min(speed_fd.min(),  speed_fft.min()))
sp_vmax  = float(max(speed_fd.max(),  speed_fft.max()))
u_vmin   = float(min(U_fd.min(),      U_fft.min()))
u_vmax   = float(max(U_fd.max(),      U_fft.max()))
v_vmin   = float(min(V_fd.min(),      V_fft.min()))
v_vmax   = float(max(V_fd.max(),      V_fft.max()))

sp_emax  = float(err_linf.max()) if err_linf.max() > 0 else 1.0
u_emax   = float(err_u.max())    if err_u.max()    > 0 else 1.0
v_emax   = float(err_v.max())    if err_v.max()    > 0 else 1.0

def make_im(ax, data, cmap, vmin, vmax):
    return ax.imshow(data.T, origin="lower", extent=EXTENT,
                     cmap=cmap, vmin=vmin, vmax=vmax,
                     aspect="auto", interpolation="bilinear")

im_sp_fd   = make_im(ax_sp_fd,   speed_fd[0],                     CMAP_SP,  sp_vmin, sp_vmax)
im_sp_fft  = make_im(ax_sp_fft,  speed_fft[0],                    CMAP_SP,  sp_vmin, sp_vmax)
im_sp_diff = make_im(ax_sp_diff, np.abs(speed_fd[0]-speed_fft[0]),CMAP_ERR, 0,       sp_emax)

im_u_fd    = make_im(ax_u_fd,    U_fd[0],                         CMAP_FD,  u_vmin, u_vmax)
im_u_fft   = make_im(ax_u_fft,   U_fft[0],                        CMAP_FFT, u_vmin, u_vmax)
im_u_diff  = make_im(ax_u_diff,  np.abs(U_fd[0]-U_fft[0]),        CMAP_ERR, 0,      u_emax)

im_v_fd    = make_im(ax_v_fd,    V_fd[0],                         "viridis", v_vmin, v_vmax)
im_v_fft   = make_im(ax_v_fft,   V_fft[0],                        "viridis", v_vmin, v_vmax)
im_v_diff  = make_im(ax_v_diff,  np.abs(V_fd[0]-V_fft[0]),        CMAP_ERR, 0,      v_emax)

def add_cbar(fig, im, ax, label):
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.yaxis.set_tick_params(color=TICK_COL, labelcolor=TICK_COL, labelsize=6.5)
    cb.set_label(label, color=TICK_COL, fontsize=7.5)
    cb.outline.set_edgecolor(SPINE_COL)

add_cbar(fig, im_sp_fd,   ax_sp_fd,   r"$|\mathbf{u}|$")
add_cbar(fig, im_sp_fft,  ax_sp_fft,  r"$|\mathbf{u}|$")
add_cbar(fig, im_sp_diff, ax_sp_diff, r"$|\Delta|\mathbf{u}||$")
add_cbar(fig, im_u_fd,    ax_u_fd,    r"$u$")
add_cbar(fig, im_u_fft,   ax_u_fft,   r"$u$")
add_cbar(fig, im_u_diff,  ax_u_diff,  r"$|\Delta u|$")
add_cbar(fig, im_v_fd,    ax_v_fd,    r"$v$")
add_cbar(fig, im_v_fft,   ax_v_fft,   r"$v$")
add_cbar(fig, im_v_diff,  ax_v_diff,  r"$|\Delta v|$")

time_text = ax_sp_fd.text(
    0.03, 0.95, r"$t = 0.000$",
    transform=ax_sp_fd.transAxes, fontsize=10,
    va="top", color="white", fontfamily="serif",
    bbox=dict(boxstyle="round,pad=0.35", fc="#1A1A2E", ec="#4A4A7A", lw=0.8),
    zorder=10,
)

# ── series temporales ──────────────────────────────────────────────────────
t_min, t_max_plot = float(t[0]), float(t[-1])

ymax_sp = max(norm_sp_fd.max(), norm_sp_fft.max()) * 1.18
ax_nsp.set_xlim(t_min, t_max_plot); ax_nsp.set_ylim(0, ymax_sp)
ax_nsp.set_xlabel(r"$t$", fontsize=9)
ax_nsp.set_ylabel(r"$\||\mathbf{u}|\|_{L^2}$", fontsize=9)
ax_nsp.set_title(r"Norma $L^2$ — módulo velocidad", fontsize=8,
                  color=TICK_COL, pad=4, fontfamily="serif")
line_sp_fd,  = ax_nsp.plot([], [], lw=1.5, color=COL_SP,  label="FD")
line_sp_fft, = ax_nsp.plot([], [], lw=1.5, color=COL_FFT, label="FFT", ls="--")
ax_nsp.legend(fontsize=7, facecolor=PANEL_BG, edgecolor=SPINE_COL,
               labelcolor=TICK_COL, loc="upper right")

ymax_uv = max(norm_u_fd.max(), norm_u_fft.max(),
              norm_v_fd.max(), norm_v_fft.max()) * 1.18
ax_nuv.set_xlim(t_min, t_max_plot); ax_nuv.set_ylim(0, ymax_uv)
ax_nuv.set_xlabel(r"$t$", fontsize=9)
ax_nuv.set_ylabel(r"$\|u\|_{L^2},\;\|v\|_{L^2}$", fontsize=9)
ax_nuv.set_title(r"Normas $L^2$ — $u$ y $v$", fontsize=8,
                  color=TICK_COL, pad=4, fontfamily="serif")
line_u_fd,  = ax_nuv.plot([], [], lw=1.4, color=COL_FD,    label=r"$u$ FD")
line_u_fft, = ax_nuv.plot([], [], lw=1.4, color=COL_FFT,   label=r"$u$ FFT",  ls="--")
line_v_fd,  = ax_nuv.plot([], [], lw=1.4, color=COL_V,     label=r"$v$ FD",   ls="-.")
line_v_fft, = ax_nuv.plot([], [], lw=1.4, color="#FFAA44", label=r"$v$ FFT",  ls=":")
ax_nuv.legend(fontsize=6.5, facecolor=PANEL_BG, edgecolor=SPINE_COL,
               labelcolor=TICK_COL, loc="upper right", ncol=2)

emax_all = max(err_linf.max(), err_u.max(), err_v.max())
ax_err.set_xlim(t_min, t_max_plot)
ax_err.set_ylim(0, emax_all * 1.18 if emax_all > 0 else 1.0)
ax_err.set_xlabel(r"$t$", fontsize=9)
ax_err.set_ylabel(r"$L^\infty$", fontsize=9)
ax_err.set_title(r"Error $L^\infty$ instantáneo", fontsize=8,
                  color=TICK_COL, pad=4, fontfamily="serif")
line_err_sp, = ax_err.plot([], [], lw=1.4, color=COL_SP, label=r"$|\mathbf{u}|$")
line_err_u,  = ax_err.plot([], [], lw=1.4, color=COL_FD, label=r"$u$",  ls="--")
line_err_v,  = ax_err.plot([], [], lw=1.4, color=COL_V,  label=r"$v$",  ls="-.")
ax_err.legend(fontsize=7, facecolor=PANEL_BG, edgecolor=SPINE_COL,
               labelcolor=TICK_COL, loc="upper left")

fig.legend(
    handles=[
        Line2D([0],[0], color=COL_FD,  lw=2.2, label="Diferencias finitas"),
        Line2D([0],[0], color=COL_FFT, lw=2.2, label="Fourier / RK4"),
        Line2D([0],[0], color=COL_ERR, lw=2.2, label=r"Error $L^\infty$"),
    ],
    loc="upper right", bbox_to_anchor=(0.97, 0.965),
    fontsize=9, facecolor="#1A1A2E", edgecolor=SPINE_COL,
    labelcolor="#DDDDFF", handlelength=2.2,
)
fig.text(0.02, 0.01,
         r"Fig. 1  ·  Burgers 2D  ·  Simulación numérica comparativa",
         fontsize=7, color="#555577", style="italic")

# ═══════════════════════════════════════════════════════════════════════════
# ANIMACIÓN
# ══════════════════════════════════
def update(frame):
    im_sp_fd.set_data(speed_fd[frame].T)
    im_sp_fft.set_data(speed_fft[frame].T)
    im_sp_diff.set_data(np.abs(speed_fd[frame] - speed_fft[frame]).T)

    im_u_fd.set_data(U_fd[frame].T)
    im_u_fft.set_data(U_fft[frame].T)
    im_u_diff.set_data(np.abs(U_fd[frame] - U_fft[frame]).T)

    im_v_fd.set_data(V_fd[frame].T)
    im_v_fft.set_data(V_fft[frame].T)
    im_v_diff.set_data(np.abs(V_fd[frame] - V_fft[frame]).T)

    time_text.set_text(rf"$t = {t[frame]:.3f}$")

    sl = slice(0, frame+1)
    line_sp_fd.set_data( t[sl], norm_sp_fd[sl])
    line_sp_fft.set_data(t[sl], norm_sp_fft[sl])
    line_u_fd.set_data(  t[sl], norm_u_fd[sl])
    line_u_fft.set_data( t[sl], norm_u_fft[sl])
    line_v_fd.set_data(  t[sl], norm_v_fd[sl])
    line_v_fft.set_data( t[sl], norm_v_fft[sl])
    line_err_sp.set_data(t[sl], err_linf[sl])
    line_err_u.set_data( t[sl], err_u[sl])
    line_err_v.set_data( t[sl], err_v[sl])

    return (im_sp_fd, im_sp_fft, im_sp_diff,
            im_u_fd,  im_u_fft,  im_u_diff,
            im_v_fd,  im_v_fft,  im_v_diff,
            time_text,
            line_sp_fd, line_sp_fft,
            line_u_fd,  line_u_fft,
            line_v_fd,  line_v_fft,
            line_err_sp, line_err_u, line_err_v)

STRIDE = max(1, nframes // 250)
ani = FuncAnimation(fig, update,
                    frames=range(0, nframes, STRIDE),
                    interval=40, blit=True, repeat=True)

plt.show() 
