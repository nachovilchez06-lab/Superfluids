import os
import sys

import numpy as np
import matplotlib

# ============================================================
# 0. RUTAS Y OPCIONES
# ============================================================

PROBLEMA = 2             # 1 o 2
MOSTRAR = True           # False en servidores sin pantalla (solo guarda archivos)

if not MOSTRAR:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.animation as animation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))

DATA_DIR = os.path.join(ROOT, "data", "simulation_outputs", "quantum", "superfluids_ns")
NPZ_NAME = f"landau_normal_problema{PROBLEMA}.npz"
NPZ_FILE = os.path.join(DATA_DIR, NPZ_NAME)
if not os.path.isfile(NPZ_FILE):
    NPZ_FALLBACK = os.path.join(DATA_DIR, f"landau_normal_problema{PROBLEMA}.npz")
    if os.path.isfile(NPZ_FALLBACK):
        NPZ_FILE = NPZ_FALLBACK
        NPZ_NAME = os.path.basename(NPZ_FALLBACK)

FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
BASE = os.path.splitext(NPZ_NAME)[0]

FPS = 20
CORTE_X = 0.0            # posición x del corte a lo largo de y
CORTE_Y = 0.0            # posición y del corte a lo largo de x
DENSITY_STREAM = 1.2     # densidad de líneas de corriente en streamplot


# ============================================================
# 1. CARGA Y PREPARACIÓN DE CAMPOS (PARTE NORMAL + MASA)
# ============================================================

def cargar_campos(ruta):
    d = np.load(ruta)
    x = d["x"].ravel()
    y = d["y"].ravel()
    t = d["t"]
    nt, nx, ny = len(t), len(x), len(y)

    # Velocidad de la parte normal vn: (nt, 2, Nx, Ny)
    if "v" in d.files:
        vn = d["v"]
    elif "vn" in d.files:
        vn = d["vn"]
    else:
        vn = np.stack([d["vx"], d["vy"]], axis=1)

    # Densidad normal rho_n: (nt, Nx, Ny)
    if "rho_n" in d.files and np.asarray(d["rho_n"]).ndim == 3:
        rho_n = d["rho_n"]
    elif "rho_n0" in d.files:
        rho_n = np.full((nt, nx, ny), float(d["rho_n0"]))
    elif "rho_n" in d.files:
        rho_n = np.full((nt, nx, ny), float(d["rho_n"]))
    else:
        rho_n = np.ones((nt, nx, ny), dtype=float)

    # Densidad de corriente de masa j = rho_n * vn: (nt, 2, Nx, Ny)
    if "j" in d.files:
        j = d["j"]
    else:
        j = rho_n[:, None, :, :] * vn

    # Trazador pasivo de referencia para visualizar deformación/transporte
    if "tracer" in d.files:
        tracer = d["tracer"]
    else:
        XX, YY = np.meshgrid(x, y, indexing="ij")
        tracer = np.broadcast_to(
            np.sin(2.0 * np.pi * XX) * np.cos(2.0 * np.pi * YY)[None, :, :],
            (nt, nx, ny),
        ).copy()

    return x, y, t, {
        "rho_n": rho_n,
        "vn": vn,
        "j": j,
        "tracer": tracer,
    }


def modulo_2d(vx, vy):
    return np.sqrt(vx**2 + vy**2)


# ============================================================
# 2. DIAGRAMAS ESPACIO-TIEMPO (rho_n y j)
# ============================================================

def espaciotiempo(x, y, campos, t):
    """Diagramas espacio-tiempo de rho_n y |j| en cortes x e y."""
    ix0 = np.argmin(np.abs(x - CORTE_X))
    iy0 = np.argmin(np.abs(y - CORTE_Y))

    rho_n = campos["rho_n"]
    j_mag = modulo_2d(campos["j"][:, 0], campos["j"][:, 1])

    t0, t1 = t[0], t[-1]
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))

    paneles = [
        (axs[0, 0], rho_n[:, :, iy0], [x.min(), x.max(), t0, t1], "x",
         rf"$\rho_n(x,t)$ en $y={y[iy0]:.2f}$", r"$\rho_n$"),
        (axs[0, 1], rho_n[:, ix0, :], [y.min(), y.max(), t0, t1], "y",
         rf"$\rho_n(y,t)$ en $x={x[ix0]:.2f}$", r"$\rho_n$"),
        (axs[1, 0], j_mag[:, :, iy0], [x.min(), x.max(), t0, t1], "x",
         rf"$|j|(x,t)$ en $y={y[iy0]:.2f}$", r"$|j| = \rho_n |v_n|$"),
        (axs[1, 1], j_mag[:, ix0, :], [y.min(), y.max(), t0, t1], "y",
         rf"$|j|(y,t)$ en $x={x[ix0]:.2f}$", r"$|j| = \rho_n |v_n|$"),
    ]

    for ax, datos, ext, etiqueta, titulo, cb in paneles:
        im = ax.imshow(datos, origin="lower", extent=ext, aspect="auto", cmap="viridis")
        ax.set_xlabel(etiqueta)
        ax.set_ylabel("t")
        ax.set_title(titulo)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cb)

    fig.tight_layout()
    salida = os.path.join(FIG_DIR, f"{BASE}_espaciotiempo.png")
    fig.savefig(salida, dpi=150)
    print("Guardado:", salida)
    return fig


# ============================================================
# 3. CUADRÍCULA 2x2: PARTE NORMAL Y CORRIENTE DE MASA
# ============================================================

def dibujar_campo_escalar(ax, x, y, arr_2d, titulo, cmap, simetrico=False):
    ax.clear()
    extent = [x.min(), x.max(), y.min(), y.max()]
    m = max(float(np.max(np.abs(arr_2d))), 1e-12)
    if simetrico:
        vmin, vmax = -m, m
    else:
        vmin, vmax = float(np.min(arr_2d)), float(np.max(arr_2d))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6

    im = ax.imshow(arr_2d.T, origin="lower", extent=extent, aspect="equal",
                   cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(titulo)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return im


def dibujar_corrientes(ax, x, y, vx_2d, vy_2d, titulo, cmap):
    """En matplotlib streamplot, las entradas 2D deben tener forma (Ny, Nx)."""
    ax.clear()
    u = vx_2d.T
    v = vy_2d.T
    spd = np.hypot(u, v)
    sp_max = max(float(np.max(spd)), 1e-12)
    lw = 0.8 + 1.4 * np.clip(spd / sp_max, 0.0, 1.0)

    strm = ax.streamplot(
        x, y, u, v,
        color=spd,
        cmap=cmap,
        norm=matplotlib.colors.Normalize(vmin=0.0, vmax=sp_max),
        linewidth=lw,
        density=DENSITY_STREAM,
        arrowsize=1.1,
    )
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(y.min(), y.max())
    ax.set_aspect("equal")
    ax.set_title(titulo)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return strm


def main():
    if not os.path.isfile(NPZ_FILE):
        sys.exit(f"No existe el archivo: {NPZ_FILE}")

    x, y, t, campos = cargar_campos(NPZ_FILE)
    nt = len(t)
    print(f"{nt} frames | malla {len(x)}x{len(y)} | t = {t[0]:.3f} -> {t[-1]:.3f}")

    # 1) Diagramas espacio-tiempo de densidad normal y corriente de masa
    espaciotiempo(x, y, campos, t)

    # 2) Animación 2x2 de la parte normal y densidad de corriente j = rho_n * v_n
    fig, axs = plt.subplots(2, 2, figsize=(13, 11))
    titulo_fig = fig.suptitle(f"Parte normal (Landau) — t = {t[0]:.3f}")

    scalar_specs = [
        (axs[0, 0], "rho_n", r"Densidad normal: $\rho_n$", "viridis", False),
        (axs[0, 1], "tracer", "Campo trazador de referencia", "RdBu_r", True),
    ]
    stream_specs = [
        (axs[1, 0], "vn", r"Velocidad normal: $\mathbf{v}_n$", "YlOrBr"),
        (axs[1, 1], "j", r"Corriente de masa: $\mathbf{j} = \rho_n \mathbf{v}_n$", "plasma"),
    ]

    cbars = {}
    for ax, key, title, cmap, sym in scalar_specs:
        im = dibujar_campo_escalar(ax, x, y, campos[key][0], title, cmap, sym)
        cbars[key] = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax, key, title, cmap in stream_specs:
        strm = dibujar_corrientes(
            ax, x, y, campos[key][0, 0], campos[key][0, 1], title, cmap
        )
        cbars[key] = fig.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    def update(frame):
        for ax, key, title, cmap, sym in scalar_specs:
            im = dibujar_campo_escalar(ax, x, y, campos[key][frame], title, cmap, sym)
            cbars[key].update_normal(im)

        for ax, key, title, cmap in stream_specs:
            strm = dibujar_corrientes(
                ax, x, y, campos[key][frame, 0], campos[key][frame, 1], title, cmap
            )
            cbars[key].update_normal(strm.lines)

        titulo_fig.set_text(f"Parte normal (Landau) — t = {t[frame]:.3f}")
        return []

    ani = animation.FuncAnimation(fig, update, frames=nt, interval=1000 / FPS, blit=False)

    salida = os.path.join(FIG_DIR, f"{BASE}_parte_normal.mp4")
    try:
        ani.save(salida, writer="ffmpeg", fps=FPS, dpi=120)
    except Exception as e:
        print("ffmpeg no disponible, guardo GIF:", e)
        salida = os.path.join(FIG_DIR, f"{BASE}_parte_normal.gif")
        ani.save(salida, writer="pillow", fps=FPS, dpi=80)
    print("Guardado:", salida)

    if MOSTRAR:
        plt.show()


if __name__ == "__main__":
    main()