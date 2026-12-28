import os
import sys

import numpy as np
import matplotlib

# ============================================================
# 0. RUTAS Y OPCIONES
# ============================================================

PROBLEMA = 2             # 1 o 2: lee landau_normal_problema{PROBLEMA}.npz
MOSTRAR = True           # False en servidores sin pantalla (solo guarda archivos)

if not MOSTRAR:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.animation as animation

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))

DATA_DIR = os.path.join(ROOT, "data", "simulation_outputs", "quantum", "superfluids_ns")
NPZ_NAME = f"landau_normal_masa_problema{PROBLEMA}.npz"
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
# 1. CARGA Y PREPARACIÓN DE CAMPOS
# ============================================================

def _extraer_escalar(d, claves, defecto=1.0):
    for k in claves:
        if k in d.files:
            try:
                arr = np.asarray(d[k], dtype=float)
            except (ValueError, TypeError):
                continue
            if arr.ndim == 0:
                return float(arr)
            if arr.size == 1:
                return float(arr.ravel()[0])
            return float(np.mean(arr))
    return float(defecto)


def _campo_3d_o_defecto(d, claves, forma, defecto=0.0):
    for k in claves:
        if k in d.files:
            try:
                arr = np.asarray(d[k], dtype=float)
            except (ValueError, TypeError):
                continue
            if arr.shape == forma:
                return arr
            if arr.size == 1:
                return np.full(forma, float(arr.ravel()[0]), dtype=float)
    return np.full(forma, float(defecto), dtype=float)


def cargar_campos(ruta):
    d = np.load(ruta)
    x = np.asarray(d["x"], dtype=float).ravel()
    y = np.asarray(d["y"], dtype=float).ravel()
    t = np.asarray(d["t"], dtype=float)
    nt, nx, ny = len(t), len(x), len(y)
    forma_3d = (nt, nx, ny)

    # Velocidades: admite v (nt, 2, Nx, Ny) o vx, vy separados
    if "v" in d.files:
        v_raw = np.asarray(d["v"], dtype=float)
        vx, vy = v_raw[:, 0], v_raw[:, 1]
    else:
        vx = np.asarray(d["vx"], dtype=float)
        vy = np.asarray(d["vy"], dtype=float)

    vn = np.asarray(d["vn"], dtype=float) if "vn" in d.files else np.stack([vx, vy], axis=1)
    vs = np.asarray(d["vs"], dtype=float) if "vs" in d.files else np.zeros_like(vn)

    rho_n_scalar = _extraer_escalar(d, ["rho_n0", "rho_n"], defecto=1.0)
    rho_s = _extraer_escalar(d, ["rho_s"], defecto=0.0)

    if "v_total" in d.files:
        v_tot = np.asarray(d["v_total"], dtype=float)
    else:
        rho_n_arr = _campo_3d_o_defecto(d, ["rho_n"], forma_3d, defecto=rho_n_scalar)
        v_tot = np.stack([
            rho_n_arr * vn[:, 0] + rho_s * vs[:, 0],
            rho_n_arr * vn[:, 1] + rho_s * vs[:, 1],
        ], axis=1)

    v_cf = np.asarray(d["v_cf"], dtype=float) if "v_cf" in d.files else np.stack([
        vn[:, 0] - vs[:, 0],
        vn[:, 1] - vs[:, 1],
    ], axis=1)

    rho = _campo_3d_o_defecto(d, ["rho", "rho_n"], forma_3d, defecto=rho_n_scalar)
    P = _campo_3d_o_defecto(d, ["P"], forma_3d, defecto=0.0)
    if "P" not in d.files:
        P = rho - rho.mean(axis=(1, 2), keepdims=True)
    s = _campo_3d_o_defecto(d, ["s"], forma_3d, defecto=0.0)
    T = _campo_3d_o_defecto(d, ["T"], forma_3d, defecto=0.0)

    if "tracer" in d.files:
        tracer = _campo_3d_o_defecto(d, ["tracer"], forma_3d, defecto=0.0)
    else:
        XX, YY = np.meshgrid(x, y, indexing="ij")
        tracer = np.broadcast_to(
            np.sin(2.0 * XX) * np.cos(2.0 * YY)[None, :, :],
            forma_3d,
        ).copy()

    return x, y, t, {
        "rho": rho,
        "P": P,
        "tracer": tracer,
        "s": s,
        "T": T,
        "v_tot": v_tot,
        "vs": vs,
        "vn": vn,
        "v_cf": v_cf,
    }


def modulo_2d(vx, vy):
    return np.sqrt(vx**2 + vy**2)


# ============================================================
# 2. DIAGRAMAS ESPACIO-TIEMPO
# ============================================================

def espaciotiempo(x, y, campos, t):
    """Diagramas espacio-tiempo en cortes x e y."""
    ix0 = np.argmin(np.abs(x - CORTE_X))
    iy0 = np.argmin(np.abs(y - CORTE_Y))

    rho = campos["rho"]
    vx, vy = campos["v_tot"][:, 0], campos["v_tot"][:, 1]
    speed = modulo_2d(vx, vy)

    t0, t1 = t[0], t[-1]
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))

    paneles = [
        (axs[0, 0], rho[:, :, iy0], [x.min(), x.max(), t0, t1], "x",
         rf"$\rho(x,t)$ en $y={y[iy0]:.2f}$", r"$\rho$"),
        (axs[0, 1], rho[:, ix0, :], [y.min(), y.max(), t0, t1], "y",
         rf"$\rho(y,t)$ en $x={x[ix0]:.2f}$", r"$\rho$"),
        (axs[1, 0], speed[:, :, iy0], [x.min(), x.max(), t0, t1], "x",
         rf"$|v|(x,t)$ en $y={y[iy0]:.2f}$", r"$|v|$"),
        (axs[1, 1], speed[:, ix0, :], [y.min(), y.max(), t0, t1], "y",
         rf"$|v|(y,t)$ en $x={x[ix0]:.2f}$", r"$|v|$"),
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
# 3. CUADRÍCULA 3x3 TIPO SUPERFLUIDO / DOS FLUIDOS
# ============================================================

def dibujar_campo_escalar(ax, fig, x, y, arr_2d, titulo, cmap, simetrico=False):
    ax.clear()
    arr_2d = np.asarray(arr_2d, dtype=float)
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
    return im


def dibujar_corrientes(ax, x, y, vx_2d, vy_2d, titulo, cmap):
    """En matplotlib streamplot, las entradas 2D deben tener forma (Ny, Nx)."""
    ax.clear()
    u = np.asarray(vx_2d, dtype=float).T
    v = np.asarray(vy_2d, dtype=float).T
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
    return strm


def main():
    if not os.path.isfile(NPZ_FILE):
        sys.exit(f"No existe el archivo: {NPZ_FILE}")

    x, y, t, campos = cargar_campos(NPZ_FILE)
    nt = len(t)
    print(f"{nt} frames | malla {len(x)}x{len(y)} | t = {t[0]:.3f} -> {t[-1]:.3f}")

    # 1) Diagramas espacio-tiempo
    espaciotiempo(x, y, campos, t)

    # 2) Animación 3x3 similar a la imagen de referencia
    fig, axs = plt.subplots(3, 3, figsize=(16, 13))
    titulo_fig = fig.suptitle(f"t = {t[0]:.3f}")

    scalar_specs = [
        (axs[0, 0], "rho", r"Density field: $\rho$", "jet", False),
        (axs[0, 1], "P", r"Pressure difference field: $P$", "PuOr_r", True),
        (axs[0, 2], "tracer", "Tracer", "RdBu_r", True),
        (axs[1, 0], "s", r"Entropy field: $s$", "magma", False),
        (axs[1, 1], "T", r"Temperature field: $T$", "OrRd", False),
    ]
    stream_specs = [
        (axs[1, 2], "v_tot", r"Total fluid velocity field: $v$", "jet"),
        (axs[2, 0], "vs", r"Superfluid velocity field: $v_s$", "viridis"),
        (axs[2, 1], "vn", r"Normal fluid velocity field: $v_n$", "YlOrBr"),
        (axs[2, 2], "v_cf", r"Counterflow velocity field: $v_n - v_s$", "PiYG"),
    ]

    cbars = {}
    for ax, key, title, cmap, sym in scalar_specs:
        im = dibujar_campo_escalar(ax, fig, x, y, campos[key][0], title, cmap, sym)
        cbars[key] = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax, key, title, cmap in stream_specs:
        strm = dibujar_corrientes(
            ax, x, y, campos[key][0, 0], campos[key][0, 1], title, cmap
        )
        cbars[key] = fig.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.04)

    for ax in axs.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    def update(frame):
        for ax, key, title, cmap, sym in scalar_specs:
            im = dibujar_campo_escalar(ax, fig, x, y, campos[key][frame], title, cmap, sym)
            cbars[key].update_normal(im)

        for ax, key, title, cmap in stream_specs:
            strm = dibujar_corrientes(
                ax, x, y, campos[key][frame, 0], campos[key][frame, 1], title, cmap
            )
            cbars[key].update_normal(strm.lines)

        for ax in axs.ravel():
            ax.set_xlabel("x")
            ax.set_ylabel("y")

        titulo_fig.set_text(f"t = {t[frame]:.3f}")
        return []

    ani = animation.FuncAnimation(fig, update, frames=nt, interval=1000 / FPS, blit=False)

    salida = os.path.join(FIG_DIR, f"{BASE}_3x3.mp4")
    try:
        ani.save(salida, writer="ffmpeg", fps=FPS, dpi=120)
    except Exception as e:
        print("ffmpeg no disponible, guardo GIF:", e)
        salida = os.path.join(FIG_DIR, f"{BASE}_3x3.gif")
        ani.save(salida, writer="pillow", fps=FPS, dpi=80)
    print("Guardado:", salida)

    if MOSTRAR:
        plt.show()


if __name__ == "__main__":
    main()