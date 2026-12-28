import os
import sys

import numpy as np
import matplotlib

# ============================================================
# 0. RUTAS Y OPCIONES
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))

DATA_DIR = os.path.join(ROOT, "data", "simulation_outputs", "quantum", "superfluids_ns")
NPZ_NAME = "soliton_brillante_hydrodynamic_pypde.npz"        # archivo a leer
NPZ_FILE = os.path.join(DATA_DIR, NPZ_NAME)

FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
BASE = os.path.splitext(NPZ_NAME)[0]

FPS = 20
CORTE_X = 0.0            # posición x del corte a lo largo de y
CORTE_Y = 0.0            # posición y del corte a lo largo de x
DENSITY_STREAM = 1.2     # densidad de líneas de corriente en streamplot
MOSTRAR = True           # False en servidores sin pantalla (solo guarda archivos)

if not MOSTRAR:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.animation as animation


# ============================================================
# 1. CARGA DE DATOS (SOLO PARTE SUPERFLUIDA)
# ============================================================

def _extraer_eje_1d(d, clave, n_esperado, defecto_min=0.0, defecto_max=1.0):
    if clave in d.files:
        arr = np.asarray(d[clave], dtype=float)
        if arr.ndim == 1 and len(arr) == n_esperado:
            return arr
        if arr.ndim == 2:
            if arr.shape[0] == n_esperado:
                return arr[:, 0]
            if arr.shape[1] == n_esperado:
                return arr[0, :]
        flat = arr.ravel()
        if len(flat) == n_esperado:
            return flat
    return np.linspace(defecto_min, defecto_max, n_esperado, dtype=float)


def _extraer_escalar(d, claves, defecto=1.0):
    for k in claves:
        if k in d.files:
            arr = np.asarray(d[k], dtype=float)
            if arr.ndim == 0:
                return float(arr)
            if arr.size == 1:
                return float(arr.ravel()[0])
            return float(np.mean(arr))
    return float(defecto)


def cargar_superfluido(ruta):
    d = np.load(ruta)
    t = np.asarray(d["t"], dtype=float).ravel()
    nt = len(t)

    # Velocidad superfluida vs: admite vs (nt, 2, Nx, Ny) o vx, vy separados
    if "vs" in d.files:
        vs = np.asarray(d["vs"], dtype=float)
        vsx, vsy = vs[:, 0], vs[:, 1]
    elif "v" in d.files:
        v_raw = np.asarray(d["v"], dtype=float)
        vsx, vsy = v_raw[:, 0], v_raw[:, 1]
        vs = np.stack([vsx, vsy], axis=1)
    else:
        vsx = np.asarray(d["vx"], dtype=float)
        vsy = np.asarray(d["vy"], dtype=float)
        vs = np.stack([vsx, vsy], axis=1)

    _, nx, ny = vsx.shape
    x = _extraer_eje_1d(d, "x", nx, 0.0, 1.0)
    y = _extraer_eje_1d(d, "y", ny, 0.0, 1.0)

    rho = np.asarray(d["rho"], dtype=float) if "rho" in d.files else np.ones((nt, nx, ny), dtype=float)
    P = np.asarray(d["P"], dtype=float) if "P" in d.files else (rho - rho.mean(axis=(1, 2), keepdims=True))
    s = np.asarray(d["s"], dtype=float) if "s" in d.files else np.zeros_like(rho)
    T = np.asarray(d["T"], dtype=float) if "T" in d.files else np.zeros_like(rho)

    # Velocidad total superfluida (si rho_s existe, rho_s * vs; si no, vs)
    if "v_total" in d.files:
        v_tot = np.asarray(d["v_total"], dtype=float)
    elif "rho_s" in d.files:
        rho_s = _extraer_escalar(d, ["rho_s"], defecto=1.0)
        v_tot = np.stack([rho_s * vsx, rho_s * vsy], axis=1)
    else:
        v_tot = vs

    # Gradiente de fase / contraflujo superfluido puro (vs - mean(vs))
    if "v_sf_rel" in d.files:
        v_sf_rel = np.asarray(d["v_sf_rel"], dtype=float)
    else:
        v_sf_rel = np.stack([
            vsx - vsx.mean(axis=(1, 2), keepdims=True),
            vsy - vsy.mean(axis=(1, 2), keepdims=True),
        ], axis=1)

    if "tracer" in d.files:
        tracer = np.asarray(d["tracer"], dtype=float)
    else:
        XX, YY = np.meshgrid(x, y, indexing="ij")
        tracer = np.broadcast_to(
            np.sin(2.0 * XX) * np.cos(2.0 * YY)[None, :, :],
            (nt, nx, ny),
        ).copy()

    return x, y, t, {
        "rho": rho,
        "P": P,
        "tracer": tracer,
        "s": s,
        "T": T,
        "v_tot": v_tot,
        "vs": vs,
        "v_sf_rel": v_sf_rel,
    }


def modulo_2d(vx, vy):
    return np.sqrt(vx**2 + vy**2)


# ============================================================
# 2. DIAGRAMAS ESPACIO-TIEMPO
# ============================================================

def espaciotiempo(x, y, campos, t):
    """Diagramas espacio-tiempo en cortes x e y para densidad y |vs|."""
    ix0 = np.argmin(np.abs(x - CORTE_X))
    iy0 = np.argmin(np.abs(y - CORTE_Y))

    rho = campos["rho"]
    speed_s = modulo_2d(campos["vs"][:, 0], campos["vs"][:, 1])

    t0, t1 = t[0], t[-1]
    fig, axs = plt.subplots(2, 2, figsize=(13, 10))

    paneles = [
        (axs[0, 0], rho[:, :, iy0], [x.min(), x.max(), t0, t1], "x",
         rf"$\rho(x,t)$ en $y={y[iy0]:.2f}$", r"$\rho$"),
        (axs[0, 1], rho[:, ix0, :], [y.min(), y.max(), t0, t1], "y",
         rf"$\rho(y,t)$ en $x={x[ix0]:.2f}$", r"$\rho$"),
        (axs[1, 0], speed_s[:, :, iy0], [x.min(), x.max(), t0, t1], "x",
         rf"$|v_s|(x,t)$ en $y={y[iy0]:.2f}$", r"$|v_s|$"),
        (axs[1, 1], speed_s[:, ix0, :], [y.min(), y.max(), t0, t1], "y",
         rf"$|v_s|(y,t)$ en $x={x[ix0]:.2f}$", r"$|v_s|$"),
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
# 3. CUADRÍCULA 3x3 (SOLO PARTE SUPERFLUIDA, SIN vn)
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
    return strm


def main():
    if not os.path.isfile(NPZ_FILE):
        sys.exit(f"No existe el archivo: {NPZ_FILE}")

    x, y, t, campos = cargar_superfluido(NPZ_FILE)
    nt = len(t)
    print(f"{nt} frames | malla {len(x)}x{len(y)} | t = {t[0]:.3f} -> {t[-1]:.3f}")

    # 1) Diagramas espacio-tiempo
    espaciotiempo(x, y, campos, t)

    # 2) Animación 3x3 sin componente normal vn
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
        (axs[1, 2], "v_tot", r"Superfluid momentum / flux: $\rho_s v_s$", "jet"),
        (axs[2, 0], "vs", r"Superfluid velocity field: $v_s$", "viridis"),
        (axs[2, 1], "v_sf_rel", r"Fluctuating superfluid velocity: $v_s - \langle v_s \rangle$", "YlOrBr"),
        (axs[2, 2], "vs", r"Superfluid streamlines: $v_s$", "PiYG"),
    ]

    cbars = {}
    for ax, key, title, cmap, sym in scalar_specs:
        im = dibujar_campo_escalar(ax, x, y, campos[key][0], title, cmap, sym)
        cbars[key] = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for idx_s, (ax, key, title, cmap) in enumerate(stream_specs):
        strm = dibujar_corrientes(
            ax, x, y, campos[key][0, 0], campos[key][0, 1], title, cmap
        )
        cbars[f"stream_{idx_s}"] = fig.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.04)

    for ax in axs.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    def update(frame):
        for ax, key, title, cmap, sym in scalar_specs:
            im = dibujar_campo_escalar(ax, x, y, campos[key][frame], title, cmap, sym)
            cbars[key].update_normal(im)

        for idx_s, (ax, key, title, cmap) in enumerate(stream_specs):
            strm = dibujar_corrientes(
                ax, x, y, campos[key][frame, 0], campos[key][frame, 1], title, cmap
            )
            cbars[f"stream_{idx_s}"].update_normal(strm.lines)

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