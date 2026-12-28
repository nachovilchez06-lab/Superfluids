import os
import sys
import numpy as np
import matplotlib.pyplot as plt


def mostrar_densidad(x, y, rho_snaps, t_snaps, zoom=15.0, interval_ms=50):
    fig, ax = plt.subplots(figsize=(7, 6))
    extent = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]
    vmax = float(np.percentile(rho_snaps, 99.5))

    im = ax.imshow(
        rho_snaps[0].T,
        origin="lower",
        extent=extent,
        cmap="inferno",
        vmin=0.0,
        vmax=max(vmax, 1e-6),
        aspect="equal",
    )
    cbar = plt.colorbar(im, ax=ax, label=r"Densidad superfluida $\rho_s$")
    ax.set_xlim(-zoom, zoom)
    ax.set_ylim(-zoom, zoom)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    titulo = ax.set_title(f"Densidad superfluida — t = {t_snaps[0]:.2f}")

    idx = [0]
    paused = [False]

    def on_key(event):
        if event.key == " ":
            paused[0] = not paused[0]

    fig.canvas.mpl_connect("key_press_event", on_key)

    timer = fig.canvas.new_timer(interval=interval_ms)

    def actualizar():
        if not paused[0]:
            idx[0] = (idx[0] + 1) % len(t_snaps)
            im.set_data(rho_snaps[idx[0]].T)
            titulo.set_text(f"Densidad superfluida — t = {t_snaps[idx[0]]:.2f}")
            fig.canvas.draw_idle()

    timer.add_callback(actualizar)
    timer.start()
    plt.tight_layout()
    plt.show()
    timer.stop()


def mostrar_velocidad(
    x,
    y,
    rho_snaps,
    vx_snaps,
    vy_snaps,
    t_snaps,
    zoom=15.0,
    arrow_step=6,
    dens_threshold=0.15,
    interval_ms=60,
):
    fig, ax = plt.subplots(figsize=(7, 6))
    extent = [float(x.min()), float(x.max()), float(y.min()), float(y.max())]

    rapidez0 = np.hypot(vx_snaps[0], vy_snaps[0])
    vmax_r = float(np.percentile(np.hypot(vx_snaps, vy_snaps), 99.0))

    im = ax.imshow(
        rapidez0.T,
        origin="lower",
        extent=extent,
        cmap="plasma",
        vmin=0.0,
        vmax=max(vmax_r, 1e-6),
        aspect="equal",
    )
    plt.colorbar(im, ax=ax, label=r"Rapidez $|\mathbf{v}_s|$")

    xs = x[::arrow_step, ::arrow_step]
    ys = y[::arrow_step, ::arrow_step]

    def preparar_flechas(k):
        rho_k = rho_snaps[k][::arrow_step, ::arrow_step]
        vx_k = vx_snaps[k][::arrow_step, ::arrow_step]
        vy_k = vy_snaps[k][::arrow_step, ::arrow_step]
        max_rho = float(np.max(rho_snaps[k]))
        mascara = rho_k > (dens_threshold * max_rho)

        ux = np.where(mascara, vx_k, 0.0)
        uy = np.where(mascara, vy_k, 0.0)
        mag = np.hypot(ux, uy)
        norm = np.where(mag > 1e-8, mag, 1.0)
        return np.where(mag > 1e-8, ux / norm, 0.0), np.where(mag > 1e-8, uy / norm, 0.0)

    ux0, uy0 = preparar_flechas(0)
    quiver = ax.quiver(xs, ys, ux0.T, uy0.T, color="white", scale=28, width=0.003)

    ax.set_xlim(-zoom, zoom)
    ax.set_ylim(-zoom, zoom)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    titulo = ax.set_title(f"Campo de velocidad superfluida — t = {t_snaps[0]:.2f}")

    idx = [0]
    paused = [False]

    def on_key(event):
        if event.key == " ":
            paused[0] = not paused[0]

    fig.canvas.mpl_connect("key_press_event", on_key)

    timer = fig.canvas.new_timer(interval=interval_ms)

    def actualizar():
        if not paused[0]:
            idx[0] = (idx[0] + 1) % len(t_snaps)
            rk = np.hypot(vx_snaps[idx[0]], vy_snaps[idx[0]])
            im.set_data(rk.T)
            ux, uy = preparar_flechas(idx[0])
            quiver.set_UVC(ux.T, uy.T)
            titulo.set_text(f"Campo de velocidad superfluida — t = {t_snaps[idx[0]]:.2f}")
            fig.canvas.draw_idle()

    timer.add_callback(actualizar)
    timer.start()
    plt.tight_layout()
    plt.show()
    timer.stop()


def mostrar_espacio_tiempo(x, y, rho_snaps, t_snaps, x_cut=0.0, zoom=15.0):
    # x tiene forma (Nx, Ny) con indexing='ij' -> primera columna da el eje 1D en x
    x_1d = x[:, 0]
    y_1d = y[0, :]
    ix = int(np.argmin(np.abs(x_1d - x_cut)))
    x_real = float(x_1d[ix])

    # corte frente a x en cada instante: forma (n_snaps, Nx)
    corte_xt = rho_snaps[:, :, ix]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(
        corte_xt,
        origin="lower",
        aspect="auto",
        extent=[float(x_1d.min()), float(x_1d.max()), float(t_snaps[0]), float(t_snaps[-1])],
        cmap="viridis",
    )
    plt.colorbar(im, ax=ax, label=r"Densidad $\rho_s(x, y_{\mathrm{cut}}, t)$")
    ax.set_xlim(-zoom, zoom)
    ax.set_xlabel("x")
    ax.set_ylabel("t")
    ax.set_title(f"Diagrama espacio-tiempo en x ≈ {x_real:.2f}")
    plt.tight_layout()
    plt.show()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))

    DATA_DIR = os.path.join(ROOT, "data", "simulation_outputs", "quantum", "superfluids_ns")
    #NPZ_NAME = "soliton_brillante_ns.npz"        # archivo a leer
    NPZ_NAME="superfluidvortices_NS_pypde.npz"
    default_path = os.path.join(DATA_DIR, NPZ_NAME)

    FIG_DIR = os.path.join(SCRIPT_DIR, "figures")
    os.makedirs(FIG_DIR, exist_ok=True)
    
    #default_path = os.path.join(base_dir, "dipolo_hidro2d.npz")
    file_path = sys.argv[1] if len(sys.argv) > 1 else default_path

    if not os.path.exists(file_path):
        print(f"No se encontró el archivo: {file_path}")
        return

    data = np.load(file_path)
    x = data["x"]
    y = data["y"]
    t_snaps = data["t_snaps"]
    rho_snaps = data["rho_snaps"]
    vx_snaps = data["vx_snaps"]
    vy_snaps = data["vy_snaps"]

    # Secuencia de ventanas de una en una (barra espaciadora para pausar/reanudar)
    mostrar_densidad(x, y, rho_snaps, t_snaps, zoom=30.0, interval_ms=50)
    mostrar_velocidad(x, y, rho_snaps, vx_snaps, vy_snaps, t_snaps, zoom=15.0, arrow_step=6)
    mostrar_espacio_tiempo(x, y, rho_snaps, t_snaps, x_cut=0.0, zoom=15.0)


if __name__ == "__main__":
    main()