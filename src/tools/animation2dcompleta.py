import os
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def calcular_velocidad_superfluida(psi, dx, dy, dens_threshold=0.05):
    """
    Calcula dirección normalizada (ux, uy) de la velocidad superfluida
    en zonas donde la densidad supera dens_threshold * max(|psi|^2),
    evitando ruido en regiones de baja densidad.
    """
    dpsi_dy, dpsi_dx = np.gradient(psi, dy, dx)
    jx = np.imag(np.conj(psi) * dpsi_dx)
    jy = np.imag(np.conj(psi) * dpsi_dy)
    dens = np.abs(psi) ** 2
    max_dens = float(np.max(dens)) if dens.size > 0 else 0.0

    if max_dens <= 0.0:
        return np.zeros_like(jx), np.zeros_like(jy)

    mask = dens > (dens_threshold * max_dens)
    vx = np.zeros_like(jx)
    vy = np.zeros_like(jy)
    vx[mask] = jx[mask] / dens[mask]
    vy[mask] = jy[mask] / dens[mask]

    mag = np.hypot(vx, vy)
    valid = mask & (mag > 1e-12)
    ux = np.zeros_like(vx)
    uy = np.zeros_like(vy)
    ux[valid] = vx[valid] / mag[valid]
    uy[valid] = vy[valid] / mag[valid]
    return ux, uy


def _preparar_malla(x, y):
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    if x_arr.ndim == 2:
        x_1d = x_arr[:, 0]
        y_1d = y_arr[0, :]
        X, Y = x_arr, y_arr
    else:
        x_1d = x_arr
        y_1d = y_arr
        X, Y = np.meshgrid(x_1d, y_1d, indexing="ij")
    dx = float(np.abs(x_1d[1] - x_1d[0]))
    dy = float(np.abs(y_1d[1] - y_1d[0]))
    return x_1d, y_1d, X, Y, dx, dy


class DensityAnimator:
    """
    1ª ventana: animación solo de la densidad |psi|^2.
    """
    def __init__(self, psi_array, times, x, y, potential=None, grid=None,
                 theme="dark", fps=30, zoom=None, title="Densidad del vórtice"):
        self.psi_array = np.asarray(psi_array)
        self.times = np.asarray(times)
        self.potential = potential
        self.grid = grid
        self.theme = theme
        self.fps = fps
        self.zoom = zoom
        self.title = title
        self.x_1d, self.y_1d, self.X, self.Y, _, _ = _preparar_malla(x, y)

    def _dibujar_potencial(self, ax, contour_color):
        if self.potential is None or self.grid is None:
            return
        try:
            V = self.potential.evaluate(self.grid)
            V_norm = (V - V.min()) / (V.max() - V.min() + 1e-30)
            ax.contour(self.X, self.Y, V_norm, levels=5,
                       colors=contour_color, linewidths=0.8, alpha=0.65)
        except Exception:
            pass

    def run(self, output_path=None):
        bg = "#111111" if self.theme == "dark" else "white"
        contour_color = "#ffaa00" if self.theme == "dark" else "#ff4444"
        cmap = "inferno" if self.theme == "dark" else "viridis"

        with plt.style.context("dark_background" if self.theme == "dark" else "default"):
            fig, ax = plt.subplots(figsize=(8.5, 7.5), constrained_layout=True)
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)

            extent = [
                float(self.x_1d.min()), float(self.x_1d.max()),
                float(self.y_1d.min()), float(self.y_1d.max()),
            ]
            vmax_dens = float(np.max(np.abs(self.psi_array) ** 2))
            if vmax_dens <= 0.0:
                vmax_dens = 1.0

            dens_0 = np.abs(self.psi_array[0]) ** 2
            im = ax.imshow(
                dens_0.T, origin="lower", extent=extent, aspect="equal",
                cmap=cmap, interpolation="bilinear", vmin=0.0, vmax=vmax_dens,
            )
            self._dibujar_potencial(ax, contour_color)

            ax.set_title(rf"{self.title} $|\psi|^2$ | t = {self.times[0]:.4f}", fontsize=13)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            cbar = fig.colorbar(im, ax=ax, shrink=0.85)
            cbar.set_label(r"$|\psi(x,y,t)|^2$")

            if self.zoom is not None:
                ax.set_xlim(-self.zoom, self.zoom)
                ax.set_ylim(-self.zoom, self.zoom)

            def _update(frame):
                im.set_array((np.abs(self.psi_array[frame]) ** 2).T)
                ax.set_title(rf"{self.title} $|\psi|^2$ | t = {self.times[frame]:.4f}", fontsize=13)
                return [im, ax.title]

            if output_path is not None:
                anim = FuncAnimation(
                    fig, _update, frames=len(self.psi_array),
                    blit=False, interval=1000 / self.fps,
                    repeat=False, cache_frame_data=False,
                )
                anim.save(output_path, writer="ffmpeg", fps=self.fps, dpi=150)
                plt.close(fig)
                return

            plt.ion()
            plt.show(block=False)
            fig.canvas.draw()
            fig.canvas.flush_events()

            for frame in range(len(self.psi_array)):
                if not plt.fignum_exists(fig.number):
                    break
                _update(frame)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(1.0 / self.fps)

            plt.ioff()
            if plt.fignum_exists(fig.number):
                plt.show()
            plt.close(fig)


class PhaseAnimator:
    """
    2ª ventana: animación de la fase arg(psi) con flechas de velocidad superfluida.
    """
    def __init__(self, psi_array, times, x, y, theme="dark", fps=30,
                 zoom=None, arrow_step=6, quiver_scale=28.0,
                 dens_threshold=0.05, title="Fase del vórtice"):
        self.psi_array = np.asarray(psi_array)
        self.times = np.asarray(times)
        self.theme = theme
        self.fps = fps
        self.zoom = zoom
        self.arrow_step = arrow_step
        self.quiver_scale = quiver_scale
        self.dens_threshold = dens_threshold
        self.title = title
        self.x_1d, self.y_1d, _, _, self.dx, self.dy = _preparar_malla(x, y)

    def run(self, output_path=None):
        bg = "#111111" if self.theme == "dark" else "white"
        quiver_color = "white" if self.theme == "dark" else "black"

        with plt.style.context("dark_background" if self.theme == "dark" else "default"):
            fig, ax = plt.subplots(figsize=(8.5, 7.5), constrained_layout=True)
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)

            extent = [
                float(self.x_1d.min()), float(self.x_1d.max()),
                float(self.y_1d.min()), float(self.y_1d.max()),
            ]

            psi_0 = self.psi_array[0]
            fase_0 = np.angle(psi_0)
            ux_0, vy_0 = calcular_velocidad_superfluida(
                psi_0, self.dx, self.dy, self.dens_threshold
            )

            sl = slice(None, None, self.arrow_step)
            Xq, Yq = np.meshgrid(self.x_1d[sl], self.y_1d[sl], indexing="ij")

            im = ax.imshow(
                fase_0.T, origin="lower", extent=extent, aspect="equal",
                cmap="hsv", interpolation="nearest", vmin=-np.pi, vmax=np.pi,
            )
            quiver = ax.quiver(
                Xq, Yq, ux_0[sl, sl], vy_0[sl, sl],
                color=quiver_color, alpha=0.85,
                scale=self.quiver_scale, width=0.003,
                headwidth=3.5, headlength=4.5,
            )

            ax.set_title(rf"{self.title} $\arg(\psi)$ | t = {self.times[0]:.4f}", fontsize=13)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            cbar = fig.colorbar(im, ax=ax, shrink=0.85, ticks=[-np.pi, 0, np.pi])
            cbar.ax.set_yticklabels([r"$-\pi$", "0", r"$\pi$"])

            if self.zoom is not None:
                ax.set_xlim(-self.zoom, self.zoom)
                ax.set_ylim(-self.zoom, self.zoom)

            def _update(frame):
                psi = self.psi_array[frame]
                im.set_array(np.angle(psi).T)
                ux, vy = calcular_velocidad_superfluida(
                    psi, self.dx, self.dy, self.dens_threshold
                )
                quiver.set_UVC(ux[sl, sl], vy[sl, sl])
                ax.set_title(rf"{self.title} $\arg(\psi)$ | t = {self.times[frame]:.4f}", fontsize=13)
                return [im, quiver, ax.title]

            if output_path is not None:
                anim = FuncAnimation(
                    fig, _update, frames=len(self.psi_array),
                    blit=False, interval=1000 / self.fps,
                    repeat=False, cache_frame_data=False,
                )
                anim.save(output_path, writer="ffmpeg", fps=self.fps, dpi=150)
                plt.close(fig)
                return

            plt.ion()
            plt.show(block=False)
            fig.canvas.draw()
            fig.canvas.flush_events()

            for frame in range(len(self.psi_array)):
                if not plt.fignum_exists(fig.number):
                    break
                _update(frame)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(1.0 / self.fps)

            plt.ioff()
            if plt.fignum_exists(fig.number):
                plt.show()
            plt.close(fig)


class SpaceTimeAnimator:
    """
    3ª ventana: gráfica espacio-tiempo (t vs x) en y = y_cut usando colormap 'viridis'.
    """
    def __init__(self, psi_array, times, x, y, y_cut=0.0,
                 theme="dark", title="Espacio-tiempo"):
        self.psi_array = np.asarray(psi_array)
        self.times = np.asarray(times)
        self.y_cut = float(y_cut)
        self.theme = theme
        self.title = title
        self.x_1d, self.y_1d, _, _, _, _ = _preparar_malla(x, y)
        self.iy = int(np.argmin(np.abs(self.y_1d - self.y_cut)))
        self.y_real = float(self.y_1d[self.iy])

    def run(self, save_path=None):
        bg = "#111111" if self.theme == "dark" else "white"

        # psi_array tiene forma (n_snaps, Nx, Ny) -> corte en y da (n_snaps, Nx)
        corte = self.psi_array[:, :, self.iy]
        dens_xt = np.abs(corte) ** 2

        extent = [
            float(self.x_1d.min()), float(self.x_1d.max()),
            float(self.times.min()), float(self.times.max()),
        ]

        with plt.style.context("dark_background" if self.theme == "dark" else "default"):
            fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)
            fig.patch.set_facecolor(bg)
            ax.set_facecolor(bg)

            im = ax.imshow(
                dens_xt, origin="lower", extent=extent, aspect="auto",
                cmap="viridis", interpolation="bilinear",
            )
            ax.set_title(
                rf"{self.title} $|\psi(x, y={self.y_real:.2f}, t)|^2$",
                fontsize=13,
            )
            ax.set_xlabel("x")
            ax.set_ylabel("t")
            cbar = fig.colorbar(im, ax=ax, shrink=0.85)
            cbar.set_label(r"$|\psi|^2$")

            if save_path is not None:
                fig.savefig(save_path, dpi=150)

            plt.show()
            plt.close(fig)


def ejecutar_secuencia_completa(ruta_npz, zoom=20.0, y_cut=0.0, fps=30):
    data = np.load(ruta_npz)
    psi_array = data["psi_snaps"]
    times = data["t_snaps"]
    x = data["x"]
    y = data["y"]

    # 1) Densidad
    anim_dens = DensityAnimator(
        psi_array=psi_array, times=times, x=x, y=y,
        fps=fps, zoom=zoom, title="Vórtice GP"
    )
    anim_dens.run()

    # 2) Fase + flechas (se abre al cerrar la de densidad)
    anim_fase = PhaseAnimator(
        psi_array=psi_array, times=times, x=x, y=y,
        fps=fps, zoom=zoom, arrow_step=6, quiver_scale=28.0,
        title="Vórtice GP"
    )
    anim_fase.run()

    # 3) Espacio-tiempo con viridis (se abre al cerrar la de fase)
    anim_xt = SpaceTimeAnimator(
        psi_array=psi_array, times=times, x=x, y=y,
        y_cut=y_cut, title="Espacio-tiempo vórtice GP"
    )
    anim_xt.run()