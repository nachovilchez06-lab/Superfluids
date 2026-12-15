import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class SpaceTimeMapAnimator1D:
    """
    Anima la construcción de un mapa espacio-tiempo |campo|(x, t) fila a fila,
    junto al perfil instantáneo.

    Parámetros
    ----------
    field : ndarray (nt, N)
        Campo complejo o real (p. ej. <psi>(x,t)). Se representa su módulo.
    times : ndarray (nt,)
    grid  : objeto con atributo .x (como Grid1D)
    theme : "dark" | "light"
    fps   : fotogramas por segundo
    max_frames : nº máximo de fotogramas (se submuestrea el tiempo)
    title : título del mapa
    cmap  : mapa de color
    ylabel: etiqueta del perfil
    """

    def __init__(self, field, times, grid, theme="dark", fps=30,
                 max_frames=300, title="", cmap="viridis",
                 ylabel=r"$|\langle\psi\rangle|$"):
        self.map = np.abs(np.asarray(field))
        self.times = np.asarray(times)
        self.x = np.asarray(grid.x)
        self.theme = theme
        self.fps = fps
        self.title = title
        self.cmap = cmap
        self.ylabel = ylabel

        nt = len(self.times)
        paso = max(1, nt // max_frames)
        self.frames = list(range(0, nt, paso))
        if self.frames[-1] != nt - 1:
            self.frames.append(nt - 1)

        self.anim = None
        self.fig = None

    def _build(self):
        style = "dark_background" if self.theme == "dark" else "default"
        bad_color = "black" if self.theme == "dark" else "white"
        x, t, M = self.x, self.times, self.map
        vmax = M.max()

        with plt.style.context(style):
            fig, (ax_p, ax_m) = plt.subplots(
                1, 2, figsize=(13, 5),
                gridspec_kw={"width_ratios": [1, 1.3]}
            )

            # Perfil instantáneo
            self._line, = ax_p.plot(x, M[0], lw=2)
            ax_p.set_xlim(x[0], x[-1])
            ax_p.set_ylim(0, 1.05 * vmax)
            ax_p.set_xlabel("x")
            ax_p.set_ylabel(self.ylabel)
            ax_p.grid(alpha=0.3)
            self._time_title = ax_p.set_title("t = 0.00")

            # Mapa que se rellena
            cmap = plt.get_cmap(self.cmap).copy()
            cmap.set_bad(bad_color)
            self._partial = np.full_like(M, np.nan)
            self._img = ax_m.imshow(
                np.ma.masked_invalid(self._partial),
                aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                extent=[x[0], x[-1], t[-1], t[0]]
            )
            line_color = "white" if self.theme == "dark" else "black"
            self._mark = ax_m.axhline(t[0], color=line_color, lw=1, ls="--")
            ax_m.set_xlabel("x")
            ax_m.set_ylabel("t")
            ax_m.set_title(self.title)
            fig.colorbar(self._img, ax=ax_m)
            fig.tight_layout()

        self.fig = fig

    def _update(self, i):
        self._partial[: i + 1] = self.map[: i + 1]
        self._partial[i + 1:] = np.nan
        self._img.set_data(np.ma.masked_invalid(self._partial))
        self._mark.set_ydata([self.times[i], self.times[i]])
        self._line.set_ydata(self.map[i])
        self._time_title.set_text(f"t = {self.times[i]:.2f}")
        return self._img, self._mark, self._line, self._time_title

    def render(self, save_path=None):
        """Construye la animación. Si save_path termina en .gif o .mp4, la guarda."""
        self._build()
        self.anim = FuncAnimation(
            self.fig, self._update, frames=self.frames,
            interval=1000 / self.fps, blit=False, repeat=False
        )
        if save_path:
            self.anim.save(save_path, fps=self.fps)
        return self.anim