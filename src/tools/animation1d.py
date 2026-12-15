# Visualizacion del soliton con ruido en 1D: animacion, promedio y factor de estructura
#
# El .npz debe contener:
#   psi   (n_inst, N)  una realizacion psi_r(x,t)
#   times (n_inst,)    tiempos
#   L                  longitud de la caja
#   prom  (n_inst, N)  promedio <psi>(x,t) sobre las R realizaciones
#   Sk    (n_inst, N)  factor de estructura S_k(t)
#   k     (N,)         numeros de onda

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


class WavePacketAnimator1D:
    """
    Animador para visualización de simulaciones 1D.
    El título y el zoom se eligen al instanciar, así cada simulación puede tener los suyos.
    """
    def __init__(self, wf_series, times, grid, potential=None,
                 theme='dark', log_scale=False, fps=30,
                 title="Evolución del solitón", show_time=True, zoom=None):
        self.wf_series = wf_series
        self.times = times
        self.grid = grid
        self.potential = potential
        self.theme = theme
        self.log_scale = log_scale
        self.fps = fps
        self.title = title
        self.show_time = show_time   # añade " | t = ..." al título
        self.zoom = zoom             # semiancho de la ventana visible (None = dominio completo)

        self.fig = None
        self.ax = None
        self.line = None
        self.title_obj = None
        self.anim = None

    def _make_title(self, frame):
        if self.show_time:
            return f'{self.title} | t = {self.times[frame]:.4f}'
        return self.title
    def render(self, output_path=None, fmt=None):
            # Estilo visual
            cmap = 'inferno' if self.theme == 'dark' else 'viridis'
            bg = '#111111' if self.theme == 'dark' else 'white'
            plt.style.use("dark_background" if self.theme == 'dark' else "default")
    

            self.fig, self.ax = plt.subplots(figsize=(9, 8))
            self.fig.patch.set_facecolor(bg)
            self.ax.set_facecolor(bg)

        # Escala global
            global_max = np.max([np.max(np.abs(wf.psi)**2) for wf in self.wf_series])

            all_mins = []
            for wf in self.wf_series:
                dens = np.abs(wf.psi)**2
                pos_dens = dens[dens > 0]
                if len(pos_dens) > 0:
                    all_mins.append(np.min(pos_dens))

            global_min = np.min(all_mins) if all_mins else 1e-6
            global_min = max(global_max * 1e-6, global_min) if global_max > 0 else 1e-6

        # Densidad inicial
            density_init = np.abs(self.wf_series[0].psi)**2
            x = self.grid.x

        # Potencial (si existe y no es constante)
            if self.potential is not None:
                try:
                    V = self.potential.evaluate(self.grid)
                    V_norm = (V - V.min()) / (V.max() - V.min() + 1e-30)
                    contour_color = '#ffaa00' if self.theme == 'dark' else '#ff4444'
                    self.ax.plot(x, V_norm * global_max, color=contour_color,
                             linewidth=0.8, alpha=0.7)
                except Exception:
                    pass

            self.line, = self.ax.plot(x, density_init, color="green")

            if self.log_scale:
                self.ax.set_yscale('log')
                self.ax.set_ylim(global_min, global_max)
            else:
                self.ax.set_ylim(0, global_max)

        # Zoom: solo cambia la ventana visible, no los datos
            if self.zoom is not None:
                self.ax.set_xlim(-self.zoom, self.zoom)
            else:
                self.ax.set_xlim(x.min(), x.max())

        # Formato
            self.ax.set_xlabel('x', fontsize=12)
            self.ax.set_ylabel(r"$|\psi(x,t)|^2$", fontsize=12)

            self.title_obj = self.ax.set_title(self._make_title(0), fontsize=14, pad=15)
            self.fig.tight_layout()

            def _update(frame):
                density = np.abs(self.wf_series[frame].psi)**2
                self.line.set_ydata(density)
                self.title_obj.set_text(self._make_title(frame))
                return [self.line, self.title_obj]

            self.anim = FuncAnimation(
            self.fig, _update,
            frames=len(self.wf_series),
            blit=False,
            interval=1000 / self.fps,
            repeat=False,
            cache_frame_data=False
        )

        # Exportar a mp4 si se pasa una ruta; si no, abrir ventana interactiva
            if output_path is not None:
                print(f"Guardando vídeo en '{output_path}'...")
                self.anim.save(output_path, writer="ffmpeg", fps=self.fps, dpi=150)
                print("¡Vídeo guardado!")
                plt.close(self.fig)
                return

            print("Abriendo simulación interactiva con FuncAnimation...")
            plt.show()