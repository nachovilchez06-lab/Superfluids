import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Configuración del backend gráfico
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm
import os 

class WavePacketAnimator:
    """
    Animador para visualización de simulaciones 2D.
    Usa bucle explícito para visualización interactiva fluida (evita bloqueos en VS Code)
    y FuncAnimation para exportar a vídeo.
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
        self.show_time = show_time   # Añade " | t = ..." al título
        self.zoom = zoom             # Semiancho físico de la ventana visible

        self.fig = None
        self.ax = None
        self.im = None
        self.title_obj = None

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

        # Escala de color global
        global_max = np.max([np.max(np.abs(wf.psi)**2) for wf in self.wf_series])

        all_mins = []
        for wf in self.wf_series:
            dens = np.abs(wf.psi)**2
            pos_dens = dens[dens > 0]
            if len(pos_dens) > 0:
                all_mins.append(np.min(pos_dens))

        global_min = np.min(all_mins) if all_mins else 1e-6
        global_min = max(global_max * 1e-6, global_min) if global_max > 0 else 1e-6

        norm = LogNorm(vmin=global_min, vmax=global_max) if self.log_scale else None

        # Densidad inicial (.T para imshow)
        density_init = np.abs(self.wf_series[0].psi)**2
        extent = [self.grid.X.min(), self.grid.X.max(),
                  self.grid.Y.min(), self.grid.Y.max()]

        # Usamos 'bilinear' para evitar que se vea pixelado
        self.im = self.ax.imshow(
            density_init.T, origin='lower', extent=extent,
            aspect='equal', cmap=cmap, interpolation='bilinear', norm=norm,
            vmin=0 if not self.log_scale else None,
            vmax=global_max if not self.log_scale else None
        )

        # Zoom: define los límites físicos de los ejes
        if self.zoom is not None:
            self.ax.set_xlim(-self.zoom, self.zoom)
            self.ax.set_ylim(-self.zoom, self.zoom)

        # Potencial (si existe y no es constante)
        if self.potential is not None:
            try:
                V = self.potential.evaluate(self.grid).T
                V_norm = (V - V.min()) / (V.max() - V.min() + 1e-30)
                contour_color = '#ffaa00' if self.theme == 'dark' else '#ff4444'
                self.ax.contour(self.grid.X, self.grid.Y, V_norm, levels=5,
                                colors=contour_color, linewidths=0.8, alpha=0.7)
            except Exception:
                pass

        # Formato de ejes y barra lateral
        cbar = self.fig.colorbar(self.im, ax=self.ax, shrink=0.85)
        cbar.set_label(r"$|\psi(x,y,t)|^2$", fontsize=12)
        self.ax.set_xlabel('x', fontsize=12)
        self.ax.set_ylabel('y', fontsize=12)

        self.title_obj = self.ax.set_title(self._make_title(0), fontsize=14, pad=15)
        self.fig.tight_layout()

        # 1. Si se pasa una ruta, usamos FuncAnimation para exportar a vídeo limpiamente con ffmpeg
        if output_path is not None:
            print(f"Guardando vídeo en '{output_path}'...")
            def _update(frame):
                density = np.abs(self.wf_series[frame].psi)**2
                self.im.set_array(density.T)
                self.title_obj.set_text(self._make_title(frame))
                return [self.im, self.title_obj]

            anim = FuncAnimation(
                self.fig, _update,
                frames=len(self.wf_series),
                blit=False,
                interval=1000 / self.fps,
                repeat=False,
                cache_frame_data=False
            )
            anim.save(output_path, writer="ffmpeg", fps=self.fps, dpi=150)
            print("¡Vídeo guardado!")
            plt.close(self.fig)
            return

        # 2. Visualización interactiva fluida (bucle explícito para evitar bloqueos en VS Code)
        print("Abriendo simulación interactiva...")
        plt.ion()
        plt.show(block=False)

        # Primer pintado para evitar ventana en blanco
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

        for frame in range(len(self.wf_series)):
            if not plt.fignum_exists(self.fig.number):
                break  # Si el usuario cierra la ventana, salimos del bucle
            
            density = np.abs(self.wf_series[frame].psi)**2
            self.im.set_array(density.T)
            self.title_obj.set_text(self._make_title(frame))
            
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(1.0 / self.fps)
        
        plt.ioff()
        plt.show()