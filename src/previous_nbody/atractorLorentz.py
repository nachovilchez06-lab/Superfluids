import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
data = np.load(os.path.join(DATA_DIR, "atractor.npz"))

x = data["x"]
y = data["y"]
z = data["z"]
t = data["t"]
dpi = int(data["dpi"])
animate = bool(data["animate"])
frame_step = int(data["frame_step"])
trail = int(data["trail"])

fig = plt.figure(figsize=(10, 10),dpi=dpi)


ax = fig.add_subplot(1, 1, 1, projection='3d')

ax.plot(x, y, z, 'b-', lw=0.8, label='RK4')
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.legend()
ax.set_title('Atractor de Lorentz')
ax.grid(True, ls=':')






plt.pause(0.001)
plt.show()


# ===========================
#   ANIMACIÓN 3D
# ===========================
if animate:
    fig_anim = plt.figure(figsize=(7, 7), dpi=dpi)
    ax_anim = fig_anim.add_subplot(111, projection='3d')
    ax_anim.set_title('Atractor de Lorenz (Animación)')
    ax_anim.set_xlabel('x'); ax_anim.set_ylabel('y'); ax_anim.set_zlabel('z')
    ax_anim.grid(True, ls=':')

    # Límites del encuadre
    ax_anim.set_xlim(np.min(x), np.max(x))
    ax_anim.set_ylim(np.min(y), np.max(y))
    ax_anim.set_zlim(np.min(z), np.max(z))

    # Artistas
    line,  = ax_anim.plot([], [], [], 'k-', lw=0.9, alpha=0.9)
    head,  = ax_anim.plot([], [], [], 'ro', ms=3)

    idxs = np.arange(0, len(t), frame_step)

    def init():
        line.set_data([], [])
        line.set_3d_properties([])
        head.set_data([], [])
        head.set_3d_properties([])
        return line, head

    def update(i):
        j = idxs[i]
        i0 = max(0, j - trail)   # longitud de cola "trail"
        line.set_data(x[i0:j], y[i0:j])
        line.set_3d_properties(z[i0:j])
        head.set_data([x[j]], [y[j]])
        head.set_3d_properties([z[j]])
        return line, head
    ani = FuncAnimation(fig_anim, update, frames=len(idxs), init_func=init,
                        interval=20, blit=False)
    
    plt.show()





