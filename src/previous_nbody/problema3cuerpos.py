import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
data = np.load(os.path.join(DATA_DIR, "3cuerpos.npz"))

x1_traj = data["x1_traj"]
y1_traj = data["y1_traj"]
z1_traj = data["z1_traj"]
x2_traj = data["x2_traj"]
y2_traj = data["y2_traj"]
z2_traj = data["z2_traj"]
x3_traj = data["x3_traj"]
y3_traj = data["y3_traj"]
z3_traj = data["z3_traj"]
t = data["t"]
animate = bool(data["animate"])
dpi = int(data["dpi"])
frame_step = int(data["frame_step"])
trail = int(data["trail"])

if animate:

    idxs = np.arange(1, len(t), frame_step)
    if idxs.size == 0:
        idxs = np.arange(1, len(t))


    x_min = min(x1_traj.min(), x2_traj.min(), x3_traj.min())
    x_max = max(x1_traj.max(), x2_traj.max(), x3_traj.max())
    y_min = min(y1_traj.min(), y2_traj.min(), y3_traj.min())
    y_max = max(y1_traj.max(), y2_traj.max(), y3_traj.max())
    z_min = min(z1_traj.min(), z2_traj.min(), z3_traj.min())
    z_max = max(z1_traj.max(), z2_traj.max(), z3_traj.max())

    # Pequeño margen
    def pad(a, b, frac=0.05):
        span = max(b - a, 1e-12)
        p = frac * span
        return a - p, b + p

    x_min, x_max = pad(x_min, x_max)
    y_min, y_max = pad(y_min, y_max)
    z_min, z_max = pad(z_min, z_max)

    fig = plt.figure(figsize=(7, 7), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("Problema de 3 cuerpos")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_xlim(x_min, x_max); ax.set_ylim(y_min, y_max); ax.set_zlim(z_min, z_max)
    ax.set_box_aspect([1, 1, 1])

    # Mejorar vista
    ax.view_init(elev=30, azim=45)

    ax.grid(True, ls=':')

    # Estelas y “heads” de los tres cuerpos (colores distintos)
    line1, = ax.plot([], [], [], 'y-', lw=1.5, alpha=0.9, label='Sol')
    head1, = ax.plot([], [], [], 'yo', ms=12)
    line2, = ax.plot([], [], [], 'b-', lw=1.5, alpha=0.9, label='Tierra')
    head2, = ax.plot([], [], [], 'bo', ms=6)
    line3, = ax.plot([], [], [], 'gray', lw=1.2, alpha=0.9, label='Luna')
    head3, = ax.plot([], [], [], 'o', ms=5)
    ax.legend()

    trail = max(int(trail), 2)

    # Helper 3D
    def set3d(artist, xs, ys, zs):
        artist.set_data_3d(xs, ys, zs)

    def init():
        for a in (line1, head1, line2, head2, line3, head3):
            set3d(a, [], [], [])
        return line1, head1, line2, head2, line3, head3

    def update(i):
        j  = int(idxs[i])
        i0 = max(0, j - trail)

        # Cuerpo 1
        set3d(line1, x1_traj[i0:j], y1_traj[i0:j], z1_traj[i0:j])
        set3d(head1, [x1_traj[j]], [y1_traj[j]], [z1_traj[j]])
        # Cuerpo 2
        set3d(line2, x2_traj[i0:j], y2_traj[i0:j], z2_traj[i0:j])
        set3d(head2, [x2_traj[j]], [y2_traj[j]], [z2_traj[j]])
        # Cuerpo 3
        set3d(line3, x3_traj[i0:j], y3_traj[i0:j], z3_traj[i0:j])
        set3d(head3, [x3_traj[j]], [y3_traj[j]], [z3_traj[j]])

        return line1, head1, line2, head2, line3, head3

    ani = FuncAnimation(fig, update, frames=len(idxs), init_func=init,
                        interval=20, blit=False)
    plt.show()
