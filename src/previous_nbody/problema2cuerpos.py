import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
data = np.load(os.path.join(DATA_DIR, "2cuerpos.npz"))

t = data["t"]
x1_traj = data["x1_traj"]
y1_traj = data["y1_traj"]
z1_traj = data["z1_traj"]
x2_traj = data["x2_traj"]
y2_traj = data["y2_traj"]
z2_traj = data["z2_traj"]
animate = bool(data["animate"])
dpi = int(data["dpi"])
frame_step = int(data["frame_step"])
trail = int(data["trail"])



if animate:

    idxs = np.arange(1, len(t), frame_step)


    # Límites de los ejes




    fig = plt.figure(figsize=(7, 7), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title("2 cuerpos")
    ax.view_init(elev=30, azim=45)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_xlim(-2e8, 2e8)
    ax.set_ylim(-2e8, 2e8)
    ax.set_zlim(-2e8, 2e8)
    ax.set_box_aspect([1, 1, 1])
    # ARTISTAS: líneas + puntos (marcadores un poco más grandes)
    line1, = ax.plot([], [], [], 'C0-', lw=1.2,alpha=0.95)
    head1, = ax.plot([], [], [], 'yo', ms=15)

    line2, = ax.plot([], [], [], 'C1-', lw=1.2,alpha=0.95)
    head2, = ax.plot([], [], [], 'C1o', ms=5)

    trail=min(trail,len(t)//5)

    def init():
        line1.set_data([], []);        line1.set_3d_properties([])
        head1.set_data([], []);        head1.set_3d_properties([])
        line2.set_data([], []);        line2.set_3d_properties([])
        head2.set_data([], []);        head2.set_3d_properties([])
        return line1, head1, line2, head2

    def update(i):

        j = idxs[i]
        i0 = max(0, j - trail)

        # Cuerpo 1
        line1.set_data_3d(x1_traj[i0:j], y1_traj[i0:j],z1_traj[i0:j])
        head1.set_data_3d([x1_traj[j]], [y1_traj[j]],[z1_traj[j]])


        # Cuerpo 2
        line2.set_data_3d(x2_traj[i0:j], y2_traj[i0:j], z2_traj[i0:j])
        head2.set_data_3d([x2_traj[j]], [y2_traj[j]], [z2_traj[j]])


        return line1, head1, line2, head2

    ani = FuncAnimation(fig, update, frames=len(idxs),
                        init_func=init, interval=20, blit=False)

    plt.show()


