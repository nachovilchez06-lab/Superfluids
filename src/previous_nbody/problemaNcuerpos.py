import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
data = np.load(os.path.join(DATA_DIR, "problemaNcuerpos.npz"))

t = data["t"]
N = int(data["N"])
D = int(data["D"])
animate = bool(data["animate"])
dpi = int(data["dpi"])
frame_step = int(data["frame_step"])
trail = int(data["trail"])

X = data["X"]
Y = data["Y"]
Z = data["Z"]


if animate and D >= 3:
    idxs = np.arange(1, len(t), frame_step)

    # Límites
    xmin, xmax = X.min(), X.max()
    ymin, ymax = Y.min(), Y.max()
    zmin, zmax = Z.min(), Z.max()


    def pad(a, b, frac=0.05):
        span = max(b - a, 1e-12)
        p = frac * span
        return a - p, b + p

    fig = plt.figure(figsize=(7, 7), dpi=dpi)
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(f"Problema N cuerpos")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax); ax.set_zlim(zmin, zmax)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=30, azim=45)
    ax.grid(True, ls=':')

    lines = []
    heads = []

    for k in range(N):

        if k == 0:  # cuerpo central
            line, = ax.plot([], [], [], 'y-', lw=1.5, alpha=0.9)
            head, = ax.plot([], [], [], 'yo', ms=10)
        else:
            line, = ax.plot([], [], [], '-', lw=1.0, alpha=0.8)
            head, = ax.plot([], [], [], 'o', ms=4)

        lines.append(line)
        heads.append(head)


    trail = max(int(trail), 2)

    def set3d(artist, xs, ys, zs):
        artist.set_data_3d(xs, ys, zs)

    def init():
        for ln, hd in zip(lines, heads):
            set3d(ln, [], [], [])
            set3d(hd, [], [], [])
        return lines + heads

    def update(i):
        j = int(idxs[i])
        i0 = max(0, j - trail)
        for k in range(N):
            set3d(lines[k], X[i0:j, k], Y[i0:j, k], Z[i0:j, k])
            set3d(heads[k], [X[j, k]], [Y[j, k]], [Z[j, k]])
        return lines + heads

    ani = FuncAnimation(fig, update, frames=len(idxs),
                        init_func=init, interval=20, blit=False)
    plt.show()
