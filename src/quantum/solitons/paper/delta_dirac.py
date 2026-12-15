"""
La gaussiana  d_n(x) = n/sqrt(pi) * exp(-n^2 x^2)  tiende a la delta de Dirac
cuando n -> infinito.

Parte 1 (t=0): comprobamos las propiedades de la delta
    - area = 1
    - propiedad de cribado: int d_n(x) f(x) dx -> f(0)
    - anchura ~ 1/n
Parte 2 (t>0): evolucion libre  i psi_t = -1/2 psi_xx  (parte lineal del split-step)
    exacta en Fourier:  psi_hat(k,t) = psi_hat(k,0) * exp(-i k^2 t / 2)
    se compara con la solucion analitica
        psi(x,t) = (n/sqrt(pi)) (1 + 2 i n^2 t)^(-1/2) exp(-n^2 x^2 / (1 + 2 i n^2 t))
    y con el propagador de una delta:  |psi|^2 = 1/(2 pi t)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftfreq

L = 40.0
N_GRID = 8192
x = np.linspace(-L / 2, L / 2, N_GRID, endpoint=False)
dx = x[1] - x[0]
k = 2 * np.pi * fftfreq(N_GRID, d=dx)


def delta_n(x, n):
    return n / np.sqrt(np.pi) * np.exp(-(n * x) ** 2)


def evolucionar(psi0, t):
    """Evolucion libre exacta (paso lineal del split-step)."""
    return ifft(np.exp(-0.5j * k ** 2 * t) * fft(psi0))


def exacta(x, n, t):
    c = 1 + 2j * n ** 2 * t
    return n / np.sqrt(np.pi) / np.sqrt(c) * np.exp(-(n * x) ** 2 / c)


if __name__ == "__main__":
    ns = (1, 10, 50)

    # ---------------- Parte 1: propiedades de la delta ----------------
    print("n    area      int d_n*cos(x)   (exacto e^{-1/4n^2})   anchura 1/n")
    for n in ns:
        d = delta_n(x, n)
        area = np.sum(d) * dx
        cribado = np.sum(d * np.cos(x)) * dx
        print(f"{n:<4d} {area:.6f}  {cribado:.6f}         {np.exp(-1 / (4 * n**2)):.6f}"
              f"             {1 / n:.3f}")
    print("(f(0) = cos(0) = 1: el cribado tiende a 1 al crecer n)\n")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for n in ns:
        ax[0].plot(x, delta_n(x, n), label=f"n={n}")
    ax[0].set_xlim(-3, 3)
    ax[0].set_xlabel("x"); ax[0].set_ylabel(r"$\delta_n(x)$")
    ax[0].set_title("t = 0: la gaussiana se estrecha y crece")
    ax[0].legend()

    # ---------------- Parte 2: evolucion libre ----------------
    for a, n in zip(ax[1:], (1, 10)):
        for t, col in [(0.02, "C0"), (0.05, "C1"), (0.2, "C2")]:
            psi = evolucionar(delta_n(x, n).astype(complex), t)
            err = np.max(np.abs(psi - exacta(x, n, t)))
            print(f"n={n:<3d} t={t:<5}  max|numerico - analitico| = {err:.2e}")
            a.plot(x, np.abs(psi) ** 2, col, label=f"t={t}")
            a.plot(x, np.abs(exacta(x, n, t)) ** 2, col + "--", lw=1)
            a.axhline(1 / (2 * np.pi * t), color=col, ls=":", lw=1)
        a.set_xlim(-8, 8)
        a.set_xlabel("x"); a.set_ylabel(r"$|\psi|^2$")
        a.set_title(f"n={n}: evolucion libre\n(-- analitica, ··· 1/(2πt) de la delta)")
        a.legend()
    plt.tight_layout()
    plt.style.use("dark_background")
    plt.show()
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from scipy.fft import fft, ifft, fftfreq

plt.style.use("dark_background")

# ---------------- malla ----------------
L = 40.0
N_GRID = 8192
x = np.linspace(-L / 2, L / 2, N_GRID, endpoint=False)
dx = x[1] - x[0]
k = 2 * np.pi * fftfreq(N_GRID, d=dx)


# ---------------- funciones ----------------
def delta_n(x, n):
    """Gaussiana normalizada: tiende a la delta de Dirac cuando n -> infinito."""
    return n / np.sqrt(np.pi) * np.exp(-(n * x) ** 2)


def evolucionar(psi0, t):
    """Evolucion libre i psi_t = -1/2 psi_xx, exacta en Fourier."""
    return ifft(np.exp(-0.5j * k ** 2 * t) * fft(psi0))


def exacta(x, n, t):
    """Solucion analitica de la gaussiana libre."""
    c = 1 + 2j * n ** 2 * t
    return n / np.sqrt(np.pi) / np.sqrt(c) * np.exp(-(n * x) ** 2 / c)


# (n, tiempo final de la animacion, limites del eje y en escala log)
CONFIG = [(1, 6.0, (1e-3, 0.5)), (10, 0.2, (1e-2, 60))]
TIEMPOS_FOTO = {1: (0.5, 2.0, 6.0), 10: (0.02, 0.05, 0.2)}
COLORES = ["#00e5ff", "#ffd600", "#ff4081"]


# =========================================================
# VENTANA 2: animacion
# =========================================================
fig2, ax2 = plt.subplots(1, 2, figsize=(12, 5))
fig2.canvas.manager.set_window_title("Simulacion")
N_FRAMES = 240

lineas = []
for a, (n, T, ylim) in zip(ax2, CONFIG):
    l_num, = a.plot([], [], color="#00e5ff", lw=2, label="numerico")
    l_ana, = a.plot([], [], color="#ffd600", lw=1.2, ls="--", label="analitico")
    l_del, = a.plot([], [], color="#ff4081", lw=1.2, ls=":", label=r"delta: $1/(2\pi t)$")
    txt = a.text(0.03, 0.93, "", transform=a.transAxes, fontsize=11)
    a.set_yscale("log")
    a.set_xlim(-10, 10)
    a.set_ylim(*ylim)
    a.set_xlabel("x")
    a.set_ylabel(r"$|\psi|^2$")
    a.set_title(f"n = {n}: evolucion libre")
    a.legend(loc="lower center")
    lineas.append((n, T, l_num, l_ana, l_del, txt))

psi0_dic = {n: delta_n(x, n).astype(complex) for n, _, _ in CONFIG}


def actualizar(i):
    s = i / (N_FRAMES - 1)
    for n, T, l_num, l_ana, l_del, txt in lineas:
        t = T * s ** 2                    # mas fotogramas al principio
        psi = evolucionar(psi0_dic[n], t)
        l_num.set_data(x, np.abs(psi) ** 2)
        l_ana.set_data(x, np.abs(exacta(x, n, t)) ** 2)
        if t > 0:
            l_del.set_data([x[0], x[-1]], [1 / (2 * np.pi * t)] * 2)
        txt.set_text(f"t = {t:.4f}")


ani = FuncAnimation(fig2, actualizar, frames=N_FRAMES, interval=40, repeat=True)
fig2.tight_layout()

plt.show()      # abre las dos ventanas a la vez