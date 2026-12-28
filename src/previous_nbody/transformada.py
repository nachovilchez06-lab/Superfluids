import matplotlib.pyplot as plt
import numpy as np
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "previous_nbody")
data = np.load(os.path.join(DATA_DIR, "transformada.npz"))

# Domino común
x = data["x"]
M = int(data["M"]) if "M" in data.files else 20

# ------------------------------
# Cargar claves si existen (robusto a archivos .npz antiguos)
# ------------------------------
def cargar(clave):
    return data[clave] if clave in data.files else None

# --- Funciones originales (de transformada.txt) ---
p = cargar("p")
t = cargar("t")
e = cargar("e")

p_fourier = cargar("p_fourier")
t_fourier = cargar("t_fourier")
e_fourier = cargar("e_fourier")

fft_p = cargar("fft_p")
fft_t = cargar("fft_t")
fft_e = cargar("fft_e")

# --- Funciones adicionales ---
signal_composed = cargar("signal_composed")
signal_decay = cargar("signal_decay")
signal_triangle = cargar("signal_triangle")
signal_heaviside = cargar("signal_heaviside")

composed_fourier = cargar("composed_fourier")
decay_fourier = cargar("decay_fourier")
triangle_fourier = cargar("triangle_fourier")
heaviside_fourier = cargar("heaviside_fourier")

fft_composed = cargar("fft_composed")
fft_decay = cargar("fft_decay")
fft_triangle = cargar("fft_triangle")
fft_heaviside = cargar("fft_heaviside")

# ------------------------------
# GRÁFICAS (solo lo que exista en el archivo)
# ------------------------------
fig = plt.figure(figsize=(14, 10))

def grafica_original(ax_signal, ax_fourier, senal, fourier, titulo_signal, titulo_fourier):
    if senal is not None:
        ax_signal.plot(x, senal, 'b-', lw=1.5)
        ax_signal.set_title(titulo_signal)
        ax_signal.set_xlabel("x"); ax_signal.set_ylabel("señal")
        ax_signal.grid(True, ls=':')
    if fourier is not None:
        ax_fourier.plot(x, fourier, 'r-', lw=1.5)
        ax_fourier.set_title(titulo_fourier)
        ax_fourier.set_xlabel("x"); ax_fourier.set_ylabel("fourier")
        ax_fourier.grid(True, ls=':')

# --- Fila 1: funciones originales ---
ax = fig.add_subplot(3, 4, 1)
grafica_original(ax, fig.add_subplot(3, 4, 2), p, p_fourier,
                 f"Paso (original)", f"Paso - Serie Fourier (M={M})")

# --- Fila 2: rampa t(x)=x ---
ax = fig.add_subplot(3, 4, 3)
grafica_original(ax, fig.add_subplot(3, 4, 4), t, t_fourier,
                 f"Rampa t(x)=x (original)", f"Rampa - Serie Fourier (M={M})")

# --- Fila 3: exponencial e^x ---
ax = fig.add_subplot(3, 4, 5)
grafica_original(ax, fig.add_subplot(3, 4, 6), e, e_fourier,
                 f"Exponencial e^x (original)", f"Exponencial - Serie Fourier (M={M})")

# --- Fila 4: señal compuesta ---
ax = fig.add_subplot(3, 4, 7)
grafica_original(ax, fig.add_subplot(3, 4, 8), signal_composed, composed_fourier,
                 "Señal compuesta (adicional)", f"Compuesta - Serie Fourier (M={M})")

# --- Fila 5: exponencial decayente ---
ax = fig.add_subplot(3, 4, 9)
grafica_original(ax, fig.add_subplot(3, 4, 10), signal_decay, decay_fourier,
                 "Exponencial decayente (adicional)", f"Decayente - Serie Fourier (M={M})")

# --- Fila 6: rampa triangular ---
ax = fig.add_subplot(3, 4, 11)
grafica_original(ax, fig.add_subplot(3, 4, 12), signal_triangle, triangle_fourier,
                 "Rampa triangular (adicional)", f"Triángulo - Serie Fourier (M={M})")

plt.tight_layout()
plt.show()
