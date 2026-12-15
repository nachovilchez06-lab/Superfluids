import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os


# =========================
# EXECUTE TXT
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ruta = os.path.join(BASE_DIR, 'conveccion1D.txt')

with open(ruta, 'r', encoding='utf-8') as f:
    code = f.read()

try:
    exec(code)
except Exception as e:
    print("ERROR dentro del TXT:", e)
    raise

# =========================
# CHECK
# =========================
required = ['U_fd', 'U_fft', 'x', 'dt']
for var in required:
    if var not in globals():
        raise ValueError(f"Falta la variable {var}")

timesteps = U_fd.shape[0] - 1

# =========================
# FIGURE
# =========================
plt.style.use('dark_background')

fig, ax = plt.subplots(figsize=(10,5))
line_fd,  = ax.plot(x, U_fd[0],  lw=2.5, color='#00d4ff', label='FD')
line_fft, = ax.plot(x, U_fft[0], lw=2.5, color='#ff5e57', ls='--', label='FFT')

ax.set_xlim(min(x), max(x))
ax.set_ylim(min(U_fd.min(), U_fft.min()) - 0.5,
            max(U_fd.max(), U_fft.max()) + 0.5)

ax.set_title("Ecuación de convección 1D", fontsize=14)
ax.set_xlabel("x", fontsize=12)
ax.set_ylabel("u(x, t)", fontsize=12)
ax.legend(frameon=False)
ax.grid(alpha=0.2)

# texto de tiempo grande (clave)
time_text = ax.text(0.02, 0.90, '', transform=ax.transAxes,
                    fontsize=14, color='white',
                    bbox=dict(facecolor='black', alpha=0.3))

# barra de progreso (tipo simulación)
#progress_bar = ax.plot([], [], lw=4, color='#00ff9f')[0]

# =========================
# UPDATE
# =========================
def update(frame):
    line_fd.set_ydata(U_fd[frame])
    line_fft.set_ydata(U_fft[frame])
    
    # tiempo grande y claro
    current_time = frame * dt
    time_text.set_text(f"t = {current_time:.2f}")
    
    
    
    return line_fd, line_fft, time_text

# velocidad ajustada (más natural)
ani = FuncAnimation(
    fig,
    update,
    frames=timesteps,
    interval=20,
    blit=True
)

plt.tight_layout()
plt.show()
