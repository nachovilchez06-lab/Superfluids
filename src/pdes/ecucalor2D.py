import numpy as np
import matplotlib.pyplot as plt
import pyfftw
import pyfftw.interfaces.numpy_fft as fftw
pyfftw.interfaces.cache.enable()

from mpl_toolkits.mplot3d import Axes3D
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# ─────────────────────────────────────────
# PARAMETROS  (modifica aquí lo que quieras)
# ─────────────────────────────────────────
N      = 256        # puntos en la dirección longitudinal
R      = 0.25       # radio de la varilla
alpha  = 0.005      # difusividad térmica
Ntheta = 120        # resolución angular (más = más suave)

tiempos = [0.0, 1.5, 3.0]   # instantes de tiempo a representar

# ─────────────────────────────────────────
# DOMINIO Y CONDICION INICIAL
# ─────────────────────────────────────────
z = np.linspace(0, 1, N)          # longitud de la varilla [0, 1]

# Dos pulsos gaussianos (reproduce la imagen de la UPM)
u0 = (np.exp(-((z - 0.2)**2) / 0.008) +
      np.exp(-((z - 0.6)**2) / 0.008))
u0 = u0 / u0.max()                # normalizar entre 0 y 1

# ─────────────────────────────────────────
# TRANSFORMADA DE FOURIER
# ─────────────────────────────────────────
k      = fftw.rfftfreq(N, d=1.0/N)   # números de onda
u0_hat = fftw.rfft(u0)               # TF de la condición inicial

# ─────────────────────────────────────────
# CONSTRUCCION DE LA SUPERFICIE CILINDRICA
# ─────────────────────────────────────────
theta = np.linspace(0, 2*np.pi, Ntheta, endpoint=False)
Z, TH = np.meshgrid(z, theta)          # malla 2D: longitud x ángulo
X     = R * np.cos(TH)                 # coordenada x del cilindro
Y     = R * np.sin(TH)                 # coordenada y del cilindro

norm  = mcolors.Normalize(vmin=0, vmax=1)
cmap  = plt.cm.jet

# ─────────────────────────────────────────
# FIGURA: 3 subplots en fila (1 x 3)
# ─────────────────────────────────────────
fig = plt.figure(figsize=(18, 7))
fig.patch.set_facecolor('#dcdcdc')

for idx, t in enumerate(tiempos):

    # 1) Solución exacta por Fourier en cada instante t
    #    Cada modo k decae como e^(-alpha * k^2 * t)
    u_hat_t = u0_hat * np.exp(-alpha * k**2 * t)
    u_t     = fftw.irfft(u_hat_t, n=N)
    u_t     = np.clip(u_t, 0, 1)

    # 2) Extruir la solución 1D sobre la superficie del cilindro
    #    (la temperatura es la misma en todo el anillo a cada z)
    U = np.tile(u_t, (Ntheta, 1))

    # 3) Dibujar
    ax = fig.add_subplot(1, 3, idx+1, projection='3d')
    ax.set_facecolor('#c8c8c8')

    ax.plot_surface(Z, X, Y,
                    facecolors=cmap(norm(U)),
                    linewidth=0,
                    antialiased=True,
                    shade=False)

    ax.set_xlabel('Longitud', fontsize=9, labelpad=8)
    ax.set_xlim(0, 1)
    ax.set_title(f'Varilla en t = {t}', fontweight='bold', fontsize=11, pad=10)
    ax.view_init(elev=25, azim=-60)
    ax.tick_params(labelsize=7)

# Colorbar horizontal debajo de las gráficas
fig.subplots_adjust(bottom=0.18, top=0.88, wspace=0.05)

cax = fig.add_axes([0.2, 0.06, 0.6, 0.03])   # [left, bottom, width, height]
mappable = cm.ScalarMappable(cmap=cmap, norm=norm)
mappable.set_array([])
cbar = fig.colorbar(mappable, cax=cax, orientation='horizontal')
cbar.set_label('Temperatura normalizada', fontsize=10)

# Título visible arriba
fig.text(0.5, 0.97,
         'Ecuación del calor en varilla cilíndrica — Transformada de Fourier',
         ha='center', va='top', fontsize=14, fontweight='bold', color='black')

plt.savefig('varilla_calor_fourier.png', dpi=150, bbox_inches='tight', facecolor='#dcdcdc')
plt.show()