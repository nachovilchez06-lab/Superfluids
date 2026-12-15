# Importar librerías necesarias
import os
import numpy as np
import matplotlib.pyplot as plt
import pyfftw
import pyfftw.interfaces.numpy_fft as fftw
from src.tools.integradores import rk4,strang


pyfftw.config.NUM_THREADS = 8
pyfftw.interfaces.cache.enable()

# Plantear ecuacion no lineal de Schrödinger en 1D

# Definir malla de puntos y parámetros de la simulación
# -----------------------------------------------------------
N = 512
L = 20.0
x = np.linspace(-L/2, L/2, N, endpoint=False)
dx = L/N
dt = 1e-4
T = 10.0
t = np.arange(0, T + dt, dt)
n_steps = int(T/dt)
save_interval = 100
# -----------------------------------------------------------

# Definir vector de frecuencias para la transformada de Fourier
k = 2*np.pi*fftw.fftfreq(N, d=dx)
# Máscara para parte no lineal
k_max = np.max(np.abs(k))
mask = np.abs(k) <= (2/3)*k_max
#==============================================================================
# 2. DEFINICIÓN DEL CASO FÍSICO (Elige: 'brillante', 'oscuro' o 'lineal')
# =============================================================================
CASO = 'oscuro'  # Cambia a 'brillante' o 'oscuro' según el caso que quieras simular
VELOCIDAD = 2.0      # Velocidad de propagación inicial

if CASO == 'brillante':
    g = -2.0         # G < 0 REQUISITO para solitón brillante (atractivo)
    kappa = 1.5
    x0 = -3.0        # Lo centramos a la izquierda para verlo viajar a la derecha
    
    # Perfil analítico exacto espacial
    psi_espacial = (kappa / np.sqrt(abs(g))) / np.cosh(kappa * (x - x0))
    # Inyección de velocidad (Transformación de Galilei)
    fase_velocidad = np.exp(1j * VELOCIDAD * x)
    psi0 = (psi_espacial * fase_velocidad).astype(np.complex128)
    
elif CASO == 'oscuro':
    g = 2.0          # G > 0 REQUISITO para solitón oscuro (repulsivo)
    rho_0 = 1.0      # Densidad del fondo constante (|psi|^2 = 1 en el infinito)
    x0 = 0.0
    
    # Para evitar discontinuidades en los bordes periódicos de la FFT,
    # usamos una corrección periódica suave o una caja muy grande.
    # Aquí un solitón oscuro centrado:
    psi_espacial = np.sqrt(rho_0) * np.tanh(np.sqrt(g * rho_0) * x)
    # Si quisieras velocidad v (solitón gris): v < sqrt(g * rho_0)
    # El solitón oscuro puro tiene velocidad v = 0 para ser "negro" absoluto.
    psi0 = psi_espacial.astype(np.complex128)

elif CASO == 'lineal':
    g = 0.0
    # Estado fundamental del oscilador armónico cuántico (Garita perfecta)
    # psi_0(x) = (1/pi)^(1/4) * exp(-x^2 / 2)
    psi_espacial = (1.0 / np.pi)**(0.25) * np.exp(-x**2 / 2)
    fase_velocidad = np.exp(1j * VELOCIDAD * x)
    psi0 = (psi_espacial * fase_velocidad).astype(np.complex128)

psi=psi0.copy()

# Validación de Norma inicial
norma_inicial = np.sqrt(np.sum(np.abs(psi0)**2) * dx)
print(f"--- CONFIGURACIÓN CONFIGURADA: {CASO.upper()} ---")
print(f"Coeficiente no lineal (g): {g}")
print(f"Norma inicial calculada en el dominio: {norma_inicial:.6f}")
# =============================================================================
# 3. POTENCIALES EXTERNOS
# =============================================================================

def V_externo(x,L):
    return 0.5 * x**2 # Oscilador armonico
    #return np.zeros_like(x) # Espacio libre o periodico
    #return np.where((x>=-L/4) & (x<=L/4), 0, 2e3) # Finito con paredes infinitas
      


# ------- EVOLUCION ESPACIAL ------------------------------------------------------
# Definir operador para la segunda derivada
def compute_d2psi_dx2(psi_t):
    psi_k = fftw.fft(psi_t)
    psi_2k = -k**2 * psi_k
    d2psi_dx2 = fftw.ifft(psi_2k)
    return d2psi_dx2

# Ecuación de Schrödinger
def rhs(psi_t):
    # Término cinético
    d2psi_dx2 = compute_d2psi_dx2(psi_t)

    # Hamiltoniano aplicado a psi
    H_psi = -0.5 * d2psi_dx2 + V_externo(x, L) * psi_t
    

    # Término no lineal
    if g != 0:
        nonlinear_term = g * np.abs(psi_t)**2 * psi_t
        nonlinear_k = fftw.fft(nonlinear_term)

    # Aplicar máscara antialiasing
        nonlinear_k[~mask] = 0.0
        nonlinear = fftw.ifft(nonlinear_k)

    # Hamiltoniano aplicado a psi
        H_psi += nonlinear

    # Ecuación de Schrödinger
    return -1j * H_psi

def f(y, t):
    return rhs(y)
V=V_externo(x, L)
# Integración con rk4
print("Iniciando integración temporal con RK4...")
#U = rk4(f, t, psi0, dt)
U=strang( psi0,t, dt, V, g, k, mask)
# Guardar (solo cada save_interval pasos) en la carpeta hermana "Simulation data"
output_dir = os.path.join("..", "Simulation data")
os.makedirs(output_dir, exist_ok=True)
file_path = os.path.join(output_dir, f"schro_{CASO}_v{VELOCIDAD}_g{g}_osc_strang.npz")

np.savez(file_path, x=x, t=t[::save_interval], psi=U[::save_interval], V=V_externo(x, L), g=g, L=L, N=N, dt=dt, T=T)
print(f"Guardado en {file_path}")
