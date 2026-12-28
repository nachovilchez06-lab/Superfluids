# Narrow ring generator for the 2D Ising model
import os
import sys
import numpy as np
import pyfftw

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, ROOT_DIR)
from pyfftw.interfaces import numpy_fft as fftw
from scipy.special import i0, i1, k0, k1

pyfftw.config.NUM_THREADS = 8

R = 2.0

# ----------------------------------------------------------
# Solución analítica (delta en anillo)
# ----------------------------------------------------------
def anillo(mu):
    k = np.sqrt(-2*mu); z = k*R
    A2 = k/2*(k1(z)/k0(z) + i1(z)/i0(z))
    N = np.pi*R**2*A2*(k1(z)**2/k0(z)**2 - i1(z)**2/i0(z)**2)
    return A2, N

def perfil(r, mu):
    k = np.sqrt(-2*mu)
    A = np.sqrt(anillo(mu)[0])
    r_in = np.minimum(r, R)
    r_out = np.maximum(r, R)
    return np.where(r < R,
                    A*i0(k*r_in)/i0(k*R),
                    A*k0(k*r_out)/k0(k*R))

# ----------------------------------------------------------
# Simulación
# ----------------------------------------------------------
def simular():
    # --- Parámetros (cámbialos aquí)
    mu = -0.01             # potencial químico del solitón
    eps = 0.01             # perturbación relativa de la amplitud (0 = solitón exacto)
    Nx = Ny = 512
    Lx = Ly = 60.0
    dt = 2e-3
    num_steps = 20000      # tiempo total = dt * num_steps = 40
    save_every = 100       # guarda 1 de cada 100 pasos -> 201 frames
    sigma = 1.5            # anchura de la delta en unidades de dx

    # --- Malla periódica (x=0 cae exactamente en un nodo)
    dx = Lx / Nx; dy = Ly / Ny
    x = -Lx/2 + dx*np.arange(Nx)
    y = -Ly/2 + dy*np.arange(Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    r = np.sqrt(X**2 + Y**2)

    kx = 2*np.pi*fftw.fftfreq(Nx, d=dx)
    ky = 2*np.pi*fftw.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    K2 = KX**2 + KY**2

    # --- Delta en anillo: gaussiana estrecha en r, normalizada en la malla
    #     para que  ∫ g d²x = 2πR  (equivale a ∫ δ(r-R) dr = 1)
    s = sigma * dx
    g = np.exp(-(r - R)**2 / (2*s**2))
    g *= 2*np.pi*R / (np.sum(g) * dx * dy)

    # --- Operador cinético
    kin = np.exp(-0.5j * K2 * dt)

    # --- Planes FFTW (arrays alineados, el plan se crea una sola vez)
    psi = pyfftw.empty_aligned((Nx, Ny), dtype="complex128")
    psik = pyfftw.empty_aligned((Nx, Ny), dtype="complex128")
    fft_obj = pyfftw.FFTW(psi, psik, axes=(0, 1),
                          direction="FFTW_FORWARD",
                          flags=("FFTW_MEASURE",),
                          threads=pyfftw.config.NUM_THREADS)
    ifft_obj = pyfftw.FFTW(psik, psi, axes=(0, 1),
                           direction="FFTW_BACKWARD",
                           flags=("FFTW_MEASURE",),
                           threads=pyfftw.config.NUM_THREADS)  # normaliza 1/N por defecto

    # --- Condición inicial (DESPUÉS de crear los planes: FFTW_MEASURE sobrescribe los arrays)
    psi[:] = perfil(r, mu) * (1 + eps)

    N_teo = anillo(mu)[1]
    N_num = np.sum(np.abs(psi)**2) * dx * dy
    print(f"mu = {mu}  |  N teórico = {N_teo:.4f}  |  N numérico (eps={eps}) = {N_num:.4f}")

    # --- Almacenamiento
    n_frames = num_steps // save_every + 1
    psi_array = np.empty((n_frames, Nx, Ny), dtype=np.complex64)
    times = np.zeros(n_frames)
    psi_array[0] = psi
    frame = 1

    print(f"Evolucionando {num_steps} pasos (guardando {n_frames} frames)...")
    for step in range(1, num_steps + 1):
        psi *= np.exp(1j * g * np.abs(psi)**2 * (dt/2))   # no lineal, medio paso
        fft_obj()                                          # psi -> psik
        psik *= kin                                        # cinético completo
        ifft_obj()                                         # psik -> psi
        psi *= np.exp(1j * g * np.abs(psi)**2 * (dt/2))   # no lineal, medio paso

        if step % save_every == 0:
            psi_array[frame] = psi
            times[frame] = step * dt
            frame += 1
        if step % 2000 == 0:
            Nt = np.sum(np.abs(psi)**2) * dx * dy
            print(f"  paso {step}/{num_steps}  t={step*dt:.2f}  N={Nt:.5f}")

    print("Simulación terminada.")

    # --- Guardado
    output_dir = os.path.join(
        ROOT_DIR,
        "data", "simulation_outputs", "quantum", "solitons", "paper"
    )
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, "delta_soliton.npz")

    print(f"Guardando datos en '{file_path}'...")
    np.savez(
        file_path,
        psi=psi_array,
        times=times,
        X=X, Y=Y,
        Lx=Lx, Ly=Ly,
        dt=dt * save_every,      # dt entre frames guardados
        mu=mu, R=R, eps=eps, N=N_teo
    )
    print("¡Datos guardados!")

if __name__ == "__main__":
    simular()