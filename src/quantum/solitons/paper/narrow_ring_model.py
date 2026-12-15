import numpy as np
import matplotlib.pyplot as plt
from scipy.special import i0, i1, k0, k1

R = 2.0

def anillo(mu):
    k = np.sqrt(-2*mu); z = k*R
    A2 = k/2*(k1(z)/k0(z) + i1(z)/i0(z))
    N = np.pi*R**2*A2*(k1(z)**2/k0(z)**2 - i1(z)**2/i0(z)**2)
    return A2, N

# --- curva mu(N), como la Fig. 2(b)
mus = -np.logspace(-4, 0, 400)
Ns = np.array([anillo(m)[1] for m in mus])

# --- perfil de un solitón, como la Fig. 2(a)
mu = -0.01
k = np.sqrt(-2*mu); A = np.sqrt(anillo(mu)[0])
r = np.linspace(1e-6, 30, 2000)
phi = np.where(r < R, A*i0(k*r)/i0(k*R), A*k0(k*r)/k0(k*R))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(r, phi)
ax[0].axvline(R, color='gray', ls=':')
ax[0].set_xlabel('r'); ax[0].set_ylabel('$\\phi$'); ax[0].set_title('Perfil (Fig. 2a)')

ax[1].plot(Ns, mus)
ax[1].set_xlabel('N'); ax[1].set_ylabel('$\\mu$'); ax[1].set_title('$\\mu(N)$ (Fig. 2b)')
ax[1].set_xlim(9, 15)
plt.tight_layout(); plt.show()
#Implementar evolucion con delta diraqc