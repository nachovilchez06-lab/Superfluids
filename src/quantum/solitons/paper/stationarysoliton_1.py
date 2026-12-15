"""
Solitones estacionarios de la GPE 2D con nolinealidad g(r) = 1 en rho<r<R, 0 fuera.
Ec. (4):  phi'' + phi'/r + 2*mu*phi + 2*g(r)*phi^3 = 0
Metodo: shooting sobre phi(0) + biseccion.   R = 2 (como en el paper).
"""
import numpy as np
import matplotlib.pyplot as plt
from src.tools.integradores import rk4
R = 2.0
#R_max = 40.0
R0 = 1e-4 # No se puede empezar en r=0 porque hay singularidad en phi'/r. Se empieza en r=R0 con condiciones iniciales de la serie de Taylor.
dt=0.01

def g(r, rho):
    return 1.0 if rho < r < R else 0.0

def hacer_f(mu, rho):
    def f(y, r):
        phi, dphi = y
        d2phi = -dphi / r - 2 * mu * phi - 2 * g(r, rho) * phi ** 3
        return np.array([dphi, d2phi])
    return f



# ---------------------------------------------------------------
# Integrar y clasificar (el rk4 integra todo; cortamos despues)
# ---------------------------------------------------------------
def integrar(phi0, mu, rho):
    k = np.sqrt(2 * abs(mu))
    r_max = min(R + 12 / k, 40.0)             # unas cuantas longitudes de decaimiento
    r = np.arange(R0, r_max, dt)

    # condiciones iniciales (serie de Taylor): phi''(0) = -(mu*phi0 + g(0)*phi0^3)
    d2 = -(mu * phi0 + g(R0, rho) * phi0 ** 3)
    y0 = [phi0 + 0.5 * d2 * R0 ** 2, d2 * R0]

    with np.errstate(all="ignore"):   # la cola puede desbordar: da igual
        y = rk4(hacer_f(mu, rho), r, y0, dt)
    phi, dphi = y[:, 0], y[:, 1]

    # buscamos el primer evento
    cruza_cero = phi < 0
    da_vuelta = np.zeros_like(cruza_cero)
    da_vuelta[1:] = (dphi[:-1] < 0) & (dphi[1:] >= 0)

    i_cero = np.argmax(cruza_cero) if cruza_cero.any() else len(r)
    i_vuelta = np.argmax(da_vuelta) if da_vuelta.any() else len(r)

    if i_cero < i_vuelta:
        return r[:i_cero], phi[:i_cero], "grande"
    if i_vuelta < i_cero:
        return r[:i_vuelta], phi[:i_vuelta], "pequeno"
    return r, phi, "ninguno"


# ---------------------------------------------------------------
# Biseccion
# ---------------------------------------------------------------
def buscar_phi0(mu, rho):
    candidatos = np.geomspace(0.05, 5.0, 30)
    veredictos = [integrar(p, mu, rho)[2] for p in candidatos]
    intervalo = None
    for i in range(len(candidatos) - 1):
        if veredictos[i] == "pequeno" and veredictos[i + 1] == "grande":
            intervalo = (candidatos[i], candidatos[i + 1])
            break
    if intervalo is None:
        return None

    pequeno, grande = intervalo
    for _ in range(40):
        medio = 0.5 * (pequeno + grande)
        if integrar(medio, mu, rho)[2] == "grande":
            grande = medio
        else:
            pequeno = medio
    return 0.5 * (pequeno + grande)


def soliton(mu, rho):
    phi0 = buscar_phi0(mu, rho)
    if phi0 is None:
        return None
    r, phi, _ = integrar(phi0, mu, rho)
    N = 2 * np.pi * np.trapezoid(phi ** 2 * r, r)       # Ec. (3)
    return r, phi, N, phi0


# ---------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------
if __name__ == "__main__":
    plt.figure(figsize=(10, 4))
    plt.subplot(1,2,1)
    for rho, mu in [(0.0, -0.0399), (0.5, -0.0648)]:
        r, phi, N, phi0 = soliton(mu, rho)
        print(f"rho={rho}  mu={mu}  phi(0)={phi0:.4f}  N={N:.3f}")
        plt.plot(r, phi, label=f"rho={rho}, N={N:.2f}")
    plt.xlim(0, 16) # Mismos que en el paper
    plt.xlabel("r")
    plt.ylabel("phi")
    plt.title(" Curvas de Solitones estacionarios(phi frente a r)")
    plt.legend()
    plt.tight_layout()
    plt.subplot(1,2,2)
    lista_mu = -np.concatenate([np.geomspace(0.005, 0.05, 6),
                                np.linspace(0.08, 1.0, 7)])
    for rho in (0.0, 0.2, 0.5):
        Ns, mus = [], []
        for mu in lista_mu:
            s = soliton(mu, rho)
            if s is not None:
                Ns.append(s[2])
                mus.append(mu)
        plt.plot(Ns, mus, "o-", ms=3, label=f"rho={rho}")
    plt.xlabel("N")
    plt.ylabel("mu")
    plt.xlim(5, 8.5) # Mismos que en el paper
    plt.legend()
    plt.title("Curvas de solitones estacionarios(mu frente a N)")
    plt.tight_layout()
    plt.show()

    