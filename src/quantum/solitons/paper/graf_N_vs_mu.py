import numpy as np
import matplotlib.pyplot as plt
from scipy.special import k0, k1
from src.tools.integradores import rk4

R = 2.0
dr = 2e-3                                   # algo más grueso para que sea rápido
r = np.arange(1e-6, R + dr, dr)

def integrar(phi0, mu, rho):
    def g(rr):
        return 1.0 if rr > rho else 0.0
    def f(y, rr):
        u, v = y
        return np.array([v, -v/rr - 2*mu*u - 2*g(rr)*u**3])
    c = -(mu*phi0 + g(r[0])*phi0**3)
    U = rk4(f, r, np.array([phi0, c*r[0]]), dr)
    return U[:, 0], U[:, 1]

def F(phi0, mu, rho):
    k = np.sqrt(-2*mu)
    phi, dphi = integrar(phi0, mu, rho)
    return dphi[-1]*k0(k*R) + k*k1(k*R)*phi[-1]

def biseccion(a, b, mu, rho, tol=1e-8):
    Fa = F(a, mu, rho)
    while b - a > tol:
        m = 0.5*(a + b)
        Fm = F(m, mu, rho)
        if Fa*Fm <= 0:
            b = m
        else:
            a, Fa = m, Fm
    return 0.5*(a + b)

def buscar_raices(mu, rho):
    phi0s = np.linspace(0.05, 4.0, 80)
    Fs = np.array([F(p, mu, rho) for p in phi0s])
    mins = np.array([integrar(p, mu, rho)[0].min() for p in phi0s])
    return [biseccion(phi0s[i], phi0s[i+1], mu, rho)
            for i in range(len(phi0s) - 1)
            if Fs[i]*Fs[i+1] < 0 and mins[i] > 0 and mins[i+1] > 0]

def norma(phi0, mu, rho):
    k = np.sqrt(-2*mu)
    phi, _ = integrar(phi0, mu, rho)
    y = phi**2 * r
    N_dentro = np.sum(0.5*(y[1:] + y[:-1]) * np.diff(r))      # trapecio
    N_fuera = phi[-1]**2 / k0(k*R)**2 * R**2/2 * (k1(k*R)**2 - k0(k*R)**2)
    return 2*np.pi*(N_dentro + N_fuera)

# --- Curva mu(N) para varios rho ---
mus = -np.logspace(-2.3, 0, 25)              # de -0.005 a -1
plt.figure(figsize=(6, 5))

for rho in (0.0, 0.2, 0.5):
    puntos = []
    for mu in mus:
        for p0 in buscar_raices(mu, rho):
            puntos.append((norma(p0, mu, rho), mu))
    puntos = np.array(puntos)
    plt.plot(puntos[:, 0], puntos[:, 1], 'o-', ms=3, label=f'rho={rho}')

    i = np.argmin(puntos[:, 0])              # punto de giro = mínimo de N
    print(f"rho={rho}: punto de giro N = {puntos[i,0]:.3f} en mu = {puntos[i,1]:.4f}")
    plt.plot(puntos[i, 0], puntos[i, 1], 'k*', ms=12)

plt.xlabel('N'); plt.ylabel('$\\mu$'); plt.xlim(5, 9); plt.legend()
plt.show()