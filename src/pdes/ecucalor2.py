import numpy as np
from integradores import euler2
from integradores import rk4

import pyfftw
import pyfftw.interfaces.numpy_fft as fftw
pyfftw.interfaces.cache.enable()
#Parametros iniciales:
L=2**5
N=128
x=np.linspace(0,L,N,endpoint=False)
dx=L/N #Paso espacial

kappa=0.1 #Coeficiente difusión
dt=1e-2 #Paso temporal que asegura estabilidad
tmax=200 #segundos
t=np.arange(0,tmax+dt,dt)

#Condiciones iniciales:
#u0 = 1 + np.sin(2*np.pi*x/L) \ + 0.5*np.sin(4*np.pi*x/L) \+ 0.3*np.sin(8*np.pi*x/L)
u0=1+np.sin(2*np.pi*x/L)
#u_g=fftw.fft(u0)
 # Numeros de onda
k = 2 * np.pi  * fftw.fftfreq(N, d=dx)

#Derivada:
def calor(u, t):
    u_h = fftw.fft(u) #BC impuestas por FFT
    u_xx_h = -(k**2) * u_h
    #u_xx_h =  u_h
    u_xx = np.real(fftw.ifft(u_xx_h))

    return kappa * u_xx


U=euler2(calor,t,u0)

u_final = U[-1]