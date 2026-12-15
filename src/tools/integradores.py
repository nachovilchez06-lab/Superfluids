import numpy as np
import pyfftw
import pyfftw.interfaces.numpy_fft  as fftw

#Euler:
def euler(f,t,y0,h):

    y0 = np.asarray(y0)

    Nt = len(t)


    Y = np.zeros((Nt,) + y0.shape)
    Y[0] = y0

    for n in range(Nt-1):
        h_n=t[n+1]-t[n]
        Y[n+1] = Y[n] + h_n*f(Y[n], t[n])

    return Y

def euler1(f,t,y0):
    y0 = np.asarray(y0)

    Nt = len(t)


    Y = np.zeros((Nt,) + y0.shape)
    Y[0] = y0

    for n in range(Nt-1):
        h_n=t[n+1]-t[n]
        Y[n+1] = Y[n] + h_n*f(Y[n], t[n])

    return Y
#Euler implicito:
def euler2(f,t,y0):
    y0 = np.asarray(y0)
    Nt = len(t)
    Y = np.zeros((Nt,) + y0.shape)
    Y[0] = y0
    for n in range(Nt-1):
        h_n=t[n+1]-t[n]
        Y[n+1] = Y[n] + h_n*f(Y[n], t[n+1])
    return Y
#Metodo Runge kutta 4(rk4):
def rk4(f,t,y0,h):

    y0=np.asarray(y0)
    Nt=len(t)

    y = np.zeros((Nt,)+y0.shape,dtype=y0.dtype)

    y[0] = y0
    for n in range(Nt - 1):
        tn = t[n]
        yn = y[n]
        h = t[n+1] - t[n]

        k1 = f(yn, tn)
        k2 = f(yn + 0.5*h*k1, tn + h*0.5)
        k3 = f(yn + 0.5*k2*h, tn + h*0.5)
        k4 = f(yn + h*k3,   tn + h)

        y[n+1] = yn + (h/6)*(k1 + 2*k2 + 2*k3 + k4)
    return y
#Leapfrog:
def leapfrog(r0, v0, t,accel,h):
    Nt =len(t)
    r0= np.asarray(r0)
    v0= np.asarray(v0)
    R=np.zeros((Nt,)+r0.shape)
    V=np.zeros((Nt,)+v0.shape)
    R[0], V[0] = r0, v0

    # half-kick inicial
    a = accel(R[0])
    h0 = t[ 1] - t[0]
    v_half = V[0] + 0.5 * h0 * a

    # bucle principal
    for n in range(Nt - 1):
        h_n=t[n+1] - t[n]
        R[n+1] = R[n] + h_n * v_half
        a = accel(R[n+1])
        V[n+1] = v_half + 0.5 * h_n * a
        v_half = v_half + h_n * a

    return R, V
#Velocity-Verlet(familia de Leapfrog):
def velocity_verlet(r0, v0, t, accel,h):

    r0 = np.asarray(r0)
    v0 = np.asarray(v0)

    Nt = len(t)


    R = np.zeros((Nt,) + r0.shape)
    V = np.zeros((Nt,) + v0.shape)

    R[0] = r0
    V[0] = v0

    a = accel(R[0])

    for n in range(Nt-1):
        h_n = t[n + 1] - t[n]
        R[n+1] = R[n] + V[n]*h_n + 0.5*h_n*h_n*a

        a_new = accel(R[n+1])

        V[n+1] = V[n] + 0.5*h*(a + a_new)

        a = a_new

    return R, V
def splitstep_fourier(psi0, t, dt, V, g, k, mask):
    Nt = len(t)
    psi = np.zeros((Nt,) + psi0.shape, dtype=psi0.dtype)
    psi[0] = psi0

    E_L_half = np.exp(-1j * (k**2 / 2) * (dt / 2))
    for n in range(Nt - 1):
        # Medio paso lineal en el espacio de Fourier
        psi_k= fftw.fft(psi[n])
        psi_k *= E_L_half
        psi_fase1 = fftw.ifft(psi_k)
        # Paso no lineal en el espacio real

        fase_no_lineal = V + g * np.abs(psi_fase1)**2
        E_N = np.exp(-1j * fase_no_lineal * dt)  # Exponencial del operador completo
        
        psi_fase2 = psi_fase1 * E_N  
        
        # 3. MEDIO PASO LINEAL (Espacio de Fourier)
        psi_k2 = fftw.fft(psi_fase2)
        psi_k2 *= E_L_half
        psi[n + 1] = fftw.ifft(psi_k2)
        
    return psi


        
def strang(psi0, t, dt, V, g, k, mask):

    Nt = len(t)
    psi = np.zeros((Nt,) + psi0.shape, dtype=np.complex128)
    psi[0] = psi0

    # Operador cinético
    E_L = np.exp(-1j * 0.5 * k**2 * dt)

    for n in range(Nt - 1):

        # Medio paso potencial + no lineal
        fase = V + g*np.abs(psi[n])**2
        psi_half = psi[n] * np.exp(-1j * fase * dt/2)

        # Paso completo cinético
        psi_k = fftw.fft(psi_half)

        # Dealiasing opcional
        psi_k[~mask] = 0.0

        psi_k *= E_L

        psi_half = fftw.ifft(psi_k)

        # Segundo medio paso potencial + no lineal
        fase = V + g*np.abs(psi_half)**2
        psi_new = psi_half * np.exp(-1j * fase * dt/2)

        psi[n+1] = psi_new

    return psi
    