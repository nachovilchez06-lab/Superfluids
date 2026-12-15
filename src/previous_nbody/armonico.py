#%matplotlib inline
import matplotlib.pyplot as plt
#No tocar este espacio,funciona y no se porque al marcar variables como desconocidas

with open("armonico.txt","r",encoding="utf-8") as file:
    exec(file.read(),globals())


    # 4) Gráficas
    plt.figure(figsize=(8, 8))
#Grafica del espacio
    plt.subplot(2, 2, 1)
    plt.plot(t, xr, alpha=0.9, label='RK4')
    plt.plot(t, x, alpha=0.9, label='Euler',color='orange',linestyle='--')
    plt.xlabel('Tiempo t [s]')
    plt.ylabel('Posición x(t) [m]')
    plt.title('Posición vs tiempo')
    plt.legend(); plt.grid(True, ls=':')

    plt.subplot(2, 2, 2)
    plt.plot(t, vr, alpha=0.9, label='RK4')
    plt.plot(t, v, alpha=0.9, label='Euler',color='orange',linestyle='--')
    plt.xlabel('Tiempo t [s]')
    plt.ylabel('Velocidad v(t) [m/s]')
    plt.title('Velocidad vs tiempo')
    plt.legend(); plt.grid(True, ls=':')

    plt.subplot(2, 2, 3)
    plt.plot(t, ar, alpha=0.9, label='RK4')
    plt.plot(t, a, alpha=0.9, label='Euler',color='orange',linestyle='--')
    plt.xlabel('Tiempo t [s]')
    plt.ylabel('Aceleración a(t) [m/s²]')
    plt.title('Aceleración vs tiempo')
    plt.legend(); plt.grid(True, ls=':')

    plt.tight_layout()
    plt.show()
