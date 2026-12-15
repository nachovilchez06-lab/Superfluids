import os
from src.tools.animation2dcompleta import ejecutar_secuencia_completa


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ruta_npz = os.path.join(base_dir, "Vortices", "vort_imsingleosc-1.npz")

    # Abre primero la animación 2D (densidad, fase y flechas)
    # y, al cerrarla, abre la gráfica espacio-tiempo
    ejecutar_secuencia_completa(
        ruta_npz=ruta_npz,
        zoom=20.0,
        y_cut=0.0,
        fps=30,
    )


if __name__ == "__main__":
    main()