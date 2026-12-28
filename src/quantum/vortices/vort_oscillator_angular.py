import os
import sys
from src.tools.animation2dcompleta import ejecutar_secuencia_completa

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT_DIR)

DATA_DIR = os.path.join(ROOT_DIR, "data", "simulation_outputs", "quantum", "vortices")


def main():
    ruta_npz = os.path.join(DATA_DIR, "vort_realdipoleoscrep-1.npz")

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