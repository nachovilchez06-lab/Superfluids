# Superfluidos Phyton — Investigación

Simulaciones numéricas en Python de física cuántica y clásica: superfluidos (modelo de dos fluidos de Landau), vórtices cuánticos, solitones de la ecuación de Schrödinger no lineal, espetro de Bogoliubov, fluidos clásicos (Burgers, convección, difusión), ecuaciones de calor y problemas N-body.

## Índice

1. [Estructura del repositorio](#estructura-del-repositorio)
2. [Requisitos e instalación](#requisitos-e-instalación)
3. [Descripción por módulos](#descripción-por-módulos)
4. [Guardado de datos: `np.savez` sin compresión](#guardado-de-datos-npsavez-sin-compresión)
5. [Ejecución](#ejecución)
6. [Notas técnicas](#notas-técnicas)

---

## Estructura del repositorio

```
Superfluidos Phyton/
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── .python-version
├── data/
│   └── simulation_outputs/
│       ├── fluids/
│       ├── pdes/
│       ├── previous_nbody/
│       └── quantum/
├── figures/
│   
│   
│   
│      
└── src/
    ├── quantum/
    │   ├── bogoliubov/
    │   │   ├── bogoliubov.py
    │   │   └── visualization_bogoliubov.py
    │   ├── solitons/
    │   │   ├── bright/
    │   │   │   ├── schrobrillante_libre.py
    │   │   │   └── schrobrillante_osc.py
    │   │   ├── dark/
    │   │   │   ├── schrooscuro_libre.py
    │   │   │   └── schrooscuro_osc.py
    │   │   ├── linear/
    │   │   │   ├── schrolineal_finito.py
    │   │   │   ├── schrolineal_libre.py
    │   │   │   └── schrolineal_osc.py
    │   │   ├── noise/
    │   │   │   ├── casolibre_libre.py
    │   │   │   ├── ruido_solbrillante_gaussbarrier.py
    │   │   │   ├── ruido_solbrillante_libre.py
    │   │   │   ├── ruido_solbrillante_osc.py
    │   │   │   ├── ruido_solitonlibre_caja.py
    │   │   │   ├── ruido_solitonlibre_libre_potential.py
    │   │   │   ├── ruido_solitonlibre_oscilador.py
    │   │   │   ├── ruido_soloscuro_gaussianbarrier.py
    │   │   │   ├── ruido_soloscuro_libre.py
    │   │   │   └── ruido_soloscuro_oscilador.py
    │   │   ├── nonlinearSchr1Dst.py
    │   │   └── paper/
    │   │       ├── breather_generator.py
    │   │       ├── breather_visualization.py
    │   │       ├── delta_dirac.py
    │   │       ├── graf_N_vs_mu.py
    │   │       ├── narrow_ring_model.py
    │   │       ├── narrow_ring_sim_generator.py
    │   │       ├── narrow_ring_visualization.py
    │   │       ├── stable_soliton_generator_1.py
    │   │       ├── stationarysoliton_1.py
    │   │       ├── unstable_out_soliton_generator.py
    │   │       ├── unstable_soliton_2d_radial.py
    │   │       ├── visualization_stable_soliton_2d.py
    │   │       ├── visualization_unstable_out_soliton_2d.py
    │   │       └── visualization_unstable_soliton_2d.py
    │   ├── superfluids_ns/
    │   │   ├── landau normal.py
    │   │   ├── phy.py
    │   │   ├── phy2.py
    │   │   ├── resultados.py
    │   │   ├── resultados_normal.py
    │   │   ├── resultados_normalj.py
    │   │   ├── simulador.py
    │   │   └── figures/
    │   │       ├── landau normal_problema1_espaciotiempo.png
    │   │       ├── landau normal_problema1_parte_normal.mp4
    │   │       ├── landau normal_problema2_3x3.mp4
    │   │       ├── landau normal_problema2_espaciotiempo.png
    │   │       ├── landau normalv1.mp4
    │   │       ├── landau normalv2.mp4
    │   │       ├── superfluidvortices_NS_pypde_3x3.mp4
    │   │       └── superfluidvortices_NS_pypde_espaciotiempo.png
    │   └── vortices/
    │       ├── single_vortex.py
    │       ├── vort_dipole.py
    │       ├── vort_libre.py
    │       ├── vort_oscillator.py
    │       ├── vort_oscillator_angular.py
    │       └── vortix_dipole.py
    ├── fluids/
    │   ├── __init__.py
    │   ├── burger2Dvect.py
    │   ├── burgers_1D.py
    │   ├── Burgers2D.py
    │   ├── conveccion2D.py
    │   ├── conveccion2Dnonlinear.py
    │   ├── convection_1D.py
    │   ├── convection_nonlinear_1D.py
    │   ├── difusion1D.py
    │   └── difusion2D.py
    ├── pdes/
    │   ├── __init__.py
    │   ├── ecucalor2.py
    │   ├── ecucalor2D.py
    │   ├── ecucalor3D.py
    │   └── ecucalorbonito.py
    ├── previous_nbody/
    │   ├── __init__.py
    │   ├── armonico.py
    │   ├── atractorLorentz.py
    │   ├── erdos.py
    │   ├── problema2cuerpos.py
    │   ├── problema3cuerpos.py
    │   ├── problemaNcuerpos.py
    │   └── transformada.py
    └── tools/
        ├── __init__.py
        ├── animation1d.py
        ├── animation2db.py
        ├── animation2dcompleta.py
        ├── grids.py
        ├── hidrosolver.py
        ├── integradores.py
        ├── landau_solver.py
        ├── plots2D.py
        ├── potentials.py
        ├── spacetime_animator.py
        ├── splistepsfourier.py
        ├── strangstep.py
        └── wavefunction.py
```




---

## Requisitos e instalación

Python >= 3.12. Las dependencias están declaradas en `pyproject.toml`:

```
cupy-cuda12x>=14.3.0
cython>=3.3.2
dedalus>=3.0.5
h5py>=3.16.0
matplotlib>=3.11.2
mpi4py>=4.1.2
numpy>=2.5.5
pandas>=3.1.2
pyfftw>=0.15.1
scipy>=1.18.1
setuptools>=84.2.1
wheel>=0.48.0
```

Instalación recomendada con **uv**:

```bash
uv sync
```

O con **pip**:

```bash
pip install -e .
```

El proyecto incluye un entorno virtual en `.venv/` (activar con `.venv\Scripts\activate` en Windows) y fija la versión de Python mediante `.python-version`.

---

## Descripción por módulos

### `src/quantum/` — Física cuántica

Contains the core quantum simulation modules:

- **`bogoliubov/`**: cálculo del espetro de Bogoliubov de un superfluido y comparación entre frecuencias simuladas y teóricas.
- **`solitons/`**: solitones de la ecuación de Schrödinger no lineal (Gross–Pitaevskii), organizados en:
  - `bright/`: solitones brillantes (libres y en oscilador).
  - `dark/`: solitones oscuros (libres y en oscilador).
  - `linear/`: ecuación de Schrödinger lineal (libre, en caja finita y en oscilador).
  - `noise/`: solitones con ruido, variantes brillante y oscura.
  - `paper/`: generadores y visualizaciones asociados a artículos/publicaciones.
  - `nonlinearSchr1Dst.py`: Schrödinger no lineal 1D.
- **`superfluids_ns/`**: simulador del modelo de dos fluidos de Landau (componente normal + superfluido), con scripts de resultados y figuras/vídeos generados.
- **`vortices/`**: vórtice simple, dipol de vórtices, vórtices libres y vórtices en oscilador (incluido oscilador angular).

### `src/fluids/` — Fluidos clásicos

Simulaciones de ecuación de Burgers, convección y difusión en 1D y 2D.

### `src/pdes/` — Ecuaciones en derivadas parciales

Ecuación de calor en 1D, 2D y 3D, más una versión con visualización mejorada (`ecucalorbonito.py`).

### `src/previous_nbody/` — Problemas N-body

Problemas de 2, 3 y N cuerpos, oscilador armónico y atractor de Lorentz.

### `src/tools/` — Utilidades compartidas

Módulos de apoyo usados por el resto del proyecto: construcción de redes/grillas (`grids.py`), solvers hidrodinámicos, integradores numéricos, solver de Landau, gráficos 2D, potenciales, función de onda, paso split por Fourier, paso de Strang, y animaciones 1D/2D/espacio-tiempo.

---

## Guardado de datos: `np.savez` sin compresión

Todos los scripts de simulación guardan sus resultados en archivos `.npz` con **`np.savez` sin compresión**. Ningún archivo usa `np.savez_compressed`, de forma que los archivos se cargan rápido con `np.load` y es sencillo inspeccionar cada array.

Ejemplo de lectura:

```python
import numpy as np

data = np.load("resultado.npz")
for clave in data.files:
    print(clave, data[clave].shape, data[clave].dtype)

psi = data["psi"]
```

---

## Ejecución

Cada módulo funciona como script independiente desde la raíz del proyecto:

```bash
python src/quantum/vortices/single_vortex.py
python src/quantum/superfluids_ns/phy.py
python src/quantum/solitons/bright/schrobrillante_libre.py
python src/fluids/burgers_1D.py
python src/pdes/ecucalor2D.py
python src/previous_nbody/problema3cuerpos.py
```

Los scripts sueltos de `Quantum Simulations/` se lanzan directamente:

```bash
python "Quantum Simulations/Superfluids NS/simulador .py"
```

---

## Notas técnicas

- Las dependencias se gestionan con **uv** (`uv.lock`, `pyproject.toml`) y la versión de Python está fijada en `.python-version`.
- Algunas simulaciones usan aceleración por GPU vía **CuPy** (`cupy-cuda12x`).
- Varios nombres de archivo contienen espacios (por ejemplo `landau normal.py`, `simulador .py`, `vort oscilator angular.py`), por lo que se recomienda poner las rutas entre comillas en la terminal.
- Los datos generados se escriben bajo carpetas como `Simulation data/` o `Vortices/` junto al script que los genera, y las figuras en `figures/`.
