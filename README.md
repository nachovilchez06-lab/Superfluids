# Superfluidos Phyton — Simulation Project

Research codebase for superfluid dynamics, quantum simulations, and PDE solvers.

## Structure

```
.
├── data/                      # Simulation output data (gitignored)
│   └── simulation_outputs/
│       ├── fluids/            # Burgers, convection, diffusion data
│       ├── quantum/
│       │   ├── solitons/      # Bright/dark solitons, noise studies
│       │   │   ├── noise/     # Noise simulation data
│       │   ├── vortices/      # Vortex dipole/single data
│       │   ├── bogoliubov/    # Bogoliubov spectrum data
│       │   └── superfluids_ns/# Navier-Stokes superfluid data
│       ├── pdes/              # Heat equation data
│       └── previous_nbody/    # N-body simulation data
│
├── src/                       # Source code
│   ├── fluids/                # Classical fluid simulations
│   │   ├── burgers_1D.py
│   │   ├── Burgers2D.py
│   │   ├── burger2Dvect.py
│   │   ├── convection_1D.py
│   │   ├── convection_nonlinear_1D.py
│   │   ├── conveccion2D.py
│   │   ├── conveccion2Dnonlinear.py
│   │   ├── difusion1D.py
│   │   └── difusion2D.py
│   │
│   ├── pdes/                  # PDE solvers (heat equation)
│   │   ├── ecucalor2.py
│   │   ├── ecucalor2D.py
│   │   ├── ecucalor3D.py
│   │   └── ecucalorbonito.py
│   │
│   ├── previous_nbody/        # N-body gravitational simulations
│   │   ├── problema2cuerpos.py
│   │   ├── problema3cuerpos.py
│   │   └── problemaNcuerpos.py
│   │
│   ├── quantum/               # Quantum simulations
│   │   ├── bogoliubov/        # Bogoliubov theory
│   │   ├── solitons/          # Nonlinear Schrödinger solitons
│   │   │   ├── linear/        # Linear case (free, trapped, oscillator)
│   │   │   ├── bright/        # Bright solitons
│   │   │   ├── dark/          # Dark solitons
│   │   │   ├── paper/         # Paper-specific generators/visualizations
│   │   │   └── noise/         # Noise/perturbation studies
│   │   ├── vortices/          # Vortex dynamics
│   │   └── superfluids_ns/    # Two-fluid Navier-Stokes superfluid model
│       ├── simulator.py   # Unified simulator (Euler 2-fluid, GP, bright soliton)
│       ├── soliton_superfluid.py
│       ├── model_two_fluids_particle.py
│       └── dipole_vortical_navier_stokes.py
│   │
│   └── tools/                 # Shared utilities
│       ├── animation1d.py
│       ├── animation2db.py
│       ├── animation2dcompleta.py
│       ├── grids.py
│       ├── hidrosolver.py
│       ├── integradores.py
│       ├── plots2D.py
│       ├── potentials.py
│       ├── quantum_turbulence.py  # Vortex tangles, Biot-Savart, QT diagnostics
│       ├── spacetime_animator.py
│       ├── splistepsfourier.py
│       ├── strangstep.py
│       ├── style.py
│       └── wavefunction.py
│
├── figures/                   # Output plots, videos, images
│   ├── *.png
│   ├── *.mp4
│   └── *.gif
│
└── extra/                     # Miscellaneous notebooks/data
    ├── kg.ipynb
    └── xolito-health.json
```

## Key Modules

| Module | Purpose |
|--------|---------|
| `src/fluids/` | Classical PDEs: Burgers, convection, diffusion |
| `src/pdes/` | Heat equation solvers (1D/2D/3D) |
| `src/quantum/solitons/` | NLS solitons: bright, dark, breathers, noise studies |
| `src/quantum/vortices/` | Quantum vortex dynamics |
| `src/quantum/superfluids_ns/` | Two-fluid Navier-Stokes for superfluids + QT (unified `simulator.py`) |
| `src/quantum/bogoliubov/` | Bogoliubov excitation spectrum |
| `src/tools/` | Reusable numerics: integrators, grids, Fourier tools, plotting |
| `src/tools/quantum_turbulence.py` | Quantum turbulence: vortex tangles, Biot-Savart, energy spectra, diagnostics |

## Data

Large `.npz` simulation outputs are in `data/simulation_outputs/` and **gitignored**. To regenerate, run the corresponding simulation scripts in `src/`.

## Getting Started

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows

# Install dependencies
pip install numpy scipy matplotlib

# Run unified superfluid simulator (2D models)
python -m src.quantum.superfluids_ns.simulator vortex_dipole 50.0
python -m src.quantum.superfluids_ns.simulator bright_soliton 50.0
python -m src.quantum.superfluids_ns.simulator gp 10.0

# Run 3D quantum turbulence simulations
python -m src.quantum.superfluids_ns.simulator quantum_turbulence 1.0
python -m src.quantum.superfluids_ns.simulator kolmogorov_turbulence 1.0
```

### Programmatic Usage

```python
from src.quantum.superfluids_ns.simulator import (
    SuperfluidSimulator, SimConfig, GridConfig, TimeConfig,
    PhysicsConfig, OutputConfig,
    make_vortex_dipole_sim, make_bright_soliton_sim, make_gp_sim,
    make_quantum_turbulence_sim, make_kolmogorov_turbulence_sim
)

# Vortex dipole (Euler 2-fluid, 2D)
sim = make_vortex_dipole_sim(Nx=256, Ny=256, T=50.0)
sim.run()

# Bright soliton (quasi-1D, 2D)
sim = make_bright_soliton_sim(Nx=128, Ny=16, T=50.0)
sim.run()

# Gross-Pitaevskii (2D)
sim = make_gp_sim(Nx=256, Ny=256, T=10.0)
sim.run()

# Quantum turbulence (3D Euler + vortex tangle)
sim = make_quantum_turbulence_sim(
    Nx=64, Ny=64, Nz=64,
    Lx=32.0, Ly=32.0, Lz=32.0,
    T=1.0, n_rings=50
)
sim.run()

# Kolmogorov turbulence (3D, k^{-5/3} spectrum)
sim = make_kolmogorov_turbulence_sim(
    Nx=64, Ny=64, Nz=64,
    Lx=32.0, Ly=32.0, Lz=32.0,
    T=1.0, n_modes=100
)
sim.run()

# Full config control
config = SimConfig(
    grid=GridConfig(Nx=256, Ny=256, Lx=40.0, Ly=40.0, dimension=2),
    time=TimeConfig(dt=0.025, T=50.0),
    physics=PhysicsConfig(g=1.0, n=1.0, d=8.0, omega=0.1),
    output=OutputConfig(filename="my_sim.npz"),
    model="vortex_dipole"
)
sim = SuperfluidSimulator(config)
sim.run()
```

## Naming Conventions

- **Files**: `snake_case.py`
- **Data**: descriptive names with parameters (e.g., `schro_oscuro_v2.0_g2.0_osc.npz`)
- **Figures**: descriptive names matching simulation

## Notes

- Old directory names with spaces/special chars have been normalized
- Duplicate `Vortices/Vortices/` folder removed
- Typo `Previous numerical simulationss` → `previous_nbody`