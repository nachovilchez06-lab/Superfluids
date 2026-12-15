"""
Quantum Turbulence Example
==========================

Ejemplo de uso de las herramientas de turbulencia cuántica con el simulador unificado.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.tools.grids import Grid3D
from src.tools.quantum_turbulence import (
    create_random_vortex_tangle,
    create_kolmogorov_spectrum_vortices,
    create_qt_initial_state,
    compute_qt_diagnostics,
    compute_energy_spectrum_3d,
    QTInitialCondition,
    KolmogorovQTIC
)
import numpy as np
import matplotlib.pyplot as plt


def test_vortex_tangle():
    """Test creation of vortex tangle and initial state."""
    print("=== Test: Vortex Tangle Creation ===")

    # 3D Grid
    grid = Grid3D(N_x=64, x_min=-16, x_max=16,
                  N_y=64, y_min=-16, y_max=16,
                  N_z=64, z_min=-16, z_max=16)

    # Create random vortex tangle
    vortex_lines = create_random_vortex_tangle(grid, n_rings=20, seed=42)
    print(f"Created {len(vortex_lines)} vortex rings")

    # Create initial state
    rho, vx, vy, vz = create_qt_initial_state(grid, vortex_lines,
                                               background_density=1.0,
                                               core_radius=0.3)

    print(f"rho shape: {rho.shape}")
    print(f"rho range: [{rho.min():.4f}, {rho.max():.4f}]")
    print(f"vx range: [{vx.min():.4f}, {vx.max():.4f}]")

    # Compute diagnostics
    diag = compute_qt_diagnostics(t=0.0, rho=rho, vx=vx, vy=vy, vz=vz, grid=grid)
    print(f"Initial energy: {diag.total_energy:.4f}")
    print(f"Vortex line density: {diag.vortex_line_density:.4f}")
    print(f"Helicity: {diag.helicity:.4f}")
    print(f"Enstrophy: {diag.enstrophy:.4f}")

    # Plot energy spectrum
    k, Ek = compute_energy_spectrum_3d(vx, vy, vz, grid)
    plt.figure(figsize=(8, 5))
    plt.loglog(k, Ek, 'o-', label='Initial spectrum')
    # Kolmogorov reference
    mask = (k > 2) & (k < 10)
    if np.any(mask):
        plt.loglog(k[mask], Ek[mask][0] * (k[mask]/k[mask][0])**(-5/3), '--',
                   label=r'$k^{-5/3}$ (Kolmogorov)')
    plt.xlabel('k')
    plt.ylabel('E(k)')
    plt.title('Energy Spectrum - Initial Quantum Turbulence')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('figures/qt_spectrum_initial.png', dpi=150)
    plt.close()

    print("\nSaved spectrum to figures/qt_spectrum_initial.png")


def test_kolmogorov_spectrum():
    """Test Kolmogorov spectrum initial condition."""
    print("\n=== Test: Kolmogorov Spectrum QT ===")

    grid = Grid3D(N_x=64, x_min=-16, x_max=16,
                  N_y=64, y_min=-16, y_max=16,
                  N_z=64, z_min=-16, z_max=16)

    # Create with Kolmogorov spectrum
    vortex_lines = create_kolmogorov_spectrum_vortices(
        grid, n_modes=50, k_min=2.0, k_max=20.0, seed=123
    )
    print(f"Created {len(vortex_lines)} vortex modes")

    rho, vx, vy, vz = create_qt_initial_state(grid, vortex_lines)

    # Spectrum
    k, Ek = compute_energy_spectrum_3d(vx, vy, vz, grid)

    plt.figure(figsize=(8, 5))
    plt.loglog(k, Ek, 'o-', label='Spectrum')
    # Ref line
    kmid = k[len(k)//3]
    Emid = Ek[len(Ek)//3]
    plt.loglog(k, Emid * (k/kmid)**(-5/3), '--', label=r'$k^{-5/3}$')
    plt.xlabel('k')
    plt.ylabel('E(k)')
    plt.title('Kolmogorov Spectrum Quantum Turbulence')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('figures/qt_spectrum_kolmogorov.png', dpi=150)
    plt.close()

    print("Saved to figures/qt_spectrum_kolmogorov.png")


def test_qt_initial_condition_class():
    """Test the QTInitialCondition class (compatible with simulator.py)."""
    print("\n=== Test: QTInitialCondition Class ===")

    grid = Grid3D(N_x=64, x_min=-16, x_max=16,
                  N_y=64, y_min=-16, y_max=16,
                  N_z=64, z_min=-16, z_max=16)

    # Using the class (compatible with simulator.py IC interface)
    ic = QTInitialCondition(n_rings=30, min_radius=2.0, max_radius=8.0, seed=999)
    rho, vx, vy, vz = ic.build(grid, None)
    print(f"Density shape: {rho.shape}")
    print(f"Mean density: {np.mean(rho):.4f}")

    # Kolmogorov class
    ic2 = KolmogorovQTIC(n_modes=50, k_min=2.0, k_max=20.0, seed=111)
    rho2, vx2, vy2, vz2 = ic2.build(grid, None)
    print(f"Kolmogorov mean density: {np.mean(rho2):.4f}")

    # Energy spectra comparison
    k1, E1 = compute_energy_spectrum_3d(vx, vy, vz, grid)
    k2, E2 = compute_energy_spectrum_3d(vx2, vy2, vz2, grid)

    plt.figure(figsize=(8, 5))
    plt.loglog(k1, E1, 'o-', label='Random tangle', alpha=0.7)
    plt.loglog(k2, E2, 's-', label='Kolmogorov spectrum', alpha=0.7)
    plt.loglog(k1, E1[len(E1)//3] * (k1/k1[len(k1)//3])**(-5/3), '--', label=r'$k^{-5/3}$')
    plt.xlabel('k')
    plt.ylabel('E(k)')
    plt.title('Energy Spectra Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('figures/qt_spectrum_comparison.png', dpi=150)
    plt.close()

    print("Saved to figures/qt_spectrum_comparison.png")


def test_diagnostics():
    """Test diagnostics computation over dummy evolution."""
    print("\n=== Test: Diagnostics ===")

    grid = Grid3D(N_x=64, x_min=-16, x_max=16,
                  N_y=64, y_min=-16, y_max=16,
                  N_z=64, z_min=-16, z_max=16)

    ic = QTInitialCondition(n_rings=30, seed=42)
    rho, vx, vy, vz = ic.build(grid, None)

    # Compute diagnostics at t=0
    diag0 = compute_qt_diagnostics(0.0, rho, vx, vy, vz, grid)
    print(f"t=0: E={diag0.total_energy:.4f}, L/V={diag0.vortex_line_density:.4f}")

    # Simulate small perturbation
    vx_pert = vx + 0.01 * np.random.randn(*vx.shape)
    vy_pert = vy + 0.01 * np.random.randn(*vy.shape)
    vz_pert = vz + 0.01 * np.random.randn(*vz.shape)

    diag1 = compute_qt_diagnostics(0.1, rho, vx_pert, vy_pert, vz_pert, grid)
    print(f"t=0.1: E={diag1.total_energy:.4f}, L/V={diag1.vortex_line_density:.4f}")


if __name__ == "__main__":
    # Create figures directory
    os.makedirs("figures", exist_ok=True)

    test_vortex_tangle()
    test_kolmogorov_spectrum()
    test_qt_initial_condition_class()
    test_diagnostics()

    print("\n=== All tests passed! ===")