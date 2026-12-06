"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-06-24

License: MIT
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt


def check_symmetry(K, tol=1e-6):
    
    diff = K - K.T
    norm = sp.linalg.norm(diff)
    print(f'Symmetry check ||K - K^T|| = {norm:.3e}')

    if norm < tol:
        print('✅ Matrix is symmetric')
    else:
        print('❌ Matrix is NOT symmetric')


def check_eigenvalues(K, k=12):
    print('\nEigenvalue check (smallest eigenvalues):')

    try:
        eigvals = spla.eigsh(
            K,
            k=k,
            sigma=0.0,
            which='LM',
            return_eigenvectors=False
        )
        print('Smallest eigenvalues:', eigvals)

        if np.any(eigvals < -1e-6):
            print('❌ Negative eigenvalues → formulation error')
        else:
            print('✅ No negative eigenvalues detected')

        zero_modes = np.sum(np.abs(eigvals) < 1e-6)
        if zero_modes > 0:
            print(f'⚠️ {zero_modes} near-zero eigenvalues → rigid body modes?')
        else:
            print('✅ No zero modes in sampled spectrum')

    except Exception as e:
        print('❌ Eigenvalue computation failed:', e)


def plot_sparsity_pattern(K, tol=1.e-6):
    
    plt.spy(K, precision=tol)
    plt.show()

