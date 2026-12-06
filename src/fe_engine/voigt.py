"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2026-05-11
Last Modified: 2026-07-01

License: MIT
"""

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Helper: Voigt <-> tensor conversions (JAX-compatible)
# ---------------------------------------------------------------------------

# Voigt ordering: 11, 22, 33, 12, 23, 13  (engineering shear strains for E_v)
_VOIGT_IJ = [(0,0),(1,1),(2,2),(0,1),(1,2),(0,2)]

_VI = jnp.array([i for i, j in _VOIGT_IJ])
_VJ = jnp.array([j for i, j in _VOIGT_IJ])
_VOIGT_SCALE = jnp.where(_VI == _VJ, 1.0, 0.5)  # halve off-diagonal (γ → ε)


def voigt_to_strain_tensor(E_v: jax.Array) -> jax.Array:

    """Green-Lagrange strain (Voigt, engineering shear)."""

    scaled = E_v * _VOIGT_SCALE
    E = jnp.zeros((3, 3)).at[_VI, _VJ].set(scaled).at[_VJ, _VI].set(scaled)

    return E


def voigt_strain_to_C(E_v: jax.Array) -> jax.Array:

    """Green-Lagrange strain (Voigt, engineering shear) → right Cauchy-Green C."""
    
    E = voigt_to_strain_tensor(E_v)
    
    return 2.0 * E + jnp.eye(3)


def stress_tensor_to_voigt(S: jax.Array) -> jax.Array:
    
    """Symmetric 3×3 PK2 tensor → Voigt vector (6,)."""
    
    return jnp.array([S[i, j] for i, j in _VOIGT_IJ])


def voigt_to_stress_tensor(voigt: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Convert 6-component Voigt stress vector to full 3x3 symmetric stress tensor.
    Voigt order: [s11, s22, s33, s12, s23, s13]
    """
    s11, s22, s33, s12, s23, s13 = voigt
    return np.array([
        [s11, s12, s13],
        [s12, s22, s23],
        [s13, s23, s33]
    ])

def tensor4_to_voigt(C4: jax.Array) -> jax.Array:

    """
    Fourth-order elasticity tensor (3,3,3,3) → Voigt (6,6) matrix.
    Uses minor + major symmetry.
    """
    
    idx = _VOIGT_IJ
    
    return jnp.array([[C4[i,j,k,l] for (k,l) in idx] for (i,j) in idx])
