"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-06-16

License: MIT
"""

from numpy import array, zeros, append, size, reshape, transpose, matmul, identity, take, eye, sqrt, trace, outer, float64
from numpy import float64, einsum
from numpy.linalg import det, inv
from numpy.typing import NDArray

from src.fe_engine.voigt import stress_tensor_to_voigt, voigt_to_strain_tensor, tensor4_to_voigt


def StVenantKirchhoff(E_p: NDArray[float64], mat_par: dict[str, float]) -> tuple[NDArray[float64], NDArray[float64]]:
    """
    St. Venant–Kirchhoff material model for 3D

    references: Nonlinear Solid Mechanics (A Continuum Approach for Engineering) - G. A. Holzapfel (ISBN: 978-0-471-82319-3)

    Helmholtz free energy:
        ψ(E) = λ/2 (tr(E))² + μ tr(E²)                                    (6.151)

        so:   PK2  = ∂ψ(E)/∂E
              C_SE = ∂²ψ(E)/∂E²


    variable           meaning                                            reference
    --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    E                  Young's modulus                                    -
    nu                 Poisson's ratio                                    -

    lam                first Lamé constant                               
    mu                 second Lamé constant 

    PK2                second Piola-Kirchhoff stress tensor               -
    C_SE               consistent material tangent operator               -

    D_SE               Voigt-type representation of C_SE   (NFEM script chapter 4.2)
    """

    # unpack material parameters
    E: float = mat_par['E']
    nu: float = mat_par['nu']

    # compute Lamé constants
    lam: float = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu: float = E / (2.0 * (1 + nu))


    # exploit minor symmetries and convert to Voigt notation
    D_SE = zeros((6,6), dtype=float64, order='F')
    
    D_SE[0,0] = lam + 2.*mu
    D_SE[0,1] = lam
    D_SE[0,2] = lam
    D_SE[1,0] = lam
    D_SE[1,1] = lam + 2.*mu
    D_SE[1,2] = lam
    D_SE[2,0] = lam
    D_SE[2,1] = lam
    D_SE[2,2] = lam + 2.*mu
    D_SE[3,3] = mu
    D_SE[4,4] = mu
    D_SE[5,5] = mu
        
    # second Piola-Kirchhoff stress tensor
    PK2_p: NDArray[float64] = D_SE @ E_p

    return D_SE, PK2_p
