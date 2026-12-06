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

    # second Piola-Kirchhoff stress tensor
    PK2: NDArray[float64] = lam * trace(voigt_to_strain_tensor(E_p)) * eye(3) + 2 * mu * voigt_to_strain_tensor(E_p)

    # full (fourth-order) consistent material tangent operator
    C_SE: NDArray[float64] = lam * einsum('IJ,KL->IJKL', eye(3), eye(3)) + 2 * mu * 1/2 * (einsum('IK,JL->IJKL', eye(3), eye(3)) + einsum('IL,JK->IJKL', eye(3), eye(3)))

    # exploit minor symmetries and convert to Voigt notation
    D_SE: NDArray[float64] = tensor4_to_voigt(C_SE)

    return D_SE, stress_tensor_to_voigt(PK2)
