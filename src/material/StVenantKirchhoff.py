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
    --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    E                  Young's modulus                                    -
    nu                 Poisson's ratio                                    -
    lam                first Lamé constant
    mu                 second Lamé constant
    PK2                second Piola-Kirchhoff stress tensor               -
    C_SE               consistent material tangent operator               -
    D_SE               Voigt-type representation of C_SE   (NFEM script chapter 4.2)
    """

    # TODO: Unpack the material parameters from mat_par.
    #       You need Young's modulus E and Poisson's ratio nu.
    E: float = ...
    nu: float = ...

    # TODO: Compute the two Lamé constants from E and nu:
    #         lam = E·nu / ((1 + nu)(1 - 2·nu))
    #         mu  = E / (2(1 + nu))
    lam: float = ...
    mu: float = ...

    # TODO: Compute the second Piola-Kirchhoff stress tensor (3x3) by
    #       differentiating ψ w.r.t. E:
    #         PK2 = λ·tr(E)·I  +  2·μ·E
    #       Note: E_p arrives in Voigt notation, so convert it to a strain
    #       tensor first (voigt_to_strain_tensor). Use eye(3) for the
    #       identity and trace(...) for the trace.
    PK2: NDArray[float64] = ...

    # TODO: Build the full fourth-order consistent material tangent C_SE
    #       (the second derivative ∂²ψ/∂E²):
    #         C_SE_{IJKL} = λ·δ_IJ·δ_KL
    #                       + 2·μ·½·(δ_IK·δ_JL + δ_IL·δ_JK)
    #       Use einsum with the index strings 'IJ,KL->IJKL',
    #       'IK,JL->IJKL', and 'IL,JK->IJKL' on eye(3).
    C_SE: NDArray[float64] = ...

    # TODO: Exploit the minor symmetries and convert the fourth-order tensor
    #       C_SE into its 6x6 Voigt representation D_SE (tensor4_to_voigt).
    D_SE: NDArray[float64] = ...

    # TODO: Return D_SE together with PK2 converted to Voigt notation
    #       (stress_tensor_to_voigt). Mind the return order: (D_SE, PK2_voigt).
    return ...
