"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-06-16

License: MIT
"""

import time

import numpy as np

from collections.abc import Callable

from numpy import array, zeros, append, size, reshape, transpose, matmul, identity, take, repeat, ndarray, float64
from numpy.typing import NDArray

def kinetics(domain):
    """
    Loop over all elements in the domain, compute their local stresses
    and material tangents, and store the results back on the domain.
    """
    # TODO: Iterate over every element in the domain (domain.elements gives
    #       element IDs and their node IDs; only the element ID is needed here).
    #
    #   For each element:
    #     1. Retrieve the element's deformation gradient (domain.el_F[el_ID])
    #        and Green-Lagrange strain (domain.el_E[el_ID]).
    #     2. Retrieve the material model (domain.mat) and its parameters
    #        (domain.mat_par).
    #     3. Call element_kinetics(...) to obtain the material tangent (D_SE_e)
    #        and the 2nd Piola-Kirchhoff stress (PK2_e) for this element.
    #     4. Write D_SE_e into domain.el_D_SE[el_ID] and PK2_e into
    #        domain.el_PK2[el_ID].
    return


def element_kinetics(el_F: NDArray[float64], el_E: NDArray[float64], mat: Callable, mat_par: dict):
    """
    Computes the local stresses.

    Returns
    -------
    D_SE_e : NDArray[float64], shape (6, 6, ngp)
        Material tangent (dS/dE) at each Gauss point.
    PK2_e : NDArray[float64], shape (6, ngp)
        2nd Piola-Kirchhoff stress (Voigt notation) at each Gauss point.
    """
    F_e: NDArray[float64] = el_F
    E_e: NDArray[float64] = el_E

    # TODO: Determine the number of Gauss points (ngp) from the shape of el_F.
    #       The Gauss-point index is the last (third) axis of el_F.
    ngp: int = ...

    # Pre-allocate output arrays (Fortran-ordered, float64).
    D_SE_e: NDArray[float64] = np.zeros((6, 6, ngp), dtype='float64', order='F')
    PK2_e: NDArray[float64] = np.zeros((6, ngp), dtype='float64', order='F')

    # TODO: For each Gauss point p in 0 .. ngp-1:
    #         - Evaluate the material model `mat` at the strain of that Gauss
    #           point (E_e[:, p]) together with mat_par.
    #         - The material model returns (tangent, stress) for that point.
    #         - Store the tangent into D_SE_e[:, :, p] and the stress into
    #           PK2_e[:, p].

    return D_SE_e, PK2_e

