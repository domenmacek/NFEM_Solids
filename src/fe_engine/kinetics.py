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
    for el_ID, _el_nodeIDs in domain.elements.items():
        el_F = domain.el_F[el_ID]
        el_E = domain.el_E[el_ID]
        mat = domain.mat
        mat_par = domain.mat_par
        D_SE_e, PK2_e = element_kinetics(el_F, el_E, mat, mat_par)

        domain.el_D_SE[el_ID] = D_SE_e
        domain.el_PK2[el_ID] = PK2_e

    return


def element_kinetics(el_F: NDArray[float64], el_E: NDArray[float64], mat: Callable, mat_par: dict):
    """
    Computes the local stresses.
    """

    F_e: NDArray[float64] = el_F
    E_e: NDArray[float64] = el_E

    ngp: int = el_F.shape[2]
    
    D_SE_e: NDArray[float64] = np.zeros((6, 6, ngp), dtype='float64', order='F')
    PK2_e: NDArray[float64] = np.zeros((6, ngp), dtype='float64', order='F')
    

    # for each Gauss point
    for p in range(ngp):
        D_SE_e[:, :, p], PK2_e[:, p] = mat(E_e[:, p], mat_par)

    return D_SE_e, PK2_e


def pk2_to_cauchy(S, F):
    """
    Convert Second Piola-Kirchhoff stress to Cauchy stress.

    Parameters
    ----------
    S : array_like, shape (6,)
        PK2 stress in Voigt notation:
        [S11, S22, S33, S12, S23, S13]

    F : ndarray, shape (3,3)
        Deformation gradient.

    Returns
    -------
    sigma : ndarray, shape (6,)
        Cauchy stress in Voigt notation.
    """

    S11, S22, S33, S12, S23, S13 = S

    S_tensor = np.array([
        [S11, S12, S13],
        [S12, S22, S23],
        [S13, S23, S33]
    ])

    J = np.linalg.det(F)

    sigma = (F @ S_tensor @ F.T) / J

    return np.array([
        sigma[0,0],
        sigma[1,1],
        sigma[2,2],
        sigma[0,1],
        sigma[1,2],
        sigma[0,2]
    ])


def cauchy_stress_x(S, E):
    """
    Compute Cauchy stress in x-direction from PK2 stress
    and Green-Lagrange strain.

    Assumes the deformation axes are aligned with principal
    stretch directions (no shear).

    Parameters
    ----------
    S : array_like, shape (6,)
        Second Piola-Kirchhoff stress:
        [S11, S22, S33, S12, S23, S13]

    E : array_like, shape (6,)
        Green-Lagrange strain:
        [E11, E22, E33, E12, E23, E13]

    Returns
    -------
    sigma_x : float
        Cauchy stress sigma_11
    """

    # Stretches
    lam_x = np.sqrt(1.0 + 2.0 * E[0])
    lam_y = np.sqrt(1.0 + 2.0 * E[1])
    lam_z = np.sqrt(1.0 + 2.0 * E[2])

    # Jacobian
    J = lam_x * lam_y * lam_z

    # PK2 x stress
    S11 = S[0]

    # PK2 -> Cauchy
    sigma_x = (lam_x**2 / J) * S11

    return sigma_x
