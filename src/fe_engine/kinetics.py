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
