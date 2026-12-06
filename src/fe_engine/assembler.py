"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2026-04-23
Last Modified: 2026-06-24

License: MIT
"""

import time
import os
from numpy.typing import NDArray
from numpy.linalg import norm, eigvals

from scipy.sparse import coo_matrix, csr_matrix, save_npz, load_npz
import numpy as np
from concurrent.futures import ThreadPoolExecutor

import src.fe_engine.kinetics as kinet
import src.fe_engine.kinematics as kinem


####################################################################################
#                                   Local computation
####################################################################################


def element_K_T(
    el_nodeIDs: NDArray[np.int64],
    el_detJ: NDArray[np.float64],
    el_DxN: NDArray[np.float64],
    el_F: NDArray[np.float64],
    el_D_SE: NDArray[np.float64],
    el_PK2: NDArray[np.float64],
    el_weights: NDArray[np.float64],
):
    doflocal: int = 3
    numOfNodes: int = len(el_nodeIDs)
    dofel: int = doflocal * numOfNodes
    ngp: int = el_detJ.shape[0]

    # DOF mapping
    el_nodeIDs = np.asarray(el_nodeIDs)
    dofs_i = np.repeat(el_nodeIDs * doflocal, doflocal) + np.tile(
        np.arange(doflocal), numOfNodes
    )
    Row = np.repeat(dofs_i, dofel)
    Col = np.tile(dofs_i, dofel)

    factors = el_detJ * el_weights

    # reshape inputs
    F_all = np.transpose(el_F, (2, 0, 1))  # (ngp,3,3)
    D_SE_all = np.transpose(el_D_SE, (2, 0, 1))  # (ngp,6,6)
    S_all = np.transpose(el_PK2, (1, 0))  # (ngp,6)

    d0 = el_DxN[:, :, 0]
    d1 = el_DxN[:, :, 1]
    d2 = el_DxN[:, :, 2]

    F0 = F_all[:, :, 0]
    F1 = F_all[:, :, 1]
    F2 = F_all[:, :, 2]

    # ---- B matrix ----
    B = np.zeros((ngp, numOfNodes, 6, 3), dtype=el_F.dtype)

    B[:, :, 0, :] = d0[:, :, None] * F0[:, None, :]
    B[:, :, 1, :] = d1[:, :, None] * F1[:, None, :]
    B[:, :, 2, :] = d2[:, :, None] * F2[:, None, :]

    B[:, :, 3, :] = d1[:, :, None] * F0[:, None, :] + d0[:, :, None] * F1[:, None, :]
    B[:, :, 4, :] = d2[:, :, None] * F1[:, None, :] + d1[:, :, None] * F2[:, None, :]
    B[:, :, 5, :] = d2[:, :, None] * F0[:, None, :] + d0[:, :, None] * F2[:, None, :]

    # ---- material stiffness ----
    Kmat = np.einsum('gika,gkl,gjlb->gijab', B, D_SE_all, B)

    # ---- geometric stiffness ----
    S_mat = np.zeros((ngp, 3, 3))
    S_mat[:, 0, 0] = S_all[:, 0]
    S_mat[:, 1, 1] = S_all[:, 1]
    S_mat[:, 2, 2] = S_all[:, 2]
    S_mat[:, 0, 1] = S_mat[:, 1, 0] = S_all[:, 3]
    S_mat[:, 0, 2] = S_mat[:, 2, 0] = S_all[:, 5]
    S_mat[:, 1, 2] = S_mat[:, 2, 1] = S_all[:, 4]

    G = np.einsum('gik,gkl,gjl->gij', el_DxN, S_mat, el_DxN)
    Kgeo = G[:, :, :, None, None] * np.eye(3)

    K_gp = Kmat + Kgeo

    K_gp_reshaped = K_gp.transpose(0, 1, 3, 2, 4).reshape(ngp, dofel, dofel)
    K_e = np.tensordot(factors, K_gp_reshaped, axes=([0], [0]))

    # # ---- eigenvalues for debug ----
    # eig = eigvals(K_e)
    # print(eig)

    return Row, Col, K_e.ravel(order='F')


def element_F_int(
    el_nodeIDs: NDArray[np.int64],
    el_detJ: NDArray[np.float64],
    el_DxN: NDArray[np.float64],
    el_F: NDArray[np.float64],
    el_PK2: NDArray[np.float64],
    el_weights: NDArray[np.float64],
):
    """
    
    Compute the element internal force vector (3D)

    Inputs:
    -------
    el_nodeIDs : (nnode,)
    el_detJ    : (ngp,)
    el_DxN     : (ngp, nnode, 3)
    el_F       : (3, 3, ngp)
    el_PK2     : (6, ngp)
    el_weights : (ngp,)

    Returns:
    --------
    dofs_i, F_int_e
    """

    doflocal: int = 3
    numOfNodes: int = len(el_nodeIDs)
    dofel: int = doflocal * numOfNodes
    ngp: int = el_detJ.shape[0]

    # ---- DOF mapping ----
    el_nodeIDs = np.asarray(el_nodeIDs)
    dofs_i = np.repeat(el_nodeIDs * doflocal, doflocal) + np.tile(np.arange(doflocal), numOfNodes)

    # ---- integration factors ----
    factors = el_detJ * el_weights  # (ngp,)

    # ---- reshape inputs ----
    F_all = np.transpose(el_F, (2, 0, 1))    # (ngp,3,3)
    S_all = np.transpose(el_PK2, (1, 0))     # (ngp,6)

    d0 = el_DxN[:, :, 0]  # (ngp, nnode)
    d1 = el_DxN[:, :, 1]
    d2 = el_DxN[:, :, 2]

    F0 = F_all[:, :, 0]   # (ngp,3)
    F1 = F_all[:, :, 1]
    F2 = F_all[:, :, 2]

    # ---- build B (same as stiffness) ----
    B = np.zeros((ngp, numOfNodes, 6, 3), dtype=el_F.dtype)

    B[:, :, 0, :] = d0[:, :, None] * F0[:, None, :]
    B[:, :, 1, :] = d1[:, :, None] * F1[:, None, :]
    B[:, :, 2, :] = d2[:, :, None] * F2[:, None, :]

    B[:, :, 3, :] = d1[:, :, None] * F0[:, None, :] + d0[:, :, None] * F1[:, None, :]
    B[:, :, 4, :] = d2[:, :, None] * F1[:, None, :] + d1[:, :, None] * F2[:, None, :]
    B[:, :, 5, :] = d2[:, :, None] * F0[:, None, :] + d0[:, :, None] * F2[:, None, :]

    # ---- internal force vector per Gauss point ----
    # F_int_gp: (ngp, nnode, 3)
    F_int_gp = np.einsum('gika,gk->gia', B, S_all)

    # ---- apply integration weights ----
    F_int_gp *= factors[:, None, None]

    # ---- assemble element vector ----
    F_int_e = F_int_gp.reshape(ngp, dofel).sum(axis=0)

    return dofs_i, F_int_e.ravel(order='F')


####################################################################################
#                           Global arrays
####################################################################################


def global_K_T(domain):
    n_globalDofs: int = domain.dofglobal

    Row_list: list = []
    Col_list: list = []
    Matrix_list: list = []

    items: list = list(domain.elements.items())

    cores: int = domain.cores
    with ThreadPoolExecutor(max_workers=cores) as executor:
        results = executor.map(
            lambda item: _compute_element(domain, item[0], item[1]), items
        )

        for row, col, mat in results:
            Row_list.extend(row)
            Col_list.extend(col)
            Matrix_list.extend(mat)

    K_T: coo_matrix = coo_matrix(
        (Matrix_list, (Row_list, Col_list)), shape=(n_globalDofs, n_globalDofs)
    )

    return K_T.tocsr()


def _compute_element(domain, el_ID: int, el_nodeIDs: NDArray[np.int64]):
    el_detJ = domain.el_detJ[el_ID]
    el_DxN = domain.el_DxN[el_ID]
    el_weights = domain.el_weights[el_ID]
    el_F = domain.el_F[el_ID]
    el_PK2 = domain.el_PK2[el_ID]
    el_D_SE = domain.el_D_SE[el_ID]

    row, col, matrix = element_K_T(
        el_nodeIDs, el_detJ, el_DxN, el_F, el_D_SE, el_PK2, el_weights
    )

    return np.asarray(row).ravel(), np.asarray(col).ravel(), np.asarray(matrix).ravel()


def global_F_int(domain):
    """
    Assemble the global internal force vector compatible with global_K_T
    """

    n_globalDofs: int = domain.dofglobal

    Row: NDArray[np.int64] = np.array([], dtype=int)
    R_i: NDArray[np.float64] = np.array([], dtype=np.float64, order='F')

    for el_ID, el_nodeIDs in domain.elements.items():
        el_detJ = domain.el_detJ[el_ID]
        el_DxN = domain.el_DxN[el_ID]
        el_weights = domain.el_weights[el_ID]
        el_F = domain.el_F[el_ID]
        el_PK2 = domain.el_PK2[el_ID]

        row, r = element_F_int(el_nodeIDs, el_detJ, el_DxN, el_F, el_PK2, el_weights)
        Row = np.append(Row, row)
        R_i = np.append(R_i, r)

    # create sparse vector (n_globalDofs x 1)
    F_int: coo_matrix = coo_matrix((R_i, (Row, np.zeros_like(Row))), shape=(n_globalDofs, 1))

    return F_int.tocsr()


####################################################################################
#                           Assembler
####################################################################################


def assemble_K_T(domain):
    # assemble global tangent matrix
    K_T = global_K_T(domain)

    return K_T


def assemble_F_int_F_ext(domain):
    # compute kinematics in each element: F, E, etc.
    kinem.kinematics(domain)

    # compute kinetics in each element: S, etc.
    kinet.kinetics(domain)

    # assemble global internal force vector
    F_int = global_F_int(domain)

    # get the global external force vector
    F_ext = domain.force

    return F_int, F_ext

