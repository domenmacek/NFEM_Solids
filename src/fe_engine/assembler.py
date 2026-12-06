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
"""
Programming Exercise: Element Tangent Stiffness and Internal Force (3D, Total Lagrangian)
=========================================================================================

You will implement the two core element-level routines of a nonlinear finite
element solver for 3D solid mechanics in a Total Lagrangian (TL) setting:

    element_K_T    ->  element tangent stiffness  K_T = K_material + K_geometric
    element_F_int  ->  element internal force     F_int = integral( B^T * S ) dV

Theory recap
------------
* Strain measure : Green-Lagrange strain E, Voigt order [E11,E22,E33,2E12,2E23,2E13].
* Stress         : 2nd Piola-Kirchhoff stress S (PK2), same Voigt ordering.
* Kinematics     : The deformation gradient F couples the material shape-function
                   gradients (dN/dX) to the strain variation -> NONLINEAR B matrix.
* Tangent        : K_T = integral( B^T * D * B ) dV  +  K_geo
                   where D = dS/dE is the material tangent and K_geo is the
                   geometric (initial-stress / stress-stiffening) term.

Numerical integration uses Gauss quadrature: every field is supplied per Gauss
point (gp). Weight each gp contribution by  detJ * weight  and sum over gps.

DOF layout is node-interleaved: node I owns the 3 consecutive global DOFs
    [3*nodeID, 3*nodeID+1, 3*nodeID+2].

The DOF mapping and the COO index arrays (Row, Col / dofs_i) are GIVEN.
Your work is marked `# TODO`. How you reshape/index the raw inputs and how you
build the B matrix is up to you.
"""

def element_F_int(
    el_nodeIDs: NDArray[np.int64],
    el_detJ: NDArray[np.float64],
    el_DxN: NDArray[np.float64],
    el_F: NDArray[np.float64],
    el_PK2: NDArray[np.float64],
    el_weights: NDArray[np.float64],
):
    """
    Compute the element internal force vector (3D, Total Lagrangian).

    Inputs
    ------
    el_nodeIDs : (nnode,)
    el_detJ    : (ngp,)
    el_DxN     : (ngp, nnode, 3)
    el_F       : (3, 3, ngp)
    el_PK2     : (6, ngp)
    el_weights : (ngp,)

    Returns
    -------
    dofs_i, F_int_e
        dofs_i   : (dofel,)  global DOF indices
        F_int_e  : (dofel,)  internal force vector (Fortran-raveled)
    """
    doflocal: int = 3
    numOfNodes: int = len(el_nodeIDs)
    dofel: int = doflocal * numOfNodes
    ngp: int = el_detJ.shape[0]

    # ------------------------------------------------------------------
    # DOF mapping (GIVEN)
    # ------------------------------------------------------------------
    el_nodeIDs = np.asarray(el_nodeIDs)
    dofs_i = np.repeat(el_nodeIDs * doflocal, doflocal) + np.tile(
        np.arange(doflocal), numOfNodes
    )

    # ------------------------------------------------------------------
    # TASK 1 - Nonlinear strain-displacement matrix B
    # ------------------------------------------------------------------
    # In the TL formulation the variation of Green-Lagrange strain is dE = B du.
    # For each Gauss point g and node I, B_I is a (6 x 3) block. Let
    #   g_a = dN_I/dX_a              (component a of the shape-function gradient)
    #   f_b = F[:, b]               (column b of the deformation gradient, a 3-vec)
    # Then the six Voigt rows of B_I (each a 3-vector over the local DOFs) are:
    #   row 0 (11): g0 * f0
    #   row 1 (22): g1 * f1
    #   row 2 (33): g2 * f2
    #   row 3 (12): g1 * f0 + g0 * f1
    #   row 4 (23): g2 * f1 + g1 * f2
    #   row 5 (13): g2 * f0 + g0 * f2
    # Build B for every Gauss point and node. The implementation is up to you.
    # TODO: B = ...

    # ------------------------------------------------------------------
    # TASK 2 - Internal force and assembly
    # ------------------------------------------------------------------
    # Per Gauss point the nodal internal force block is  B^T * S, where
    # S = el_PK2[:, g] is the PK2 stress in Voigt form (6,). Accumulate over all
    # Gauss points, weighting each by  el_detJ[g] * el_weights[g], to obtain the
    # element internal force vector F_int_e of shape (dofel,). Keep the
    # node-interleaved DOF layout (consistent with dofs_i), then ravel(order='F').
    # TODO: F_int_e = ...

    # TODO: return dofs_i, F_int_e.ravel(order='F')
    raise NotImplementedError("Complete TASK 1-2, then return dofs_i, F_int_e.ravel(order='F').")


def element_K_T(
    el_nodeIDs: NDArray[np.int64],
    el_detJ: NDArray[np.float64],
    el_DxN: NDArray[np.float64],
    el_F: NDArray[np.float64],
    el_D_SE: NDArray[np.float64],
    el_PK2: NDArray[np.float64],
    el_weights: NDArray[np.float64],
):
    """
    Compute the element tangent stiffness matrix (3D, Total Lagrangian).

    Inputs
    ------
    el_nodeIDs : (nnode,)         global node IDs of this element
    el_detJ    : (ngp,)           Jacobian determinant at each Gauss point
    el_DxN     : (ngp, nnode, 3)  material shape-function gradients dN/dX
    el_F       : (3, 3, ngp)      deformation gradient at each Gauss point
    el_D_SE    : (6, 6, ngp)      material tangent dS/dE (Voigt) per Gauss point
    el_PK2     : (6, ngp)         2nd Piola-Kirchhoff stress (Voigt) per Gauss point
    el_weights : (ngp,)           Gauss weights

    Returns
    -------
    Row, Col, K_e_flat
        Row, Col : (dofel*dofel,)  global DOF indices for COO-style assembly
        K_e_flat : (dofel*dofel,)  element stiffness flattened in Fortran order
    """
    doflocal: int = 3
    numOfNodes: int = len(el_nodeIDs)
    dofel: int = doflocal * numOfNodes
    ngp: int = el_detJ.shape[0]

    # ------------------------------------------------------------------
    # DOF mapping + COO index arrays (GIVEN)
    # ------------------------------------------------------------------
    el_nodeIDs = np.asarray(el_nodeIDs)
    dofs_i = np.repeat(el_nodeIDs * doflocal, doflocal) + np.tile(
        np.arange(doflocal), numOfNodes
    )
    Row = np.repeat(dofs_i, dofel)   # (dofel*dofel,)
    Col = np.tile(dofs_i, dofel)     # (dofel*dofel,)

    # ------------------------------------------------------------------
    # TASK 1 - Nonlinear strain-displacement matrix B
    # ------------------------------------------------------------------
    # Identical to TASK 1: build the (6 x 3) B block for every
    # Gauss point and node from dN/dX and the columns of F.
    # TODO: B = ...
    
    # ------------------------------------------------------------------
    # TASK 3 - Material stiffness
    # ------------------------------------------------------------------
    # Per Gauss point:  K_mat^(g) = B^T * D * B   with D = el_D_SE[:, :, g] (6x6).
    # This yields a 3x3 coupling block for every node pair (I, J).
    # Accumulate the material contribution over all Gauss points, weighting each
    # by  el_detJ[g] * el_weights[g].
    # TODO: K_mat = ...

    # ------------------------------------------------------------------
    # TASK 4 - Geometric (initial-stress) stiffness
    # ------------------------------------------------------------------
    # a) Rebuild the PK2 stress as a 3x3 matrix S from its Voigt vector
    #    el_PK2[:, g] = [S11, S22, S33, S12, S23, S13]:
    #       diagonal     : S[0,0]=S11, S[1,1]=S22, S[2,2]=S33
    #       off-diagonal : S[0,1]=S[1,0]=S12, S[1,2]=S[2,1]=S23, S[0,2]=S[2,0]=S13
    # b) Scalar geometric coupling for node pair (I, J):
    #       G_IJ = gradN_I . S . gradN_J
    # c) The geometric block is G_IJ * I_3 (the 3x3 identity).
    # Accumulate over all Gauss points with the same detJ*weight weighting.
    # TODO: K_geo = ...

    # ------------------------------------------------------------------
    # TASK 5 - Assemble and flatten for the sparse assembler
    # ------------------------------------------------------------------
    # Combine the material and geometric parts into the element stiffness
    # K_e of shape (dofel, dofel), using the node-interleaved DOF layout so the
    # 3 local DOFs sit inside each node block (consistent with dofs_i / Row / Col).
    # Then flatten K_e to a 1D array in COLUMN-MAJOR (Fortran) order. The flat
    # values line up entry-by-entry with Row and Col for COO sparse assembly.
    # TODO: K_e = ...
    # TODO: K_e_flat = K_e.ravel(order='F')

    # TODO: return Row, Col, K_e_flat
    raise NotImplementedError("Complete TASK 3-5, then return Row, Col, K_e.ravel(order='F').")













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

