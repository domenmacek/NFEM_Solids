"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

import numpy as np
from numpy.linalg import norm
from numpy.typing import NDArray


def kinematics(domain):
    for el_ID, el_nodeIDs in domain.elements.items():
        F_e, E_e = element_kinematics(el_nodeIDs, domain.nodes, domain.el_DxN[el_ID], domain.U)

        domain.el_F[el_ID] = F_e
        domain.el_E[el_ID] = E_e

    return


def element_kinematics(
    el_nodes: NDArray[np.int64],
    nodes_xyz: NDArray[np.float64],
    DxN: NDArray[np.float64],
    U: NDArray[np.float64],
):
    """
    Fully vectorized computation of local kinematics (F, E) at all Gauss points,
    corrected so F = I at initial step (U = 0).
    """

    nnodes: int = len(el_nodes)
    ngp: int = DxN.shape[0]

    # extract node coordinates and displacements (3 DOFs per node)
    X_nodes = nodes_xyz[el_nodes, :]                                        # (nnodes, 3)
    U_nodes = np.vstack([U[3 * node : 3 * node + 3] for node in el_nodes])  # (nnodes, 3)
    x_current = X_nodes + U_nodes                                           # (nnodes, 3)

    # broadcast to Gauss points
    x_current_gp = np.broadcast_to(x_current, (ngp, nnodes, 3))  # (ngp, nnodes, 3)

    # sum over nodes and add identity to get F_e
    F_e = np.einsum('gni,gnj->ijg', x_current_gp, DxN)  # (3,3,ngp)

    C = np.einsum('kig,kjg->ijg', F_e, F_e)  # (3,3,ngp)

    I = np.eye(3)[:, :, None]  # (3,3,1)
    E_tensor = 0.5 * (C - I)  # (3,3,ngp)

    E_e = np.empty((6, ngp), dtype=np.float64)

    E_e[0, :] = E_tensor[0, 0, :]        # E11
    E_e[1, :] = E_tensor[1, 1, :]        # E22
    E_e[2, :] = E_tensor[2, 2, :]        # E33
    E_e[3, :] = 2.0 * E_tensor[0, 1, :]  # E12
    E_e[4, :] = 2.0 * E_tensor[1, 2, :]  # E23
    E_e[5, :] = 2.0 * E_tensor[0, 2, :]  # E13

    return F_e, E_e



def principal_stretches(E):
    """
    Compute principal stretches from Green-Lagrange strain.

    Parameters
    ----------
    E : array_like, shape (6,)
        Green-Lagrange strain in Voigt notation:
        [E11, E22, E33, E12, E23, E13]
        (tensorial shear strains)

    Returns
    -------
    lambdas : ndarray, shape (3,)
        Principal stretches (sorted ascending).
    """

    E11, E22, E33, E12, E23, E13 = E

    E_tensor = np.array([
        [E11, E12, E13],
        [E12, E22, E23],
        [E13, E23, E33]
    ])

    C = np.eye(3) + 2.0 * E_tensor

    eigvals = np.linalg.eigvalsh(C)

    # Avoid tiny negative values due to roundoff
    eigvals = np.maximum(eigvals, 0.0)
    
    return np.sqrt(eigvals)


def x_stretch_from_E(E):
    """
    Compute stretch in the original x-direction from Green-Lagrange strain.

    Parameters
    ----------
    E : array_like, shape (6,)
        Green-Lagrange strain in Voigt notation:
        [E11, E22, E33, E12, E23, E13]

    Returns
    -------
    lambda_x : float
        Stretch in x-direction.
        >1 : tension
        <1 : compression
    """

    E11 = E[0]

    C11 = 1.0 + 2.0 * E11

    if C11 <= 0:
        raise ValueError("Invalid deformation: C11 <= 0")

    return np.sqrt(C11)
