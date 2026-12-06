"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

import numpy as np
from numpy.linalg import lstsq
from numpy.typing import NDArray


def build_node_patches(elements: NDArray[np.int64], n_nodes: int):
    """
    Used for finding out which elements a node is connected to → get patch around the node

    Parameters
    ----------
    elements : NDArray[np.int64] of shape (n_elements, 8)
        Contains the node IDs that belong to each element, NOTE: row_index = el_ID

    n_nodes : int
        Number of nodes

    Returns
    -------
    patches : list of length n_nodes
        List that holds for each node ID the IDs of the adjacent elements, NOTE: row_index = node_ID
    """

    patches: list = [[] for _ in range(n_nodes)]

    for el_ID, node_IDs in enumerate(elements):
        for node_ID in node_IDs:
            patches[node_ID].append(el_ID)

    return patches


def compute_GP_coords(elements: NDArray[np.int64], nodes_xyz: NDArray[np.float64], GP_coords_ref: NDArray[np.float64]):
    """
    Computes the physical coordinates of all Gauss points for all elements

    Parameters
    ----------
    elements : NDArray[np.int64] of shape (n_elements, 8)
        Contains the node IDs that belong to each element, NOTE: row_index = el_ID

    nodes_xyz : NDArray[np.float64] of shape (n_nodes, 3)
        Global nodal coordinates, NOTE: row_index = node_ID

    GP_coords_ref : NDArray[np.float64] of shape (n_GP, 3)
        Gauss point coordinates in reference space, NOTE: row_index = GP_ID

    Returns
    -------
    GP_coords : NDArray[np.float64] of shape (n_elements, n_GP, 3)
        Gauss point coordinates in physical space, indexed as: GP_coords[el_ID, GP_ID, 0] = x-coordinate of GP with ID = GP_ID in element 'el_ID'
    """

    if elements.shape[1] == 8:
        from ..element.hex8 import get_shapes_in_p
    elif elements.shape[1] == 10:
        from ..element.tet10 import get_shapes_in_p
    elif elements.shape[1] == 20:
        from ..element.hex20 import get_shapes_in_p

    N_all, _ = get_shapes_in_p(GP_coords_ref)  # shape (n_GP, 8)
    X_all = nodes_xyz[elements]  # shape (n_elements, 8, 3); X_all[e, i, j] = coordinate j of node i in element e

    GP_coords = np.einsum('gi, eij -> egj', N_all, X_all)  # GP_coords[e, g, j] = Σ_i N_all[g, i] * X_all[e, i, j]

    return GP_coords


def SPR_recover_stress(elements: NDArray[np.int64], nodes_xyz: NDArray[np.float64], GP_coords: NDArray[np.float64], GP_stresses: NDArray[np.float64]):
    """
    Superconvergent Stress Recovery used for recovering nodal stresses based on Gauss point stresses

    Steps:
        - For a given node, find all elements that are connected to it (→ build_node_patches)
            - For a given component of the symmetric stress field:
                - Sample stress component from all adjacent Gauss points
                - Perform a linear least-squares fit for the stress
                - Evaluate stress at node position
            - for all six components (s11, s12, s13, s22, s23, s33)
        - for all nodes

    Parameters
    ----------
    elements : NDArray[np.int64] of shape (n_elements, 8)
        Contains the node IDs that belong to each element, NOTE: row_index = el_ID

    nodes_xyz : NDArray[np.float64] of shape (n_nodes, 3)
        Global nodal coordinates, NOTE: row_index = node_ID

    GP_coords : NDArray[np.float64] of shape (n_elements, n_GP, 3)
        Gauss point coordinates in physical space, indexed as: GP_coords[el_ID, GP_ID, 0] = x-coordinate of GP with ID = GP_ID in element 'el_ID'

    GP_stresses : NDArray[np.float64] of shape (n_elements, n_GP, 6)
        Stresses at Gauss point location, indexed as: GP_stresses[el_ID, GP_ID, 0] = component s11 at location of GP with ID = GP_ID in element 'el_ID'

    Returns
    -------
    nodal_stresses : NDArray[np.float64] of shape (n_nodes, 6)
       Stresses at node locations
    """

    n_nodes: int = nodes_xyz.shape[0]
    n_gp: int = GP_coords.shape[1]
    patches: list = build_node_patches(elements, n_nodes)

    nodal_stresses: NDArray[np.float64] = np.zeros((n_nodes, 6), dtype=np.float64)

    for node_ID in range(n_nodes):
        patch_elements: list = patches[node_ID]

        # collect data
        X_list: list = []
        S_list: list = []

        for el_ID in patch_elements:
            for GP_ID in range(n_gp):
                x, y, z = GP_coords[el_ID, GP_ID]
                X_list.append([1.0, x, y, z])  # linear basis
                S_list.append(GP_stresses[el_ID, GP_ID])

        X: NDArray[np.float64] = np.array(X_list)  # shape (n_samples, 4)
        S: NDArray[np.float64] = np.array(S_list)  # shape (n_samples, 6)

        # solve least squares for each component
        a, *_ = lstsq(X, S, rcond=None)

        # evaluate at node position
        x, y, z = nodes_xyz[node_ID]
        p: NDArray[np.float64] = np.array([1.0, x, y, z])

        nodal_stresses[node_ID] = p @ a  # shape (6,)

    return nodal_stresses
