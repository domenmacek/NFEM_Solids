"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

import numpy as np
from numpy.typing import NDArray


def get_force(domain, f: float, axis: NDArray[np.float64], region: list[float]):
    """
    Create a global force vector applied at nodes in a region.

    Parameters
    ----------
    domain : object
        Must have attributes `doflocal` and `dofglobal`.
    f : float
        Magnitude of the total (net) force. This is distributed then to the found nodes.
    axis : array_like
        Direction of the force for each node (length = dofs_per_node).
    region : list
        Region where the nodes are loaded.
    Returns
    -------
    force : ndarray
        Global force vector of size (domain.dofglobal,).
    """

    IDs = find_nodes_region(domain, region)
    # print("Node IDs force:", IDs)

    f_per_node = f / len(IDs)

    dofs_per_node = domain.doflocal
    axis = np.array(axis)
    if axis.size != dofs_per_node:
        raise ValueError(f'Axis length {axis.size} does not match dofs_per_node {dofs_per_node}')

    # build list of DOFs for all nodes
    dofs_idx = np.hstack([
        np.arange(n*dofs_per_node, n*dofs_per_node + dofs_per_node) for n in IDs
    ])

    # repeat the axis vector for all nodes
    force_vector = np.tile(axis * f_per_node, len(IDs))

    # initialize global force vector
    force = np.zeros((domain.dofglobal,))
    force[dofs_idx] = force_vector

    return force


def get_BCs(domain, region: list[float]):
    """
    Get DOFs in a region (constrained) and the rest (free).

    Parameters
    ----------
    domain : object
        Must have attributes `doflocal` and `dofglobal`.
    region : list
        Region where the nodes are fixed.

    Returns
    -------
    dof_ids : ndarray
        DOFs corresponding to nodes in the region.
    to_keep : ndarray
        All other DOFs (complementary set).
    """

    node_IDs = find_nodes_region(domain, region)
    # print("Node IDs BCs:", node_IDs)

    dofs_per_node = domain.doflocal

    # constrained DOFs
    dof_ids = np.hstack([np.arange(n*dofs_per_node, n*dofs_per_node + dofs_per_node) for n in node_IDs])

    # all DOFs in the system
    all_dofs = np.arange(domain.dofglobal)

    # free DOFs (all others)
    to_keep = np.setdiff1d(all_dofs, dof_ids)

    return dof_ids, to_keep


def find_nodes_region(domain, region: list[float]):
    # nodes = np.array([xyz for i, xyz in domain.nodes.items()])
    nodes = domain.nodes

    # boolean mask
    x_min = region[0]
    x_max = region[1]
    y_min = region[2]
    y_max = region[3]
    z_min = region[4]
    z_max = region[5]
    mask = (
        (nodes[:, 0] >= x_min) & (nodes[:, 0] <= x_max) &
        (nodes[:, 1] >= y_min) & (nodes[:, 1] <= y_max) &
        (nodes[:, 2] >= z_min) & (nodes[:, 2] <= z_max)
    )

    # IDs of nodes in region
    IDs = np.where(mask)[0]

    return IDs
