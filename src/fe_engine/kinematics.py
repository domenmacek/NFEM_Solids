"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-06-09

License: MIT
"""

"""
Exercise: Element Kinematics (Deformation Gradient & Green-Lagrange Strain)
===========================================================================

In a finite-strain (large-deformation) finite element setting, the kinematics
step computes, for every element and at every Gauss point:

  - the deformation gradient  F = dx/dX
  - the Green-Lagrange strain  E = 1/2 (F^T F - I)

You are given two functions to complete:

  1. kinematics(domain)
       Driver routine that loops over all elements and stores the per-element
       results back into the domain.

  2. element_kinematics(el_nodes, nodes_xyz, DxN, U)
       Computes F and E for a single element at all of its Gauss points.

Fill in the bodies where the TODO comments are. Do not change the function
signatures or the expected return shapes.

Notes on the data:
  - There are 3 displacement DOFs per node (x, y, z), stored contiguously in U,
    so node `n` owns U[3*n : 3*n+3].
  - DxN holds the shape-function derivatives w.r.t. the reference coordinates X,
    evaluated at each Gauss point. Shape: (ngp, nnodes, 3).
  - The Green-Lagrange strain E is returned in Voigt (6-component) form with the
    engineering shear convention (factor 2 on the off-diagonal terms).
"""

import numpy as np
from numpy.typing import NDArray


def kinematics(domain):
    """
    Loop over every element in the domain, compute its deformation gradient and
    Green-Lagrange strain at the Gauss points, and store the results.

    For each element you have access to:
      - domain.elements : dict mapping el_ID -> el_nodeIDs (node connectivity)
      - domain.nodes    : reference coordinates of all nodes
      - domain.el_DxN   : dict mapping el_ID -> DxN array for that element
      - domain.U        : global displacement vector

    Results must be written to:
      - domain.el_F[el_ID] = F_e   (deformation gradient, shape (3, 3, ngp))
      - domain.el_E[el_ID] = E_e   (Green-Lagrange strain in Voigt form, (6, ngp))
    """
    # TODO: iterate over (el_ID, el_nodeIDs) in domain.elements.

    # TODO: for each element, call element_kinematics(...) with the element's
    #       node IDs, the reference node coordinates, the element's DxN array,
    #       and the global displacement vector U.

    # TODO: store the returned F_e and E_e into domain.el_F[el_ID] and
    #       domain.el_E[el_ID].

    return


def element_kinematics(
    el_nodes: NDArray[np.int64],
    nodes_xyz: NDArray[np.float64],
    DxN: NDArray[np.float64],
    U: NDArray[np.float64],
):
    """
    Compute the deformation gradient F and the Green-Lagrange strain E for a
    single element at all of its Gauss points.

    Parameters
    ----------
    el_nodes  : node IDs of this element.
    nodes_xyz : reference coordinates of all nodes, shape (n_total_nodes, 3).
    DxN       : shape-function derivatives at each Gauss point, shape (ngp, nnodes, 3).
    U         : global displacement vector (3 DOFs per node).

    Returns
    -------
    F_e : deformation gradient, shape (3, 3, ngp)
    E_e : Green-Lagrange strain in Voigt form, shape (6, ngp), ordered as
          [E11, E22, E33, 2*E12, 2*E23, 2*E13]
    """
    nnodes: int = len(el_nodes)
    ngp: int = DxN.shape[0]

    # --- Current configuration ---------------------------------------------
    # TODO: extract this element's reference node coordinates X_nodes
    #       from nodes_xyz using el_nodes.            -> shape (nnodes, 3)

    # TODO: extract this element's nodal displacements U_nodes from the global
    #       vector U (remember: 3 DOFs per node).     -> shape (nnodes, 3)

    # TODO: compute the current (deformed) nodal coordinates
    #       x_current = X_nodes + U_nodes.            -> shape (nnodes, 3)

    # --- Deformation gradient ----------------------------------------------
    # TODO: broadcast x_current across the Gauss points.  -> shape (ngp, nnodes, 3)

    # TODO: assemble the deformation gradient F_e by contracting the current
    #       coordinates with the shape-function derivatives DxN over the nodes,
    #       so that F[i, j, g] = sum_n x_current[n, i] * DxN[g, n, j].
    #                                                   -> shape (3, 3, ngp)

    # --- Green-Lagrange strain ---------------------------------------------
    # TODO: form the right Cauchy-Green tensor C = F^T F at each Gauss point.
    #                                                   -> shape (3, 3, ngp)

    # TODO: build the (3, 3, 1) identity so it broadcasts over the Gauss points.

    # TODO: compute the Green-Lagrange strain tensor E = 1/2 (C - I).
    #                                                   -> shape (3, 3, ngp)

    # TODO: pack E into Voigt form E_e of shape (6, ngp) using the engineering
    #       shear convention (factor 2 on the shear components):
    #         E_e[0] = E11
    #         E_e[1] = E22
    #         E_e[2] = E33
    #         E_e[3] = 2 * E12
    #         E_e[4] = 2 * E23
    #         E_e[5] = 2 * E13

    # TODO: return F_e, E_e
    raise NotImplementedError("Complete element_kinematics()")
