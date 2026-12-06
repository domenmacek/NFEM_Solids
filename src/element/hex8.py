"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

from numpy.typing import NDArray
from numpy import array, zeros, matmul, sqrt, transpose, asfortranarray, dot, amin, amax, einsum, int64, float64
from numpy.linalg import det, inv, solve


def Hex8(nodeIDs: list[int64], nodes: NDArray[float64]):
    gpnt, weights = GaussPoints()

    nodes_xyz = nodes[nodeIDs, :]

    # Shape functions and derivatives in each Gauss point
    N, DN = get_shapes_in_p(gpnt)

    # Jacobians: (n_gp, 3, 3)

    J = einsum('gni,nj->gji', DN, nodes_xyz)
    
    # Determinants: (n_gp,)
    detJ = det(J)

    # Solve J^T X = DN^T
    DxN = solve(
        J.transpose(0, 2, 1),  # (n_gp, 3, 3)
        DN.transpose(0, 2, 1)  # (n_gp, 3, numN), this needs to be transposed such that each column belongs to one shape function
    ).transpose(0, 2, 1)       # -> (n_gp, numN, 3), we transpose the result such that the format is the same as DN

    return detJ, DxN, weights


def GaussPoints():
    # 8-point integration rule
    n_gp: int = 8

    points: NDArray[float64] = zeros((n_gp, 3), dtype=float64, order='F')
    weights: NDArray[float64] = zeros((n_gp,), dtype=float64, order='F')

    points[0, 0] = -1.0 / sqrt(3.0)
    points[0, 1] = -1.0 / sqrt(3.0)
    points[0, 2] = -1.0 / sqrt(3.0)

    points[1, 0] = 1.0 / sqrt(3.0)
    points[1, 1] = -1.0 / sqrt(3.0)
    points[1, 2] = -1.0 / sqrt(3.0)

    points[2, 0] = 1.0 / sqrt(3.0)
    points[2, 1] = 1.0 / sqrt(3.0)
    points[2, 2] = -1.0 / sqrt(3.0)

    points[3, 0] = -1.0 / sqrt(3.0)
    points[3, 1] = 1.0 / sqrt(3.0)
    points[3, 2] = -1.0 / sqrt(3.0)

    points[4, 0] = -1.0 / sqrt(3.0)
    points[4, 1] = -1.0 / sqrt(3.0)
    points[4, 2] = 1.0 / sqrt(3.0)

    points[5, 0] = 1.0 / sqrt(3.0)
    points[5, 1] = -1.0 / sqrt(3.0)
    points[5, 2] = 1.0 / sqrt(3.0)

    points[6, 0] = 1.0 / sqrt(3.0)
    points[6, 1] = 1.0 / sqrt(3.0)
    points[6, 2] = 1.0 / sqrt(3.0)

    points[7, 0] = -1.0 / sqrt(3.0)
    points[7, 1] = 1.0 / sqrt(3.0)
    points[7, 2] = 1.0 / sqrt(3.0)

    weights[0] = 1.0
    weights[1] = 1.0
    weights[2] = 1.0
    weights[3] = 1.0
    weights[4] = 1.0
    weights[5] = 1.0
    weights[6] = 1.0
    weights[7] = 1.0

    return points, weights


def Hex(pnt_xyz: NDArray[float64]):
    '''Shape functions'''

    # num of shape functions
    numN: int = 8

    xi: float64 = pnt_xyz[0]
    eta: float64 = pnt_xyz[1]
    zeta: float64 = pnt_xyz[2]

    # shape functions
    N: NDArray[float64] = zeros((numN,), dtype=float64, order='F')

    N[0] = 1.0 / 8.0 * (1.0 - xi) * (1.0 - eta) * (1.0 - zeta)
    N[1] = 1.0 / 8.0 * (1.0 + xi) * (1.0 - eta) * (1.0 - zeta)
    N[2] = 1.0 / 8.0 * (1.0 + xi) * (1.0 + eta) * (1.0 - zeta)
    N[3] = 1.0 / 8.0 * (1.0 - xi) * (1.0 + eta) * (1.0 - zeta)
    N[4] = 1.0 / 8.0 * (1.0 - xi) * (1.0 - eta) * (1.0 + zeta)
    N[5] = 1.0 / 8.0 * (1.0 + xi) * (1.0 - eta) * (1.0 + zeta)
    N[6] = 1.0 / 8.0 * (1.0 + xi) * (1.0 + eta) * (1.0 + zeta)
    N[7] = 1.0 / 8.0 * (1.0 - xi) * (1.0 + eta) * (1.0 + zeta)

    # derivatives
    DN: NDArray[float64] = zeros((numN, 3), dtype=float64, order='F')

    # ∂/∂ξ
    DN[0, 0] = -1.0 / 8.0 * (1.0 - eta) * (1.0 - zeta)
    DN[1, 0] = 1.0 / 8.0 * (1.0 - eta) * (1.0 - zeta)
    DN[2, 0] = 1.0 / 8.0 * (1.0 + eta) * (1.0 - zeta)
    DN[3, 0] = -1.0 / 8.0 * (1.0 + eta) * (1.0 - zeta)
    DN[4, 0] = -1.0 / 8.0 * (1.0 - eta) * (1.0 + zeta)
    DN[5, 0] = 1.0 / 8.0 * (1.0 - eta) * (1.0 + zeta)
    DN[6, 0] = 1.0 / 8.0 * (1.0 + eta) * (1.0 + zeta)
    DN[7, 0] = -1.0 / 8.0 * (1.0 + eta) * (1.0 + zeta)

    # ∂/∂η
    DN[0, 1] = -1.0 / 8.0 * (1.0 - xi) * (1.0 - zeta)
    DN[1, 1] = -1.0 / 8.0 * (1.0 + xi) * (1.0 - zeta)
    DN[2, 1] = 1.0 / 8.0 * (1.0 + xi) * (1.0 - zeta)
    DN[3, 1] = 1.0 / 8.0 * (1.0 - xi) * (1.0 - zeta)
    DN[4, 1] = -1.0 / 8.0 * (1.0 - xi) * (1.0 + zeta)
    DN[5, 1] = -1.0 / 8.0 * (1.0 + xi) * (1.0 + zeta)
    DN[6, 1] = 1.0 / 8.0 * (1.0 + xi) * (1.0 + zeta)
    DN[7, 1] = 1.0 / 8.0 * (1.0 - xi) * (1.0 + zeta)

    # ∂/∂ζ
    DN[0, 2] = -1.0 / 8.0 * (1.0 - xi) * (1.0 - eta)
    DN[1, 2] = -1.0 / 8.0 * (1.0 + xi) * (1.0 - eta)
    DN[2, 2] = -1.0 / 8.0 * (1.0 + xi) * (1.0 + eta)
    DN[3, 2] = -1.0 / 8.0 * (1.0 - xi) * (1.0 + eta)
    DN[4, 2] = 1.0 / 8.0 * (1.0 - xi) * (1.0 - eta)
    DN[5, 2] = 1.0 / 8.0 * (1.0 + xi) * (1.0 - eta)
    DN[6, 2] = 1.0 / 8.0 * (1.0 + xi) * (1.0 + eta)
    DN[7, 2] = 1.0 / 8.0 * (1.0 - xi) * (1.0 + eta)

    return N, DN


def get_shapes_in_p(gp: NDArray[float64]):
    n_gp: int = gp.shape[0]
    numN: int = 8

    N: NDArray[float64] = zeros((n_gp, numN), dtype=float64, order='F')
    DN: NDArray[float64] = zeros((n_gp, numN, 3), dtype=float64, order='F')

    for p in range(n_gp):
        N_p, DN_p = Hex(gp[p, :])

        N[p, :] = N_p
        DN[p, :, :] = DN_p

    return N, DN


