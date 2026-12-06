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
    # Gauss points and weights
    #gpnt, weights = 

    # Element coordinates
    #nodes_xyz = 

    # Shape functions and derivatives evaluated in each Gauss point
    #N, DN = 

    # Compute element Jacobians: (n_gp, 3, 3)
    #J = 
    
    # Compute the determinants: (n_gp,)
    #detJ = 

    # Compute the derivatives with respect to physical coordinates
    #DxN =
    
    return #detJ, DxN, weights


def GaussPoints():
    # 8-point integration rule
    n_gp: int = 8

    points: NDArray[float64] = zeros((n_gp, 3), dtype=float64, order='F')
    weights: NDArray[float64] = zeros((n_gp,), dtype=float64, order='F')

    # Complete the zero-initialized arrays with the appropriate values.
    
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

    # Complete the zero-initialized array with the appropriate values.
    
    # derivatives
    DN: NDArray[float64] = zeros((numN, 3), dtype=float64, order='F')

    # Complete the zero-initialized array with the appropriate values.
    
    return N, DN


def get_shapes_in_p(gp: NDArray[float64]):
    n_gp: int = gp.shape[0]
    numN: int = 8

    N: NDArray[float64] = zeros((n_gp, numN), dtype=float64, order='F')
    DN: NDArray[float64] = zeros((n_gp, numN, 3), dtype=float64, order='F')

    # For each Gauss point p, compute the shape function values and derivatives and store them in the p-th entry of the arrays N and DN.
    
    return N, DN


