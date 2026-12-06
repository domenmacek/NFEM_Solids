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
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg, eigs, eigsh, minres, norm, splu, spsolve

from src.element.hex8 import Hex8


def solve_problem( domain ):
    
    # compute the derivatives of the shape functions and the determinant in each element
    for el_ID, el_nodeIDs in domain.elements.items():
        if len(el_nodeIDs) == 8:
            el_detJ, el_DxN, weights = Hex8(el_nodeIDs, domain.nodes)
        else:
            raise Exception(f'Unexpected element type: len(el_nodeIDs) = {len(el_nodeIDs)}')

        domain.el_detJ[el_ID] = el_detJ
        domain.el_DxN[el_ID] = el_DxN
        domain.el_weights[el_ID] = weights
        
    
    return
