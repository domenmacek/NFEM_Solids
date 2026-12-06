"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-06-24

License: MIT
"""

import numpy as np
from numpy.typing import NDArray

from src.element.hex8 import Hex8
from src.fe_engine.assembler import assemble_F_int_F_ext, assemble_K_T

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

    # initial guess
    domain.U = np.zeros((domain.dofglobal,), dtype=np.float64, order='F')

    # assemble internal and external force vectors
    F_int_i, F_ext_i = assemble_F_int_F_ext(domain)

    # assemble the stiffness matrix
    K_T_i = assemble_K_T(domain)
    
    return F_int_i, K_T_i

