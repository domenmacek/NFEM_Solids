"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-07-01

License: MIT
"""

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg, eigs, eigsh, minres, norm, splu, spsolve

from src.element.hex8 import Hex8

from src.utils.tools import start_time, end_time

from src.fe_engine.assembler import assemble_K_T, assemble_F_int_F_ext
from src.fe_engine.linear_solver import linear_spsolve


def solve_problem( domain, solver_config ):
    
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

    # solution
    U = NewtonRaphson(
        domain,
        max_iternum=solver_config['max_iternum'],
        n_lam=solver_config['n_lam'],
        tol=1e-6
    )
    
    return U


"""
EXERCISE 5: Newton-Raphson solver with incremental load stepping
================================================================
 
You are given a nonlinear finite-element problem. The goal is to solve
    r(u) = F_int(u) - lam * F_ext = 0
for the free (unconstrained) degrees of freedom, using Newton-Raphson
iterations wrapped in an outer load-stepping loop.
 
Helper functions you may assume already exist (do NOT implement these):
    assemble_F_int_F_ext(domain)      -> (F_int_i, F_ext_i)   full internal/external force vectors
    truncate_F_int_F_ext(domain, ...) -> (F_int_f, F_ext_f)   apply BCs / condensation -> free DOFs
    assemble_K_T(domain)              -> K_T_i                 full tangent stiffness matrix
    truncate_K_T(domain, K_T_i)       -> K_ff                  tangent stiffness on free DOFs
    linear_spsolve(A, b)             -> x                     sparse linear solve of A x = b
    update_u(domain, du)             -> u                     apply increment du and return updated u
    domain.timer.section('label')    -> context manager       (optional) for timing a code block
 
Fill in every TODO below.
"""
 
import numpy as np
 
 
def NewtonRaphson(domain, max_iternum: int, n_lam: int, tol: float = 1e-6):
    # TODO: Build the load-factor schedule.
    #   Create an array of n_lam + 1 values evenly spaced from 0.0 to 1.0
    #   (include both endpoints). Index 0 is the unloaded state.
 
    # TODO: Initialise the solution vector u (there is no solution yet).
 
    # TODO: Outer loop over the load factors, SKIPPING the first entry (0.0).
    #       For each load factor `lam`:
 
        # TODO: Inner Newton-Raphson loop, for n = 0 ... max_iternum:
 
            # TODO: Print the current iteration number (n + 1).
 
            # TODO: Compute the residual r_f and external force F_ext_f at this
 
            # TODO: Compute the convergence measure:
 
            # TODO: Decide what to do based on conv_test:
 
    # TODO: Return the final solution vector u.
    ...
 
 
 
def get_r_f_F_ext_f(domain, lam: np.float64):
    # TODO: Assemble the full internal and external force vectors:
    #    
 
    # TODO: Apply boundary conditions / condensation to obtain the free-DOF
    #       vectors. Scale the external force by the load factor `lam`:
    #       
 
    # TODO: Compute the residual on the free DOFs:
    
    # TODO: Return r_f and F_ext_f.
    ...
 
 
def get_K_ff(domain):
    # TODO: Assemble the full tangent stiffness matrix:
    #       
 
    # TODO: Apply boundary conditions / condensation to get the stiffness on
    #       the free DOFs: K_ff
 
    # TODO: Return K_ff.
    ...



####################################################################################
def update_u(domain, du: NDArray[np.float64]):
    """
    du:     increment solution vector of the system with boundary
            and interface conditions applied
    """

    # global increment solution of all dofs
    dU: NDArray[np.float64] = np.zeros((domain.dofglobal), dtype=np.float64, order='F')
    full_form(domain, du, dU)

    domain.U += dU

    return domain.U


########################################################################################


def full_form(domain, u_F: NDArray[np.float64], U: NDArray[np.float64]):
    U[domain.idx_tokeep] = u_F
    U[domain.dirichlet_idx] = 0.0

    return


####################################################################################


def truncate_F_int_F_ext(domain, F_int: csr_matrix, F_ext: NDArray[np.float64]):
    # truncate F_ext
    F_int_f = F_int[domain.idx_tokeep]
    F_ext_f = F_ext[domain.idx_tokeep]

    return F_int_f, F_ext_f


def truncate_K_T(domain, K_T: csr_matrix):
    # truncate K_T
    K_ff = K_T[domain.idx_tokeep, :]
    K_ff = K_ff[:, domain.idx_tokeep]

    return K_ff
