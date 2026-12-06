"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-07-15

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

from src.fe_engine.kinematics import x_stretch_from_E
from src.fe_engine.kinetics import cauchy_stress_x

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


def NewtonRaphson(domain, max_iternum: int, n_lam: int, tol: float = 1e-6):

    lam_fact = np.linspace(0.0, 1.0, n_lam + 1, endpoint=True)

    u = None

    stretch_lam = np.zeros(n_lam)
    stress_lam = np.zeros(n_lam)
    
    for _m, lam in enumerate(lam_fact[1:]):
        for n in range(max_iternum + 1):
            print('iteration:        ', n + 1)
            
            r_f, F_ext_f = get_r_f_F_ext_f(domain, lam)
            
            conv_test: np.float64 = np.linalg.norm(r_f) / np.linalg.norm(F_ext_f)
            
            print('convergence test: ', conv_test)

            if conv_test < tol:
                print('Desired tolerance achieved!')
                print(f'max ‖u‖:           {np.max(np.linalg.norm(u.reshape(-1, 3), axis=1)):.2f} mm')
                break

            elif not np.isfinite(conv_test):
                raise FloatingPointError('NewtonRaphson solver: conv_test is NaN')

            elif n == max_iternum:
                raise RuntimeError('NewtonRaphson solver: NO CONVERGENCE!!')

            else:

                K_ff = get_K_ff(domain)
                
                du = linear_spsolve(K_ff, -r_f)
                print('‖du‖:             ', np.linalg.norm(du))
                print(f"\n")
                
                u = update_u(domain, du)

        stretch_lam[_m] = x_stretch_from_E(domain.el_E[0][:,2]) # 2 is the max eigenval
        #stress_lam[_m] = cauchy_stress_x(domain.el_PK2[0][:,2],domain.el_E[0][:,2])
        stress_lam[_m] = domain.el_PK2[0][0,2]

    domain.stretch_lam = stretch_lam
    domain.stress_lam = stress_lam
    
    return u


####################################################################################


def get_r_f_F_ext_f(domain, lam: np.float64):
    with domain.timer.section('assemble F_int, F_ext'):
        F_int_i, F_ext_i = assemble_F_int_F_ext(domain)

    # truncate: apply boundary conditions, condensation. etc.
    with domain.timer.section('apply BCs F_int, F_ext'):
        F_int_f, F_ext_f = truncate_F_int_F_ext(domain, F_int_i, lam * F_ext_i)

    # compute r
    with domain.timer.section('compute residual vector'):
        r_f = F_int_f.toarray().reshape(-1) - F_ext_f

    return r_f, F_ext_f


def get_K_ff(domain):

    with domain.timer.section('assemble stiffness'):
        K_T_i = assemble_K_T(domain)
        
    # truncate: apply boundary conditions, condensation. etc.
    with domain.timer.section('apply BCs stiffness'):
        K_ff = truncate_K_T(domain, K_T_i)

    return K_ff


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
