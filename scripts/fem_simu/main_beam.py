"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-07-01

License: MIT
"""

from collections.abc import Callable
import numpy as np

import src.fe_engine.mech as mech
from src.fe_engine.domain import Domain

from src.material.StVenantKirchhoff import StVenantKirchhoff

from src.utils.BCs import get_BCs, get_force
from src.utils.mesh import create_mesh_3D#, import_gmsh_volume_mesh, read_mesh
from src.utils.plot import plot_cells, plot_results, plt_conf
from src.utils.structures import create_frame_mesh_3D, create_I_beam_mesh_3D


######################################################################################
# input
######################################################################################
# structure to investigate
structure: str = 'solid_beam'

# mesh
mesh_config: dict = {
    'solid_beam': {
        'a': 100.,  # length
        'b': 10.,   # width
        'c': 10.,   # height
        'n_a': 20,  # number of elements in x-direction
        'n_b': 3,   # number of elements in y-direction
        'n_c': 3,   # number of elements in z-direction
    },
    'show': True,  # plot mesh: yes / no
}

# material
mat_par: dict = {'E': 210e3, 'nu': 0.3}  # in MPa (= N/mm²)
mat: Callable = StVenantKirchhoff

# BCs
# Define the region [x_min, x_max, y_min, y_max, z_min, z_max]
tol: float = 1.e-6  # tolerance for setting BCs
q = 8e3
f_direction = np.array([0,0,-1])
region_Neumann = [
    mesh_config[structure]['a']-tol, mesh_config[structure]['a']+tol,
    0-tol, mesh_config[structure]['b']+tol,
    0-tol, mesh_config[structure]['c']+tol
]
region_Dirichlet = [0-tol, 0+tol, 0-tol, mesh_config[structure]['b']+tol, 0-tol, mesh_config[structure]['c']+tol]

solver_config = {
    'max_iternum': 30, # number of maximal newton iterations
    'n_lam': 1,
}

# quantities to plot
quantities = ['disp', 'stress'] #'stress'

######################################################
plt_conf['show_edges'] = True
plt_conf['result_name'] = 'beam'
plt_conf['out_dir'] = './outputs/ex5/'
plt_conf['show'] = True
plt_conf['save'] = False # False
plt_conf['views'] = ['xz'] # None, 'xy', 'yx',['xy', ]
plt_conf['component_to_color'] = 'uz' # 'ux', 'uy', 'uz', 'disp_mag'
plt_conf['stress_to_plot'] = 'von_mises_spr' # 'von_mises_m1', 'von_mises_m2', 'von_mises_m3', 'von_mises_spr', 'max_m3', 'max_spr', 'min_m3', 'min_spr'


######################################################################################
# run
######################################################################################
def run( ):

    #### create domain ####
    nodes_xyz, cells, cells_arr = create_mesh_3D(
        mesh_config[structure]['a'],
        mesh_config[structure]['b'],
        mesh_config[structure]['c'],        # dimensions
        mesh_config[structure]['n_a'],
        mesh_config[structure]['n_b'],
        mesh_config[structure]['n_c'],  # discretization
        np.array([0,0,0], dtype=np.float64)  # translation
    )

    elements: dict = {i: sublist for i, sublist in enumerate(cells)}

    # Plot mesh
    if mesh_config['show']:
        plot_cells(nodes_xyz, len(cells), cells_arr, plt_conf)

    # init domain
    domain = Domain(nodes_xyz, elements)

    print('number of elements:  ', len(elements))
    print('number of nodes:     ', nodes_xyz.shape[0])
    print('number of dofs:      ', nodes_xyz.shape[0] * nodes_xyz.shape[1])
    print()

    #### BCs ---------------------------------------------------------
    # Neumann boundary conditions
    domain.force = get_force(domain, q, f_direction, region_Neumann)  # force in N

    # Dirichlet boundary conditions
    dirichlet_idx, idx_tokeep = get_BCs(domain, region_Dirichlet)
    domain.dirichlet_idx = dirichlet_idx
    domain.idx_tokeep = idx_tokeep

    #### material -----------------------------------------------------
    # material model
    domain.mat = mat

    # material parameters
    domain.mat_par = mat_par

    #### solve the mechanical problem ---------------------------------
    U = mech.solve_problem(domain, solver_config)

    ### Plot the results ---------------------------------------------
    plot_results(quantities, domain, cells_arr, plt_conf)
    
    return domain



if __name__ == '__main__':
    
    import time

    start_real = time.perf_counter()
    start_cpu = time.process_time()

    domain = run()

    end_real = time.perf_counter()
    end_cpu = time.process_time()

    domain.timer.report(total_wall=end_real - start_real, total_cpu=end_cpu - start_cpu)

    # print()
    # print(f'Elapsed time (real):    {(end_real - start_real):.2f} s')
    # print(f'Elapsed time (CPU):     {(end_cpu - start_cpu):.2f} s')
