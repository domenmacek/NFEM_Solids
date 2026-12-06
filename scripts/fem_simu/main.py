"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-06-16

License: MIT
"""

from collections.abc import Callable
import numpy as np

from src.fe_engine.domain import Domain
from src.fe_engine.mech import solve_problem

from src.material.StVenantKirchhoff import StVenantKirchhoff

from src.utils.BCs import get_BCs, get_force
from src.utils.mesh import create_mesh_3D, read_mesh
from src.utils.plot import plot_cells, plt_conf, plot_results
from src.utils.structures import create_frame_mesh_3D, create_I_beam_mesh_3D


######################################################################################
# input
######################################################################################
# structure to investigate
structure: str = 'solid_beam'

# mesh
mesh_config: dict = {
    'solid_beam': {
        'a': 10.,  # length
        'b': 10.,   # width
        'c': 10.,   # height
        'n_a': 1,  # number of elements in x-direction
        'n_b': 1,   # number of elements in y-direction
        'n_c': 1,   # number of elements in z-direction
    },
    'show': True,  # plot mesh: yes / no
}

# material
mat_par: dict = {'E': 210e3, 'nu': 0.3}  # in MPa (= N/mm²)
mat: Callable = StVenantKirchhoff

# quantities to plot
quantities = ['disp', ]


######################################################
plt_conf['show_edges'] = True
plt_conf['result_name'] = 'beam'
plt_conf['out_dir'] = './outputs/ex1/'
plt_conf['show'] = True
plt_conf['save'] = False # False
plt_conf['views'] = [None,] # None, 'xy', 'yx',['xy', ]
plt_conf['component_to_color'] = 'ux'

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

    #### prescribe the material -----------------------------------------------------
    domain.mat = mat # material model
    domain.mat_par = mat_par # material parameters
    

    #### prescribe the displacements -----------------------------------
    ux = 0.1
    uy = uz = 0.03
    domain.U = 100*np.array([
        0.0, 0.0, 0.0,   # Node 0
        0.0, -uy, 0.0,   # Node 1
        ux, 0.0,  0.0,   # Node 2
        ux, -uy,  0.0,   # Node 3

        0.0, 0.0, -uz,   # Node 4
        0.0, -uy, -uz,   # Node 5
        ux, 0.0,  -uz,   # Node 6
        ux, -uy,  -uz,   # Node 7
        
    ], dtype=np.float64)
    

    # solve the problem
    solve_problem(domain)
    np.set_printoptions(linewidth=200)
    gp = 2 # Gauss point ID
    print(f"2. PK stress tensor:\n {domain.el_PK2[0][:,gp]}")
    print(f"Material tangent:\n {domain.el_D_SE[0][:,:,gp]}")

    ### Plot the results ---------------------------------------------
    plot_results(quantities, domain, cells_arr, plt_conf)

    return



if __name__ == '__main__':
    
    import time

    start_real = time.perf_counter()
    start_cpu = time.process_time()

    run()

    end_real = time.perf_counter()
    end_cpu = time.process_time()
    
    
