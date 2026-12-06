"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-07-15

License: MIT
"""

from collections.abc import Callable
import numpy as np
import matplotlib.pyplot as plt

import src.fe_engine.mech as mech
from src.fe_engine.domain import Domain

from src.material.StVenantKirchhoff import StVenantKirchhoff
from src.material.NeoHooke import NeoHooke, NeoHooke_AD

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
mat_par: dict = {'E': 5, 'nu': 0.45}  # in MPa (= N/mm²)
mat: Callable = NeoHooke_AD # NeoHooke, NeoHooke_AD, StVenantKirchhoff

# BCs
# Define the region [x_min, x_max, y_min, y_max, z_min, z_max]
tol: float = 1.e-6  # tolerance for setting BCs
q_pos = 320
q_neg = 120
f_direction_pos = np.array([1,0,0])
f_direction_neg = np.array([-1,0,0])
region_Neumann = [
    mesh_config[structure]['a']-tol, mesh_config[structure]['a']+tol,
    0-tol, mesh_config[structure]['b']+tol,
    0-tol, mesh_config[structure]['c']+tol
]
region_Dirichlet = [0-tol, 0+tol, 0-tol, mesh_config[structure]['b']+tol, 0-tol, mesh_config[structure]['c']+tol]

solver_config = {
    'max_iternum': 30, # number of maximal newton iterations
    'n_lam': 10,
}

# quantities to plot
quantities = ['disp', 'stress'] #'stress'

######################################################
plt_conf['show_edges'] = True
plt_conf['result_name'] = 'beam'
plt_conf['out_dir'] = './outputs/ex6/'
plt_conf['show'] = True
plt_conf['save'] = False # False
plt_conf['views'] = ['xz'] # None, 'xy', 'yx',['xy', ]
plt_conf['component_to_color'] = 'ux' # 'ux', 'uy', 'uz', 'disp_mag'
plt_conf['stress_to_plot'] = 'von_mises_spr' # 'von_mises_m1', 'von_mises_m2', 'von_mises_m3', 'von_mises_spr', 'max_m3', 'max_spr', 'min_m3', 'min_spr'


######################################################################################
# run
######################################################################################

def run():
    #### create domain ####
    nodes_xyz, cells, cells_arr = create_mesh_3D(
        mesh_config[structure]['a'],
        mesh_config[structure]['b'],
        mesh_config[structure]['c'],        # dimensions
        mesh_config[structure]['n_a'],
        mesh_config[structure]['n_b'],
        mesh_config[structure]['n_c'],  # discretization
        np.array([0, 0, 0], dtype=np.float64)  # translation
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

    # Dirichlet boundary conditions
    # uniaxial stress
    # ------------------------------------------------------------------
    # TODO: Define the Dirichlet boundary conditions for a uniaxial
    #       stress state.
    #       1) Create a list 'dirichlet_idx' containing the indices of
    #          all dofs that are constrained (fixed).
    #       2) Create a list 'idx_tokeep' containing the indices of all
    #          remaining (free) dofs.
    #       3) Assign both lists to the domain:
    #          domain.dirichlet_idx and domain.idx_tokeep
    # ------------------------------------------------------------------

    #### material -----------------------------------------------------
    # material model
    domain.mat = mat
    # material parameters
    domain.mat_par = mat_par

    #################################################################
    # tension
    #################################################################
    # ------------------------------------------------------------------
    # TODO: Tension load case
    #       1) Apply the Neumann boundary conditions: compute the nodal
    #          force vector for a load in positive direction using
    #          get_force(domain, q, f_direction, region_Neumann)
    #       2) Solve the mechanical problem with
    #          mech.solve_problem(domain, solver_config).
    #       3) Store the results:
    #          stretch_tension <- domain.stretch_lam
    #          stress_tension  <- domain.stress_lam
    # ------------------------------------------------------------------

    #################################################################
    # compression
    #################################################################
    # ------------------------------------------------------------------
    # TODO: Compression load case
    #       1) Apply the Neumann boundary conditions: compute the nodal
    #          force vector for a load in negative direction using
    #          get_force(domain, q, f_direction, region_Neumann)
    #       2) Solve the mechanical problem with
    #          mech.solve_problem(domain, solver_config).
    #       3) Store the results:
    #          stretch_compression <- domain.stretch_lam
    #          stress_compression  <- domain.stress_lam
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # TODO: Combine the results of both load cases into single arrays
    # ------------------------------------------------------------------

    ### Plot the results ---------------------------------------------
    # plot_results(quantities, domain, cells_arr, plt_conf)
    plot_stress_stretch(stretch, stress, label="NeoHooke", color="tab:blue")

    return domain


def plot_stress_stretch(stretch, stress, ax=None, **kwargs):
    """
    Plot stress over stretch.

    Parameters
    ----------
    stretch : array_like, shape (m,)
        Stretch values (x-axis).
    stress : array_like, shape (m,)
        Stress values (y-axis).
    ax : matplotlib.axes.Axes, optional
        Axes to plot on. If None, a new figure/axes is created.
    **kwargs :
        Additional keyword arguments passed to ax.plot (e.g. color, label, linestyle).

    Returns
    -------
    ax : matplotlib.axes.Axes
    """
    # ------------------------------------------------------------------
    # TODO: Implement the plotting function.
    # ------------------------------------------------------------------
    pass


if __name__ == '__main__':
    
    import time

    start_real = time.perf_counter()
    start_cpu = time.process_time()

    domain = run()

    end_real = time.perf_counter()
    end_cpu = time.process_time()

    domain.timer.report(total_wall=end_real - start_real, total_cpu=end_cpu - start_cpu)

