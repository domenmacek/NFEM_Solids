"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-06-09

License: MIT
"""

from collections.abc import Callable
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from numpy.typing import NDArray



def plot_cells(all_points: NDArray[np.float64], n_cells: int, cells_arr: NDArray[np.int64], plt_conf: dict[str, Any]):
    plotter = pv.Plotter(
        off_screen=not plt_conf['show'],
        window_size=plt_conf['window_size'],
        lighting='light_kit',  # multiple lights, softer shadows
    )

    if cells_arr[0] == 8:
        plot_hex8_cells(plotter, all_points, n_cells, cells_arr, plt_conf)

    plotter.add_axes()  # adds the interactive 3D coordinate axes widget

    set_plotter(plotter, plt_conf)
    # plotter.show()

    # Clean up
    plotter.close()  # Important: closes rendering window and releases buffers
    del plotter

    return


def plot_quad4_cells(plotter: pv.Plotter, all_points: NDArray[np.float64], n_quad4: int, cells_arr: NDArray[np.int64], plt_conf: dict[str, Any]):
    cell_types = np.full(n_quad4, pv.CellType.QUAD)
    mesh = pv.UnstructuredGrid(cells_arr, cell_types, all_points)

    plot_mesh(plotter, mesh, all_points, plt_conf)

    return


def plot_hex8_cells(plotter: pv.Plotter, all_points: NDArray[np.float64], n_hex8: int, cells_arr: NDArray[np.int64], plt_conf: dict[str, Any]):
    cell_types = np.full(n_hex8, pv.CellType.HEXAHEDRON)
    mesh = pv.UnstructuredGrid(cells_arr, cell_types, all_points)

    plot_mesh(plotter, mesh, all_points, plt_conf)

    return


def plot_tet10_cells(plotter: pv.Plotter, all_points: NDArray[np.float64], n_tet10: int, cells_arr: NDArray[np.int64], plt_conf: dict[str, Any]):
    cell_types = np.full(n_tet10, pv.CellType.QUADRATIC_TETRA)
    mesh = pv.UnstructuredGrid(cells_arr, cell_types, all_points)

    plot_mesh(plotter, mesh, all_points, plt_conf)

    return


def plot_hex20_cells(plotter: pv.Plotter, all_points: NDArray[np.float64], n_hex20: int, cells_arr: NDArray[np.int64], plt_conf: dict[str, Any]):
    cell_types = np.full(n_hex20, pv.CellType.QUADRATIC_HEXAHEDRON)
    mesh = pv.UnstructuredGrid(cells_arr, cell_types, all_points)

    plot_mesh(plotter, mesh, all_points, plt_conf)

    return


def plot_mesh(plotter: pv.Plotter, mesh: pv.UnstructuredGrid, all_points: NDArray[np.float64], plt_conf: dict[str, Any]):
    # Plot
    plotter.add_mesh(
        mesh,
        show_edges=plt_conf['show_edges'],
        color=plt_conf['color'],
        opacity=plt_conf['opacity'],
        ambient=plt_conf['ambient'],
        line_width=plt_conf['line_width'],
    )

    if plt_conf['show_nodes']:
        plotter.add_points(
            all_points,
            color='black',
            point_size=plt_conf['point_size'],
            render_points_as_spheres=True,
        )

    if plt_conf['node_ids']:
        # Add point labels (IDs)
        point_ids = np.arange(all_points.shape[0])
        plotter.add_point_labels(
            all_points, point_ids, font_size=12, point_color='red', text_color='black'
        )

    return


def set_plotter(plotter: pv.Plotter, plt_conf: dict[str, Any]):
    # Add a headlight (light attached to the camera)
    headlight = pv.Light(light_type='headlight', intensity=plt_conf['intensity'])
    plotter.add_light(headlight)

    # Enable parallel (orthographic) projection
    if plt_conf['parallel']:
        plotter.enable_parallel_projection()

    # show grid and origin
    if plt_conf['grid_and_origin']:
        origin = pv.Sphere(radius=1.0, center=(0.0, 0.0, 0.0))
        plotter.add_mesh(origin, color='red', name='origin', render_points_as_spheres=True)
        plotter.show_grid()

    # camera position and show or save
    if plt_conf['views'] is not None:
        for v in plt_conf['views']:
            if v == 'pers':
                pass
            else:
                plotter.camera_position = v

            # Automatically zoom/fit the scene
            plotter.camera.zoom(plt_conf['zoom'])

            out_file = f'{plt_conf["out_dir"]}/{plt_conf["result_name"]}_{v}.png'

            if plt_conf['save'] and not plt_conf['show']:
                plotter.screenshot(out_file, scale=1)
            elif not plt_conf['save'] and plt_conf['show']:
                plotter.show(auto_close=False)
                
            else:
                pass

            plotter.reset_camera()
            
    return


def mesh_hex8_cells(plotter: pv.Plotter, nodes_xyz: NDArray[np.float64], n_hex8: int, cells_arr: NDArray[np.int64], plt_conf: dict[str, Any]):
    cell_types = np.full(n_hex8, pv.CellType.HEXAHEDRON)
    mesh = pv.UnstructuredGrid(cells_arr, cell_types, nodes_xyz)

    return mesh


##########################################################################
# plots: solutions
##########################################################################
def plot_results(quantities, domain, cells_arr, plt_conf):

    nodes_xyz = domain.nodes
    el_F = domain.el_F
    el_PK2 = domain.el_PK2
    n_el = domain.n_el    
    U = domain.U
    
    if 'disp' in quantities:
        plot_disp(U, nodes_xyz, n_el, cells_arr, plt_conf)
            
    return


def plot_disp(
    U: NDArray[np.float64],
    nodes_xyz: NDArray[np.float64],
    n_cells: int,
    cells_arr: NDArray[np.int64],
    plt_conf: dict[str, Any],
) -> None:
    """Method for plotting displacements"""

    plotter = pv.Plotter(
        off_screen=not plt_conf['show'],
        window_size=plt_conf['window_size'],
        lighting='light_kit',  # multiple lights, softer shadows
    )

    displacement = np.zeros(nodes_xyz.shape, dtype=np.float64)

    if cells_arr[0] == 8:
        mesh = mesh_hex8_cells(plotter, nodes_xyz, n_cells, cells_arr, plt_conf)
        displacement[:, :] = U.reshape(nodes_xyz.shape[0], 3)
        
    mag = np.linalg.norm(displacement, axis=1)

    mesh['displacement'] = displacement
    mesh['ux'] = displacement[:, 0]
    mesh['uy'] = displacement[:, 1]
    mesh['uz'] = displacement[:, 2]
    mesh['disp_mag'] = mag
    warped = mesh.warp_by_vector('displacement', factor=plt_conf['warp_factor'])

    plotter.add_mesh(
        warped,
        scalars=plt_conf['component_to_color'],
        # cmap="viridis",
        # cmap="coolwarm",
        cmap='jet',
        # clim=[-abs(U[:,0]).max(), abs(U[:,0]).max()]  # symmetric color range
        show_edges=plt_conf['show_edges'],
        show_scalar_bar=False,  # disable automatic bar
    )

    comp = plt_conf.get('component_to_color', 'uy')
    title_map = {
        'ux': 'Displacement x-direction',
        'uy': 'Displacement y-direction',
        'uz': 'Displacement z-direction',
        'disp_mag': 'Displacement magnitude',
    }
    title = title_map.get(comp, comp)
    plotter.add_scalar_bar(title=title)

    plotter.add_axes()  # adds the interactive 3D coordinate axes widget

    set_plotter(plotter, plt_conf)
    # plotter.show()

    # Clean up
    plotter.close()  # Important: closes rendering window and releases buffers
    del plotter

    return



plt_conf = {
    'window_size': None, #(3000, 2000),
    'show_edges': True,
    'line_width': 1.,
    'show_nodes': False,
    'point_size': 2,
    'node_ids': False,
    'glyphs_factor': 0.5,
    'warp_factor': 1.0,
    'color': np.array([99, 185, 255])/255,
    'opacity': 1.0,
    'ambient': 0.1,
    'intensity': 0.15,
    'grid_and_origin': True,
    'result_name': 'beam',
    'out_dir': './outputs/fem/tests/',
    'show': True,
    'save': False, # False
    'html': False, # set 'show' on False
    'views': ['xz'], # None, 'xy', 'yx',['xy', ]
    'component_to_color': 'disp_mag', # 'ux', 'uy', 'uz', 'disp_mag'
    'stress_to_plot': 'von_mises_spr', # 'von_mises_m1', 'von_mises_m2', 'von_mises_m3', 'von_mises_spr', 'max_m3', 'max_spr', 'min_m3', 'min_spr'
    'parallel': False, # parallel projection (perspective): True
    'clim': None, #[0., 1.5], # color map limits: None, [vmin, vmax]
    #'assembly_all': 'assembly', # which part of the assembly to plot
    'zoom': 1.0,
}
