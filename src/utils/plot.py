"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-07-01

License: MIT
"""

from collections.abc import Callable
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from src.fe_engine.voigt import voigt_to_stress_tensor, stress_tensor_to_voigt

plt_conf = {
    'window_size': None, #(3000, 2000),
    'show_edges': True,
    'line_width': 1.,
    'show_nodes': False,
    'point_size': 2,
    'node_ids': True,
    'glyphs_factor': 0.5,
    'warp_factor': 1.0,
    'color': np.array([99, 185, 255])/255,
    'opacity': 1.0,
    'ambient': 0.1,
    'intensity': 0.15,
    'grid_and_origin': False,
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

    if 'stress' in quantities:
        plot_stress(U, el_F, el_PK2, nodes_xyz, n_el, cells_arr, plt_conf)
            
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




def plot_stress(
    U: NDArray[np.float64],
    el_F: dict[int, NDArray[np.float64]],
    el_PK2: dict[int, NDArray[np.float64]],
    nodes_xyz: NDArray[np.float64],
    n_cells: int,
    cells_arr: NDArray[np.int64],
    plt_conf: dict[str, Any],
) -> None:
    """
    All-in-one method for plotting stresses

    von_mises_m1:
        1. compute von-Mises stress at each GP individually
        2. average von-Mises stress for all GPs
        3. result: constant stress over the whole element

    von_mises_m2:
        1. compute von-Mises stress at each GP individually
        2. extrapolate stresses to nodes
        3. average the stresses (depending on how many elements contributed to the node) → one von-Mises stress for each node

    von_mises_m3:
        1. compute Cauchy stress at each GP individually
        2. extrapolate Cauchy components to nodes
        3. average the components (depending on how many elements contributed to the node) → one Cauchy stress tensor for each node
        4. compute von-Mises stress at nodes

    von_mises_spr: uses Superconvergent Patch Recovery (w/o equilibrium constraint) for recovering nodal Cauchy stress tensor

    max_m3:
        1. compute Cauchy stress at each GP individually
        2. extrapolate Cauchy components to nodes
        3. average the components (depending on how many elements contributed to the node) → one Cauchy stress tensor for each node
        4. compute maximum principal stress at nodes

    max_spr: uses Superconvergent Patch Recovery (w/o equilibrium constraint) for recovering nodal Cauchy stress tensor

    min_m3:
        1. compute Cauchy stress at each GP individually
        2. extrapolate Cauchy components to nodes
        3. average the components (depending on how many elements contributed to the node) → one Cauchy stress tensor for each node
        4. compute minimum principal stress at nodes

    min_spr: uses Superconvergent Patch Recovery (w/o equilibrium constraint) for recovering nodal Cauchy stress tensor
    """

    plotter = pv.Plotter(
        off_screen=not plt_conf['show'],
        window_size=plt_conf['window_size'],
        lighting='light_kit',  # multiple lights, softer shadows
    )

    if plt_conf['stress_to_plot'] == 'von_mises_m1':
        el_vM: dict = {}

        for el_ID, PK2 in el_PK2.items():
            vM_GPs: NDArray[np.float64] = np.zeros(8, dtype=np.float64)

            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor: NDArray[np.float64] = (
                    (1.0 / J) * F @ PK2_GP_tensor @ F.T
                )

                vM_GP: np.float64 = von_Mises_from_voigt(
                    stress_tensor_to_voigt(sigma_GP_tensor)
                )
                vM_GPs[j] = vM_GP

            el_vM[el_ID] = vM_GPs

        el_vM_avg: NDArray[np.float64] = np.zeros(n_cells, dtype=np.float64)

        for el_ID in range(n_cells):
            el_vM_avg[el_ID] = np.mean(el_vM[el_ID])

        stress_nodal: NDArray[np.float64] = el_vM_avg
        del el_vM_avg
    elif plt_conf['stress_to_plot'] == 'von_mises_m2':
        el_vM: dict = {}

        for el_ID, PK2 in el_PK2.items():
            vM_GPs: NDArray[np.float64] = np.zeros(8, dtype=np.float64)

            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor: NDArray[np.float64] = (
                    (1.0 / J) * F @ PK2_GP_tensor @ F.T
                )

                vM_GP: np.float64 = von_Mises_from_voigt(
                    stress_tensor_to_voigt(sigma_GP_tensor)
                )
                vM_GPs[j] = vM_GP

            el_vM[el_ID] = vM_GPs

        from ..element.hex8 import extrapolate_scalar_field_to_nodes

        n_nodes: int = nodes_xyz.shape[0]
        vM_summed: NDArray[np.float64] = np.zeros(n_nodes, dtype=np.float64)
        n_contrib: NDArray[np.float64] = np.zeros(n_nodes, dtype=np.float64)

        for el_ID, vM_GP in el_vM.items():
            vM_nodes: NDArray[np.float64] = extrapolate_scalar_field_to_nodes(vM_GP)

            conn = cells_arr.reshape(-1, 9)[el_ID, 1:]
            for a in range(8):
                node_ID = conn[a]
                vM_summed[node_ID] += vM_nodes[a]
                n_contrib[node_ID] += 1.0

        vM_nodal: NDArray[np.float64] = vM_summed / np.maximum(
            n_contrib, 1.0
        )  # shape (n_nodes,)

        stress_nodal: NDArray[np.float64] = vM_nodal
        del vM_nodal
    elif plt_conf['stress_to_plot'] == 'von_mises_m3':
        el_Cauchy: dict = {}

        for el_ID, PK2 in el_PK2.items():
            sigma: NDArray[np.float64] = np.zeros((6, 8), dtype=np.float64)

            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor: NDArray[np.float64] = (
                    (1.0 / J) * F @ PK2_GP_tensor @ F.T
                )
                sigma[:, j] = stress_tensor_to_voigt(sigma_GP_tensor)

            el_Cauchy[el_ID] = sigma

        from ..element.hex8 import extrapolate_tensor_field_to_nodes

        n_nodes: int = nodes_xyz.shape[0]
        sigma_summed: NDArray[np.float64] = np.zeros(
            (n_nodes, 6), dtype=np.float64
        )  # six components for each node
        n_contrib: NDArray[np.float64] = np.zeros(
            n_nodes, dtype=np.float64
        )  # how many elements contributed to the node

        for el_ID, sigma in el_Cauchy.items():
            sigma_nodes: NDArray[np.float64] = extrapolate_tensor_field_to_nodes(sigma)

            conn = cells_arr.reshape(-1, 9)[el_ID, 1:]
            for a in range(8):
                node_ID = conn[a]
                sigma_summed[node_ID, :] += sigma_nodes[:, a]
                n_contrib[node_ID] += 1.0

        sigma_nodes_avg: NDArray[np.float64] = sigma_summed / np.maximum(
            n_contrib[:, None], 1.0
        )  # shape (n_nodes, 6)
        vM_nodal: NDArray[np.float64] = np.array(
            [von_Mises_from_voigt(sigma_nodes_avg[i, :]) for i in range(n_nodes)]
        )

        stress_nodal: NDArray[np.float64] = vM_nodal
        del vM_nodal
    elif plt_conf['stress_to_plot'] == 'von_mises_spr':
        if cells_arr[0] == 8:
            from ..element.hex8 import GaussPoints
            n_gp = 8
        elif cells_arr[0] == 10:
            from ..element.tet10 import GaussPoints
            n_gp = 5
        elif cells_arr[0] == 20:
            from ..element.hex20 import GaussPoints
            n_gp = 27

        from .SPR import SPR_recover_stress, compute_GP_coords

        n_elements: int = n_cells
        n_nodes: int = nodes_xyz.shape[0]

        GP_stresses: NDArray[np.float64] = np.zeros(
            (n_elements, n_gp, 6), dtype=np.float64
        )

        for el_ID, PK2 in el_PK2.items():
            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor = (1.0 / J) * F @ PK2_GP_tensor @ F.T
                GP_stresses[el_ID, j] = stress_tensor_to_voigt(sigma_GP_tensor)

        if cells_arr[0] == 8:
            elements = cells_arr.reshape(-1, 9)[:, 1:]  # (n_elements, 8)
        elif cells_arr[0] == 10:
            elements = cells_arr.reshape(-1, 11)[:, 1:]  # (n_elements, 10)
        elif cells_arr[0] == 20:
            elements = cells_arr.reshape(-1, 21)[:, 1:]  # (n_elements, 20)

        GP_coords_ref, _ = GaussPoints()
        GP_coords: NDArray[np.float64] = compute_GP_coords(
            elements, nodes_xyz, GP_coords_ref
        )

        sigma_nodes: NDArray[np.float64] = SPR_recover_stress(
            elements, nodes_xyz, GP_coords, GP_stresses
        )  # (n_nodes, 6)

        vM_nodal: NDArray[np.float64] = np.array(
            [von_Mises_from_voigt(sigma_nodes[i, :]) for i in range(n_nodes)]
        )

        stress_nodal: NDArray[np.float64] = vM_nodal
        del vM_nodal
    elif plt_conf['stress_to_plot'] == 'max_m3':
        el_maxPr: dict = {}

        for el_ID, PK2 in el_PK2.items():
            sigma: NDArray[np.float64] = np.zeros((6, 8), dtype=np.float64)

            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor: NDArray[np.float64] = (
                    (1.0 / J) * F @ PK2_GP_tensor @ F.T
                )
                sigma[:, j] = stress_tensor_to_voigt(sigma_GP_tensor)

            el_maxPr[el_ID] = sigma

        from ..element.hex8 import extrapolate_tensor_field_to_nodes

        n_nodes: int = nodes_xyz.shape[0]
        sigma_summed: NDArray[np.float64] = np.zeros(
            (n_nodes, 6), dtype=np.float64
        )  # six components for each node
        n_contrib: NDArray[np.float64] = np.zeros(
            n_nodes, dtype=np.float64
        )  # how many elements contributed to the node

        for el_ID, sigma in el_maxPr.items():
            sigma_nodes: NDArray[np.float64] = extrapolate_tensor_field_to_nodes(sigma)

            conn = cells_arr.reshape(-1, 9)[el_ID, 1:]
            for a in range(8):
                node_ID = conn[a]
                sigma_summed[node_ID, :] += sigma_nodes[:, a]
                n_contrib[node_ID] += 1.0

        sigma_nodes_avg: NDArray[np.float64] = sigma_summed / np.maximum(
            n_contrib[:, None], 1.0
        )  # shape (n_nodes, 6)
        maxPr_nodal: NDArray[np.float64] = np.array(
            [
                np.linalg.eigvalsh(voigt_to_stress_tensor(sigma_nodes_avg[i, :])).max()
                for i in range(n_nodes)
            ]
        )

        stress_nodal: NDArray[np.float64] = maxPr_nodal
        del maxPr_nodal
    elif plt_conf['stress_to_plot'] == 'max_spr':
        if cells_arr[0] == 8:
            from ..element.hex8 import GaussPoints
            n_gp = 8
        elif cells_arr[0] == 10:
            from ..element.tet10 import GaussPoints
            n_gp = 5
        elif cells_arr[0] == 20:
            from ..element.hex20 import GaussPoints
            n_gp = 27

        from .SPR import SPR_recover_stress, compute_GP_coords

        n_elements: int = n_cells
        n_nodes: int = nodes_xyz.shape[0]

        GP_stresses: NDArray[np.float64] = np.zeros(
            (n_elements, n_gp, 6), dtype=np.float64
        )

        for el_ID, PK2 in el_PK2.items():
            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor = (1.0 / J) * F @ PK2_GP_tensor @ F.T
                GP_stresses[el_ID, j] = stress_tensor_to_voigt(sigma_GP_tensor)

        if cells_arr[0] == 8:
            elements = cells_arr.reshape(-1, 9)[:, 1:]  # (n_elements, 8)
        elif cells_arr[0] == 10:
            elements = cells_arr.reshape(-1, 11)[:, 1:]  # (n_elements, 10)
        elif cells_arr[0] == 20:
            elements = cells_arr.reshape(-1, 21)[:, 1:]  # (n_elements, 20)

        GP_coords_ref, _ = GaussPoints()
        GP_coords: NDArray[np.float64] = compute_GP_coords(
            elements, nodes_xyz, GP_coords_ref
        )

        sigma_nodes: NDArray[np.float64] = SPR_recover_stress(
            elements, nodes_xyz, GP_coords, GP_stresses
        )  # (n_nodes, 6)

        max_principal = np.array(
            [
                np.linalg.eigvalsh(voigt_to_stress_tensor(sigma_nodes[i])).max()
                for i in range(n_nodes)
            ]
        )

        stress_nodal = max_principal
        del max_principal
    elif plt_conf['stress_to_plot'] == 'min_m3':
        el_minPr: dict = {}

        for el_ID, PK2 in el_PK2.items():
            sigma: NDArray[np.float64] = np.zeros((6, 8), dtype=np.float64)

            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor: NDArray[np.float64] = (
                    (1.0 / J) * F @ PK2_GP_tensor @ F.T
                )
                sigma[:, j] = stress_tensor_to_voigt(sigma_GP_tensor)

            el_minPr[el_ID] = sigma

        from ..element.hex8 import extrapolate_tensor_field_to_nodes

        n_nodes: int = nodes_xyz.shape[0]
        sigma_summed: NDArray[np.float64] = np.zeros(
            (n_nodes, 6), dtype=np.float64
        )  # six components for each node
        n_contrib: NDArray[np.float64] = np.zeros(
            n_nodes, dtype=np.float64
        )  # how many elements contributed to the node

        for el_ID, sigma in el_minPr.items():
            sigma_nodes: NDArray[np.float64] = extrapolate_tensor_field_to_nodes(sigma)

            conn = cells_arr.reshape(-1, 9)[el_ID, 1:]
            for a in range(8):
                node_ID = conn[a]
                sigma_summed[node_ID, :] += sigma_nodes[:, a]
                n_contrib[node_ID] += 1.0

        sigma_nodes_avg: NDArray[np.float64] = sigma_summed / np.maximum(
            n_contrib[:, None], 1.0
        )  # shape (n_nodes, 6)
        minPr_nodal: NDArray[np.float64] = np.array(
            [
                np.linalg.eigvalsh(voigt_to_stress_tensor(sigma_nodes_avg[i, :])).min()
                for i in range(n_nodes)
            ]
        )

        stress_nodal: NDArray[np.float64] = minPr_nodal
        del minPr_nodal
    elif plt_conf['stress_to_plot'] == 'min_spr':
        if cells_arr[0] == 8:
            from ..element.hex8 import GaussPoints
            n_gp = 8
        elif cells_arr[0] == 10:
            from ..element.tet10 import GaussPoints
            n_gp = 5
        elif cells_arr[0] == 20:
            from ..element.hex20 import GaussPoints
            n_gp = 27

        from .SPR import SPR_recover_stress, compute_GP_coords

        n_elements: int = n_cells
        n_nodes: int = nodes_xyz.shape[0]

        GP_stresses: NDArray[np.float64] = np.zeros(
            (n_elements, n_gp, 6), dtype=np.float64
        )

        for el_ID, PK2 in el_PK2.items():
            for j in range(PK2.shape[1]):
                PK2_GP: NDArray[np.float64] = PK2[:, j]
                PK2_GP_tensor: NDArray[np.float64] = voigt_to_stress_tensor(PK2_GP)

                F: NDArray[np.float64] = el_F[el_ID][:, :, j]
                J: NDArray[np.float64] = np.linalg.det(F)

                sigma_GP_tensor = (1.0 / J) * F @ PK2_GP_tensor @ F.T
                GP_stresses[el_ID, j] = stress_tensor_to_voigt(sigma_GP_tensor)

        if cells_arr[0] == 8:
            elements = cells_arr.reshape(-1, 9)[:, 1:]  # (n_elements, 8)
        elif cells_arr[0] == 10:
            elements = cells_arr.reshape(-1, 11)[:, 1:]  # (n_elements, 10)
        elif cells_arr[0] == 20:
            elements = cells_arr.reshape(-1, 21)[:, 1:]  # (n_elements, 20)

        GP_coords_ref, _ = GaussPoints()
        GP_coords: NDArray[np.float64] = compute_GP_coords(
            elements, nodes_xyz, GP_coords_ref
        )

        sigma_nodes: NDArray[np.float64] = SPR_recover_stress(
            elements, nodes_xyz, GP_coords, GP_stresses
        )  # (n_nodes, 6)

        min_principal = np.array(
            [
                np.linalg.eigvalsh(voigt_to_stress_tensor(sigma_nodes[i])).min()
                for i in range(n_nodes)
            ]
        )

        stress_nodal = min_principal
        del min_principal
    else:
        print('Invalid input.')

    displacement = np.zeros(nodes_xyz.shape, dtype=np.float64)

    if cells_arr[0] == 4:
        mesh = mesh_quad4_cells(plotter, nodes_xyz, n_cells, cells_arr, plt_conf)
        displacement[:, :2] = U.reshape(nodes_xyz.shape[0], 2)
    # elif cells_arr[0] == 6:
    #     plot_prism6_cells(plotter, nodes_xyz, n_cells, cells_arr, plt_conf)
    elif cells_arr[0] == 8:
        mesh = mesh_hex8_cells(plotter, nodes_xyz, n_cells, cells_arr, plt_conf)
        displacement[:, :] = U.reshape(nodes_xyz.shape[0], 3)
    elif cells_arr[0] == 10:
        mesh = mesh_tet10_cells(plotter, nodes_xyz, n_cells, cells_arr, plt_conf)
        displacement[:, :] = U.reshape(nodes_xyz.shape[0], 3)
    elif cells_arr[0] == 20:
        mesh = mesh_hex20_cells(plotter, nodes_xyz, n_cells, cells_arr, plt_conf)
        displacement[:, :] = U.reshape(nodes_xyz.shape[0], 3)

    mesh['displacement'] = displacement
    mesh['stress'] = stress_nodal
    warped = mesh.warp_by_vector('displacement', factor=plt_conf['warp_factor'])

    plotter.add_mesh(
        warped,
        scalars='stress',
        # cmap="viridis",
        # cmap="coolwarm",
        cmap='jet',
        # clim=[-abs(U[:,0]).max(), abs(U[:,0]).max()]  # symmetric color range
        show_edges=plt_conf['show_edges'],
        show_scalar_bar=False,  # disable automatic bar
    )

    comp = plt_conf.get('stress_to_plot', 'von_mises_m1')
    title_map = {
        'von_mises_m1': 'von-Mises stress (averaged per element)',
        'von_mises_m2': 'von-Mises stress (extrapolated & averaged at nodes)',
        'von_mises_m3': 'von-Mises stress (extrapolated Cauchy stress)',
        'von_mises_spr': 'von-Mises stress (using SPR)',
        'max_m3': 'maximum principal stresses',
        'max_spr': 'maximum principal stresses (using SPR)',
        'min_m3': 'minimum principal stresses',
        'min_spr': 'minimum principal stresses (using SPR)',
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


###########################################################################
# Computation of measures
###########################################################################


def von_Mises_from_voigt(sigma: NDArray[np.float64]) -> np.float64:
    """
    Compute von Mises stress from 6-component Voigt stress tensor
    """
    s11, s22, s33, s12, s23, s13 = sigma

    return np.sqrt(
        0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2)
        + 3.0 * (s12**2 + s23**2 + s13**2)
    )
