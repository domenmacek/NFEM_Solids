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

##########################################################################
# I-beam structure
##########################################################################


def create_I_beam_mesh_3D(L: float, bf: float, tf: float, hw: float, tw: float, n_L: int, n_bf: int, n_tf: int, n_hw: int, n_tw: int, trans: NDArray[np.float64]):
    """
    Creates a 3D I-beam girder along the X-axis using Hex8 elements.

    Parameters:
        L: Total length of the beam (X-direction)
        bf: Flange width (Z-direction)
        tf: Flange thickness (Y-direction)
        hw: Web height (Y-direction, distance between flanges)
        tw: Web thickness (Z-direction)
        n_L: Elements along length
        n_bf: Elements across flange overhangs
        n_tf: Elements through flange thickness
        n_hw: Elements through web height
        n_tw: Elements through web thickness
        trans: 3D translation vector
    """
    if trans is None:
        trans = np.zeros(3, dtype=np.float64)

    # 1. Define block lengths
    # X: Single segment for the length
    lx = [L]
    # Y: Bottom Flange, Web, Top Flange
    ly = [tf, hw, tf]
    # Z: Left overhang, Web thickness, Right overhang
    lz = [(bf - tw) / 2.0, tw, (bf - tw) / 2.0]

    # 2. Define element subdivisions
    nx = [n_L]
    ny = [n_tf, n_hw, n_tf]
    nz = [n_bf, n_tw, n_bf]

    def generate_points_1d(lengths, divisions):
        pts = [0.0]
        current = 0.0
        for l, n in zip(lengths, divisions, strict=False):
            for _ in range(n):
                current += l / n
                pts.append(current)
        return np.array(pts)

    x_pts = generate_points_1d(lx, nx)
    y_pts = generate_points_1d(ly, ny)
    z_pts = generate_points_1d(lz, nz)

    N_x, N_y, _N_z = len(x_pts), len(y_pts), len(z_pts)

    bx_idx = [0] * n_L  # Only one macro-block in X
    by_idx = []
    for blk_idx, n in enumerate(ny):
        by_idx.extend([blk_idx] * n)
    bz_idx = []
    for blk_idx, n in enumerate(nz):
        bz_idx.extend([blk_idx] * n)

    # 3. Solid logic for I-beam cross-section
    def is_solid(by, bz):
        # Bottom flange (all Z), Web (only middle Z), Top flange (all Z)
        return (by == 0) or (by == 1 and bz == 1) or (by == 2)

    def node_id(i, j, k):
        return i + j * N_x + k * N_x * N_y

    elements_raw = []
    for k in range(len(bz_idx)):
        for j in range(len(by_idx)):
            if is_solid(by_idx[j], bz_idx[k]):
                for i in range(len(bx_idx)):
                    n0 = node_id(i, j, k)
                    n1 = node_id(i + 1, j, k)
                    n2 = node_id(i + 1, j + 1, k)
                    n3 = node_id(i, j + 1, k)
                    n4 = node_id(i, j, k + 1)
                    n5 = node_id(i + 1, j, k + 1)
                    n6 = node_id(i + 1, j + 1, k + 1)
                    n7 = node_id(i, j + 1, k + 1)
                    elements_raw.append([n0, n1, n2, n3, n4, n5, n6, n7])

    # 4. Extract used nodes and map
    used_nodes = sorted(list({nid for hex_nodes in elements_raw for nid in hex_nodes}))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(used_nodes)}

    nodes_arr = np.empty((len(used_nodes), 3), dtype=np.float64)
    for old_id, new_id in old_to_new.items():
        i = old_id % N_x
        j = (old_id // N_x) % N_y
        k = old_id // (N_x * N_y)
        nodes_arr[new_id] = [x_pts[i], y_pts[j], z_pts[k]]

    nodes_arr += np.asarray(trans, dtype=np.float64)

    # 5. Finalize PyVista structures
    hexahedrons = []
    cells_list = []
    for hex_nodes in elements_raw:
        new_hex = [old_to_new[nid] for nid in hex_nodes]
        hexahedrons.append(new_hex)
        cells_list.extend([8, *new_hex])

    return nodes_arr, hexahedrons, np.array(cells_list, dtype=np.int64)


##########################################################################
# frame structure
##########################################################################


def create_frame_mesh_3D(L: float, H: float, bf: float, tf: float, hw: float, tw: float, n_span: int, n_H: int, n_bf: int, n_tf: int, n_hw: int, n_tw: int, trans: NDArray[np.float64]):
    """
    Creates a 3D frame composed of two columns and a top girder,
    all featuring an I-profile cross-section, exclusively using Hex8 elements.

    Parameters:
        L: Total outer width of the frame (span)
        H: Total height of the columns (including the girder)
        bf: Flange width (in Z-direction)
        tf: Flange thickness (in-plane)
        hw: Web height (distance between inner and outer flanges)
        tw: Web thickness (in Z-direction)
        n_span: Number of elements along the empty inner span
        n_H: Number of elements along the vertical column clear height
        n_bf: Number of elements across the flange overhangs
        n_tf: Number of elements across the flange thickness
        n_hw: Number of elements across the web height
        n_tw: Number of elements across the web thickness
        trans: 3D translation vector

    Returns:
        nodes_arr: NDArray of nodal coordinates
        hexahedrons: List of hex8 element connectivities
        cells_arr: PyVista compliant 1D cells array
    """
    if trans is None:
        trans = np.zeros(3, dtype=np.float64)

    # Total in-plane depth of the I-profile
    D = 2 * tf + hw
    if L <= 2 * D:
        raise ValueError(
            'Frame width L must be greater than 2*(2*tf + hw) to accommodate the span.'
        )

    # 1. Define block lengths in X, Y, Z
    # X: Left Col [flange, web, flange], Span, Right Col [flange, web, flange]
    lx = [tf, hw, tf, L - 2 * D, tf, hw, tf]
    # Y: Columns clear height, Girder [bottom flange, web, top flange]
    ly = [H - D, tf, hw, tf]
    # Z: Front overhang, Web thickness, Back overhang
    lz = [(bf - tw) / 2.0, tw, (bf - tw) / 2.0]

    # 2. Define element subdivisions per block
    nx = [n_tf, n_hw, n_tf, n_span, n_tf, n_hw, n_tf]
    ny = [n_H, n_tf, n_hw, n_tf]
    nz = [n_bf, n_tw, n_bf]

    # Helper to generate 1D nodal coordinates
    def generate_points_1d(lengths, divisions):
        pts = [0.0]
        current = 0.0
        for l, n in zip(lengths, divisions, strict=False):
            for _ in range(n):
                current += l / n
                pts.append(current)
        return np.array(pts)

    x_pts = generate_points_1d(lx, nx)
    y_pts = generate_points_1d(ly, ny)
    z_pts = generate_points_1d(lz, nz)

    N_x, N_y, _N_z = len(x_pts), len(y_pts), len(z_pts)

    # Helper to map each element back to its macro-block ID
    def get_block_indices(divisions):
        indices = []
        for blk_idx, n in enumerate(divisions):
            indices.extend([blk_idx] * n)
        return indices

    bx_idx = get_block_indices(nx)
    by_idx = get_block_indices(ny)
    bz_idx = get_block_indices(nz)

    # 3. Boolean logic to determine if a block belongs to the I-frame
    def is_solid(bx, by, bz):
        # Columns have flanges at edges (bz in 0,1,2) and web in the middle (bz = 1)
        is_left_col = (
            (bx == 0 and bz in (0, 1, 2))
            or (bx == 1 and bz == 1)
            or (bx == 2 and bz in (0, 1, 2))
        )

        is_right_col = (
            (bx == 6 and bz in (0, 1, 2))
            or (bx == 5 and bz == 1)
            or (bx == 4 and bz in (0, 1, 2))
        )

        # Girder spans horizontally
        is_girder = (
            (by == 1 and bz in (0, 1, 2))
            or (by == 2 and bz == 1)
            or (by == 3 and bz in (0, 1, 2))
        )

        return (is_left_col and bx <= 2) or (is_right_col and bx >= 4) or is_girder

    # Flat index of a node in the 3D grid
    def node_id(i, j, k):
        return i + j * N_x + k * N_x * N_y

    elements_raw = []

    # 4. Generate Hex8 elements strictly for the solid regions
    for k in range(len(bz_idx)):
        for j in range(len(by_idx)):
            for i in range(len(bx_idx)):
                if is_solid(bx_idx[i], by_idx[j], bz_idx[k]):
                    # Standard VTK/PyVista Hex8 node ordering
                    n0 = node_id(i, j, k)
                    n1 = node_id(i + 1, j, k)
                    n2 = node_id(i + 1, j + 1, k)
                    n3 = node_id(i, j + 1, k)
                    n4 = node_id(i, j, k + 1)
                    n5 = node_id(i + 1, j, k + 1)
                    n6 = node_id(i + 1, j + 1, k + 1)
                    n7 = node_id(i, j + 1, k + 1)
                    elements_raw.append([n0, n1, n2, n3, n4, n5, n6, n7])

    # 5. Extract only the used nodes and map to a dense array
    used_nodes = set()
    for hex_nodes in elements_raw:
        used_nodes.update(hex_nodes)

    used_nodes_sorted = sorted(list(used_nodes))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(used_nodes_sorted)}

    nodes_arr = np.empty((len(used_nodes_sorted), 3), dtype=np.float64)
    for old_id, new_id in old_to_new.items():
        i = old_id % N_x
        j = (old_id // N_x) % N_y
        k = old_id // (N_x * N_y)
        nodes_arr[new_id] = [x_pts[i], y_pts[j], z_pts[k]]

    nodes_arr += np.asarray(trans, dtype=np.float64)

    # 6. Build the final data structures
    hexahedrons = []
    cells_list = []

    for hex_nodes in elements_raw:
        new_hex = [old_to_new[nid] for nid in hex_nodes]
        hexahedrons.append(new_hex)
        # Prefix the cell with the number of points (8) for PyVista
        cells_list.append(8)
        cells_list.extend(new_hex)

    cells_arr = np.array(cells_list, dtype=np.int64)

    return nodes_arr, hexahedrons, cells_arr
