"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

from collections.abc import Callable
from typing import Any

import meshio
import numpy as np
import pyvista as pv
from numpy.typing import NDArray


def read_mesh(mesh_file: str):
    block = None

    nodes = {}
    elements = {}

    with open(mesh_file) as msh:
        for line in msh:
            line = line.strip()
            if not line:
                continue

            values = line.split()
            key = values[0]

            # Set current block
            if key == 'nodes' or key == 'quad4':
                block = key
                continue

            # Process node or element lines
            if key.isdigit():
                ID = int(key)

                if block == 'nodes':
                    data = np.array(list(map(np.float64, values[1:])))
                    nodes[ID - 1] = data

                elif block == 'quad4':
                    data = np.array(list(map(int, values[1:]))) - 1
                    elements[ID - 1] = data

    return nodes, elements


def create_mesh_3D(a: float, b: float, c: float, n_a: int, n_b: int, n_c: int, trans: NDArray[np.float64]):
    nodes_2D = create_point_grid(a, b, n_a, n_b, trans)
    nodes_2D_arr = np.array(nodes_2D)
    quads, quad4_cells = create_quad4_cells(nodes_2D_arr)
    nodes_arr = create_layers(nodes_2D_arr, c, n_c)
    elements, elements_arr = create_hex8_cells(len(nodes_2D), quads, n_c)

    return nodes_arr, elements, elements_arr


def create_point_grid(a: float, b: float, n_a: int, n_b: int, trans: NDArray[np.float64]):
    da: float = a / n_a
    db: float = b / n_b

    points: list = []

    for i in range(n_a + 1):
        x = da * i

        for j in range(n_b + 1):
            y = db * j

            p = np.array([x, y, 0.0], dtype=np.float64) + trans
            points.append(p)

    return points


def create_layers(points: list[NDArray[np.float64]], h: float, n_h: int):
    dh: float = h / n_h

    np_2D: int = points.shape[0]
    np_3D: int = np_2D * (n_h + 1)

    points_vol: NDArray[np.float64] = np.empty((np_3D, 3))

    for i in range(n_h + 1):
        points_vol[np_2D * i : np_2D * i + np_2D] = points + np.array([0.0, 0.0, dh * i], dtype=np.float64, order='F')

    return points_vol


def create_quad4_cells(points: list[NDArray[np.float64]], tol: float = 1e-8):
    """
    Create quad4 cells from grid-aligned 2D or 3D points lying on a Cartesian plane.
    Automatically detects whether the grid is in XY, XZ, or YZ plane.
    """

    pts: NDArray[np.float64] = np.asarray(points)

    if pts.shape[1] == 2:
        # Pure 2D input → treat as XY
        active = [0, 1]
    else:
        # Detect which coordinate is (almost) constant
        ranges = np.ptp(pts, axis=0)  # max - min for each coord
        inactive = np.argmin(ranges)

        if ranges[inactive] > tol:
            raise ValueError('Points are not planar within tolerance.')

        # Active coordinates are the other two
        active = [i for i in range(3) if i != inactive]

    # Project onto active plane
    plane_pts = pts[:, active]

    # Find unique grid coordinates
    coord0_vals = np.unique(np.round(plane_pts[:, 0], decimals=8))
    coord1_vals = np.unique(np.round(plane_pts[:, 1], decimals=8))

    n0 = len(coord0_vals)
    n1 = len(coord1_vals)

    # Build structured index grid
    index_grid = -np.ones((n1, n0), dtype=int)

    for idx, (c0, c1) in enumerate(plane_pts):
        i = np.argmin(np.abs(coord0_vals - c0))
        j = np.argmin(np.abs(coord1_vals - c1))
        index_grid[j, i] = idx

    # Generate quad connectivity
    quads = []
    for j in range(n1 - 1):
        for i in range(n0 - 1):
            n0_ = index_grid[j, i]
            n1_ = index_grid[j, i + 1]
            n2_ = index_grid[j + 1, i + 1]
            n3_ = index_grid[j + 1, i]

            if -1 not in (n0_, n1_, n2_, n3_):
                quads.append([n0_, n1_, n2_, n3_])

    cells = np.hstack([[4, *quad] for quad in quads]).astype(np.int64)

    return np.array(quads, dtype=np.int64), cells


def create_hex8_cells(n_points: int, quads: NDArray[np.int64], n_h: int):
    # Prism cells
    hexahedrons: list = []

    for i in range(n_h):
        for quad in quads:
            a, b, c, d = quad

            a0, b0, c0, d0 = (
                i * n_points + a,
                i * n_points + b,
                i * n_points + c,
                i * n_points + d,
            )
            a1, b1, c1, d1 = a0 + n_points, b0 + n_points, c0 + n_points, d0 + n_points

            # Order: base triangle, then top triangle
            hexahedrons.append([a0, b0, c0, d0, a1, b1, c1, d1])  # HEXAHEDRON

    cells = np.hstack([[8, *hex8] for hex8 in hexahedrons]).astype(np.int64)

    return hexahedrons, cells


###########################################################################
# Routines for importing meshes from other meshing software
###########################################################################


def reorder_hex8(nodes_xyz: NDArray[np.float64], cell: NDArray[np.int64]) -> NDArray[np.int64]:
        """
        Reorder an arbitrary Hex8 connectivity into the reference ordering expected by the shape functions.

        Reference ordering:

            7---------6
           /|        /|
          4---------5 |
          | |       | |
          | 3-------|-2
          |/        |/
          0---------1

        with:
            local 0 = (-,-,-)
            local 1 = (+,-,-)
            local 2 = (+,+,-)
            local 3 = (-,+,-)
            local 4 = (-,-,+)
            local 5 = (+,-,+)
            local 6 = (+,+,+)
            local 7 = (-,+,+)
        """

        # Element coordinates
        pts: NDArray[np.float64] = nodes_xyz[cell]

        # Element centroid
        c: NDArray[np.float64] = pts.mean(axis=0)

        # Relative coordinates
        rel: NDArray[np.float64] = pts - c

        # Build octant signature
        signs: NDArray[np.float64] = np.sign(rel)

        # Replace zeros robustly
        signs[signs == 0] = 1

        # Reference octant map
        ref: dict[tuple[int, int, int], int] = {
            (-1, -1, -1): 0,
            (+1, -1, -1): 1,
            (+1, +1, -1): 2,
            (-1, +1, -1): 3,
            (-1, -1, +1): 4,
            (+1, -1, +1): 5,
            (+1, +1, +1): 6,
            (-1, +1, +1): 7,
        }

        # Reorder connectivities to comply with reference
        reordered_cell: NDArray[np.int64] = np.empty(8, dtype=np.int64)

        for node_ID, octant_signs in zip(cell, signs, strict=False):
            key = tuple(int(sign_component) for sign_component in octant_signs)
            reordered_cell[ref[key]] = node_ID

        # Enforce right-hand convention
        p: NDArray[np.float64] = nodes_xyz[reordered_cell]

        v1: NDArray[np.float64] = p[1] - p[0]
        v2: NDArray[np.float64] = p[3] - p[0]
        v3: NDArray[np.float64] = p[4] - p[0]

        if np.dot(np.cross(v1, v2), v3) < 0:
            reordered_cell[[1, 3]] = reordered_cell[[3, 1]]
            reordered_cell[[5, 7]] = reordered_cell[[7, 5]]

        return reordered_cell



