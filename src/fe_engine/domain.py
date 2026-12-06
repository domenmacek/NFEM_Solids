"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

from src.utils.timer import Timer


class Domain:

    def __init__(self, nodes, elements):

        self.nodes = nodes # np.array (n,3)
        self.elements = elements
        self.n_el = len(elements)

        self.doflocal = 3
        self.dofglobal = self.doflocal * len(self.nodes)

        self.force = None
        self.dirichlet_idx = None
        self.idx_tokeep = None

        self.el_DxN = {}
        self.el_detJ = {}
        self.el_weights = {}

        self.el_F = {} # deformation gradient in elements
        self.el_E = {} # Green-Lagrange strain tensor in elements

        self.mat = None
        self.mat_par = None
        self.el_PK2 = {} # 2. PK stress tensor in elements
        self.el_D_SE = {} # Voigt-type representation of C_SE (material tangent)

        self.node_u = {} # solution in nodes
        self.U = None

        self.stretch_lam = None
        self.stress_lam = None

        self.timer = Timer()
        self.cores = 4

        return
