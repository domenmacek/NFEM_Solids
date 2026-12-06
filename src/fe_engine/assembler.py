"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2026-04-23
Last Modified: 2026-06-09

License: MIT
"""

import src.fe_engine.kinematics as kinem

####################################################################################
#                           Assembler
####################################################################################


def assemble_F_int_F_ext(domain):
    # compute kinematics in each element: F, E, etc.
    kinem.kinematics(domain)
    
    # assemble global internal force vector
    F_int = None

    # get the global external force vector
    F_ext = None

    return F_int, F_ext
