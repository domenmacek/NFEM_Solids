"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2026-04-24
Last Modified: 2026-04-24

License: MIT
"""


import time

t_real_0 = {}
t_cpu_0 = {}
t_real_1 = {}
t_cpu_1 = {}
dt_real = {}
dt_cpu = {}

def start_time( name ):

    t_real_0[name] = time.perf_counter()
    t_cpu_0[name] = time.process_time()        

    return


def end_time( name ):

    t_cpu_1[name] = time.process_time()
    t_real_1[name] = time.perf_counter()
    dt_cpu[name] = t_cpu_1[name] - t_cpu_0[name]
    dt_real[name] = t_real_1[name] - t_real_0[name]
    print(f"Computation time for {name}: {dt_real[name]}")
    
    return
