"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

import multiprocessing
import platform
import subprocess


def get_hardware_info():
    logical_cores = multiprocessing.cpu_count()
    system = platform.system()
    gpu_info = 'None detected'

    if system == 'Darwin':
        try:
            cmd = "system_profiler SPDisplaysDataType | grep 'Chipset Model'"
            res = subprocess.check_output(cmd, shell=True).decode('utf-8')
            gpu_info = res.split(':')[-1].strip()
        except Exception:
            gpu_info = 'Apple GPU'
    else:
        try:
            res = subprocess.check_output(['nvidia-smi', '-L'], stderr=subprocess.STDOUT).decode('utf-8')
            gpu_count = len([line for line in res.split('\n') if line.strip()])
            gpu_info = f'{gpu_count} NVIDIA GPU(s)'
        except Exception:
            gpu_info = 'No CUDA drivers'

    return {
        'cores': logical_cores,
        'gpu': gpu_info,
        'arch': platform.machine()
    }


def get_linear_solver():
    hw = get_hardware_info()
    print('-' * 40)
    print(f'Arch:     {hw['arch']}')
    print(f'Hardware: {hw['cores']} Cores | {hw['gpu']}')

    system = platform.system()
    machine = platform.machine()

    # try PARDISO (only makes sense on x86 Linux/Windows)
    if system in ['Linux', 'Windows'] and machine in ['x86_64', 'AMD64']:
        try:
            from pypardiso import spsolve
            # print('Using PARDISO solver')
            print('Solver:   PARDISO')
            print('-' * 40)
            return spsolve
        except ImportError:
            pass

    # try UMFPACK (e.g. for Apple Silicon chips)
    try:
        import scipy.sparse.linalg as sla
        sla.use_solver(useUmfpack=True)
        # print('Using UMFPACK solver')
        print('Solver:   UMFPACK')
        print('-' * 40)
        return sla.spsolve
    except Exception:
        pass

    # fallback
    from scipy.sparse.linalg import spsolve
    # print('Using default SciPy solver (SuperLU)')
    print('Solver:   SciPy (SuperLU)')
    print('-' * 30)
    return spsolve

linear_spsolve = get_linear_solver()
