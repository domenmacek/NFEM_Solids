"""
Author: Domen Macek
Affiliation: RWTH Aachen University / Institute of Applied Mechanics (IFAM)
Email: domen.macek@ifam.rwth-aachen.de

Created: 2025-06-01
Last Modified: 2026-05-23

License: MIT
"""

from contextlib import contextmanager
from time import perf_counter, process_time


class Timer:
    def __init__(self):
        self.wall_times = {}
        self.cpu_times = {}
        self.counts = {}

    @contextmanager
    def section(self, name):
        start_wall = perf_counter()
        start_cpu = process_time()

        try:
            yield

        finally:
            wall = perf_counter() - start_wall
            cpu = process_time() - start_cpu

            self.wall_times[name] = self.wall_times.get(name, 0.0) + wall

            self.cpu_times[name] = self.cpu_times.get(name, 0.0) + cpu

            self.counts[name] = self.counts.get(name, 0) + 1

    def report(self, total_wall=None, total_cpu=None):
        total_wall = (total_wall if total_wall is not None else sum(self.wall_times.values()))

        total_cpu = total_cpu if total_cpu is not None else sum(self.cpu_times.values())

        print('\n' + '=' * 100)
        print('TIMING REPORT')
        print('=' * 100)

        # Header
        print(
            f'{"section":25s} '
            f'{"real [s]":>12s} '
            f'{"real [%]":>10s} '
            f'{"CPU [s]":>12s} '
            f'{"CPU [%]":>10s} '
            f'{"calls":>10s} '
            f'{"avg real [s]":>15s}'
        )

        print('-' * 100)

        items = sorted(self.wall_times.items(), key=lambda x: x[1], reverse=True)

        for name, wall in items:
            cpu = self.cpu_times.get(name, 0.0)
            count = self.counts[name]

            avg_wall = wall / count

            wall_pct = 100.0 * wall / total_wall if total_wall > 0 else 0.0

            cpu_pct = 100.0 * cpu / total_cpu if total_cpu > 0 else 0.0

            print(
                f'{name:25s} '
                f'{wall:12.4f} '
                f'{wall_pct:9.1f}% '
                f'{cpu:12.4f} '
                f'{cpu_pct:9.1f}% '
                f'{count:10d} '
                f'{avg_wall:15.6f}'
            )

        print('-' * 100)

        print(
            f'{"TOTAL":25s} '
            f'{total_wall:12.4f} '
            f'{"100.0%":>10s} '
            f'{total_cpu:12.4f} '
            f'{"100.0%":>10s}'
        )

        print('=' * 100)
