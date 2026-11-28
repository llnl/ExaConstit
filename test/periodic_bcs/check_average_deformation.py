#!/usr/bin/env python3
"""Check the volume-averaged deformation gradient of a periodic run against the macroscopic one.

Usage: check_average_deformation.py RESULT_DIR DT "L11 L12 L13 L21 L22 L23 L31 L32 L33" \
           [COLUMNS] [RELATIVE_TOLERANCE]

DT = "auto" takes each step's dt from the time column (automatic time stepping, retries).

With periodic BCs the box corners move with the affine velocity Lbar (x - x0) of the current
geometry, so after n steps of size dt the macroscopic deformation gradient is exactly
F_bar_n = (I + dt Lbar)^n (the product of (I + dt_k Lbar) for varying steps), whatever the
material. For a periodic fluctuation the volume average
of F (avg_def_grad_global.txt, columns F11 F21 F31 F12 F22 F32 F13 F23 F33) equals F_bar_n in
every column j whose face pair is periodic; COLUMNS lists those (e.g. "01" for x and y; default
"012"). Plain Python. Exit status 0 if every checked entry agrees to RELATIVE_TOLERANCE
(default 1e-8).
"""
import os
import sys


def find_file(path):
    for root, _dirs, files in os.walk(path):
        if "avg_def_grad_global.txt" in files:
            return os.path.join(root, "avg_def_grad_global.txt")
    sys.exit(f"check_average_deformation: no avg_def_grad_global.txt under {path}")


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def main():
    path, dt_arg = sys.argv[1], sys.argv[2]
    L = [float(x) for x in sys.argv[3].split()]
    columns = [int(c) for c in (sys.argv[4] if len(sys.argv) > 4 else "012")]
    tol = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0e-8
    F_bar = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    worst = 0.0
    with open(find_file(path)) as f:
        rows = [[float(x) for x in line.split()] for line in f
                if line.strip() and not line.lstrip().startswith("#")]
    t_previous = 0.0
    for n, row in enumerate(rows, start=1):
        dt = row[0] - t_previous if dt_arg == "auto" else float(dt_arg)
        t_previous = row[0]
        step = [[(1.0 if i == j else 0.0) + dt * L[3 * i + j] for j in range(3)] for i in range(3)]
        F_bar = matmul(step, F_bar)
        F = [[row[2 + 3 * j + i] for j in range(3)] for i in range(3)]  # column-major
        for i in range(3):
            for j in columns:
                worst = max(worst, abs(F[i][j] - F_bar[i][j]))
    print(f"largest |<F> - (I + dt L)^n| over {len(rows)} steps, columns {columns}: "
          f"{worst:.3e} (tolerance {tol:.1e})")
    return 0 if worst <= tol else 1


if __name__ == "__main__":
    sys.exit(main())
