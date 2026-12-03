#!/usr/bin/env python3
"""Check the periodic diagnostics files of a run ([PostProcessing.volume_averages]
periodic_diagnostics = true; doc/periodic_bcs.md, "Is the result right?").

Usage: check_periodic_diagnostics.py RESULT_DIR --dt DT --L "L11 L12 L13 L21 ... L33"
           [--columns 012] [--tol-F 1e-6] [--max-eta-C 1e-10] [--max-eta-F 1e-10]
           [--max-eta-HM X] [--max-eta-S X] [--zero-axes AXES]

Checks, at every output step (every row):
- periodic_macro_F_global.txt: the corners move with the affine velocity Lbar (x - x0) of the
  current geometry, so after steps dt_1 ... dt_n the macroscopic deformation gradient is exactly
  F_bar = prod_k (I + dt_k Lbar), whatever the material. Checked in the columns j whose face pair
  is periodic (--columns, e.g. "01" for x and y), relative to the largest entry of F_bar, to
  --tol-F. DT = "auto" takes each step's dt from the time column (automatic time steps, retries).
- eta_F (same file, the average theorem: reference-volume average of F against F_bar on the tied
  entries) <= --max-eta-F.
- eta_C (periodic_consistency_global.txt, max |C v - g| relative) <= --max-eta-C.
- eta_C_k == 0 for every axis k in --zero-axes (e.g. "2": no constraint row spans z when only
  the x and y pairs are periodic), at every row.
- eta_HM (periodic_hill_mandel_global.txt) <= --max-eta-HM, if given (fully periodic runs, or
  traction-free non-periodic faces: velocity_bcs add their power to the residual).
- eta_S (periodic_multiplier_stress_global.txt) <= --max-eta-S, if given.
Plain Python. Exit status 0 if every check passes.
"""
import argparse
import os
import sys


def read_rows(path, name):
    for root, _dirs, files in os.walk(path):
        if name in files:
            with open(os.path.join(root, name)) as f:
                return [[float(x) for x in line.split()] for line in f
                        if line.strip() and not line.lstrip().startswith("#")]
    sys.exit(f"check_periodic_diagnostics: no {name} under {path}")


def matmul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("--dt", required=True)
    parser.add_argument("--L", required=True)
    parser.add_argument("--columns", default="012")
    parser.add_argument("--tol-F", type=float, default=1.0e-6)
    parser.add_argument("--max-eta-C", type=float, default=1.0e-10)
    parser.add_argument("--max-eta-F", type=float, default=1.0e-10)
    parser.add_argument("--max-eta-HM", type=float)
    parser.add_argument("--max-eta-S", type=float)
    parser.add_argument("--zero-axes", default="")
    args = parser.parse_args()
    L = [float(x) for x in args.L.split()]
    columns = [int(c) for c in args.columns]
    ok = True

    def report(what, worst, limit):
        nonlocal ok
        passed = worst <= limit
        ok = ok and passed
        print(f"{what}: {worst:.3e} (limit {limit:.1e}){'' if passed else '  FAILED'}")

    # Time, Volume, F11 F21 F31 F12 F22 F32 F13 F23 F33 (column by column), eta_F
    macro_F = read_rows(args.results, "periodic_macro_F_global.txt")
    F_bar = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    worst_F = 0.0
    t_previous = 0.0
    for row in macro_F:
        dt = row[0] - t_previous if args.dt == "auto" else float(args.dt)
        t_previous = row[0]
        step = [[(1.0 if i == j else 0.0) + dt * L[3 * i + j] for j in range(3)]
                for i in range(3)]
        F_bar = matmul(step, F_bar)
        scale = max(abs(x) for r in F_bar for x in r)
        for i in range(3):
            for j in columns:
                worst_F = max(worst_F, abs(row[2 + 3 * j + i] - F_bar[i][j]) / scale)
    report(f"largest |F_bar - prod(I + dt L)| / max|F_bar| over {len(macro_F)} steps, "
           f"columns {columns}", worst_F, args.tol_F)
    report("largest eta_F", max(row[11] for row in macro_F), args.max_eta_F)

    # Time, Volume, Max_Cv_minus_g, Max_g, eta_C, eta_C_x, eta_C_y, eta_C_z
    consistency = read_rows(args.results, "periodic_consistency_global.txt")
    report("largest eta_C", max(row[4] for row in consistency), args.max_eta_C)
    for k in (int(c) for c in args.zero_axes):
        # eta_C_x, eta_C_y, eta_C_z are columns 5, 6, 7: exactly 0 without a row spanning axis k
        report(f"largest eta_C_{'xyz'[k]} (no row spans this axis)",
               max(row[5 + k] for row in consistency), 0.0)

    if args.max_eta_HM is not None:
        # Time, Volume, Macro_Power, Internal_Power, HM_Residual, eta_HM
        hill_mandel = read_rows(args.results, "periodic_hill_mandel_global.txt")
        report("largest eta_HM", max(row[5] for row in hill_mandel), args.max_eta_HM)
    if args.max_eta_S is not None:
        # Time, Volume, Sxx, Syy, Szz, Syz, Sxz, Sxy, eta_S
        stress = read_rows(args.results, "periodic_multiplier_stress_global.txt")
        report("largest eta_S", max(row[8] for row in stress), args.max_eta_S)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
