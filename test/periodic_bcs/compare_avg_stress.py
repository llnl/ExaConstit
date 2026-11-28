#!/usr/bin/env python3
"""Compare two ExaConstit average-stress files (avg_stress_global.txt) of the periodic BC tests.

Usage: compare_avg_stress.py RESULT_DIR_OR_FILE REFERENCE_DIR_OR_FILE [RELATIVE_TOLERANCE]

A directory is searched (recursively) for avg_stress_global.txt. The stress columns (all but time
and volume) must agree to RELATIVE_TOLERANCE (default 1e-6) times the largest stress magnitude of
the reference; time and volume must agree to the same relative tolerance. Exit status 0 on
agreement, 1 otherwise. Plain Python, no NumPy.
"""
import os
import sys


def find_file(path):
    if os.path.isfile(path):
        return path
    for root, _dirs, files in os.walk(path):
        if "avg_stress_global.txt" in files:
            return os.path.join(root, "avg_stress_global.txt")
    sys.exit(f"compare_avg_stress: no avg_stress_global.txt under {path}")


def load(path):
    rows = []
    with open(find_file(path)) as f:
        for line in f:
            if line.strip() and not line.lstrip().startswith("#"):
                rows.append([float(x) for x in line.split()])
    return rows


def main():
    result, reference = load(sys.argv[1]), load(sys.argv[2])
    tol = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0e-6
    if len(result) != len(reference):
        print(f"FAIL: {len(result)} time steps, reference has {len(reference)}")
        return 1
    scale = max(abs(v) for row in reference for v in row[2:])
    worst = 0.0
    for step, (r, ref) in enumerate(zip(result, reference)):
        for col in range(2):
            if abs(r[col] - ref[col]) > tol * abs(ref[col]):
                print(f"FAIL: step {step} column {col}: {r[col]} vs {ref[col]}")
                return 1
        worst = max([worst] + [abs(a - b) / scale for a, b in zip(r[2:], ref[2:])])
    print(f"largest stress difference / largest stress = {worst:.3e} (tolerance {tol:.1e})")
    return 0 if worst <= tol else 1


if __name__ == "__main__":
    sys.exit(main())
