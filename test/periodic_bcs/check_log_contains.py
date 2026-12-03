#!/usr/bin/env python3
"""Check that a run's simulation log contains a line (periodic BC tests).

Usage: check_log_contains.py RESULT_DIR TEXT

RESULT_DIR is searched (recursively) for *_simulation.log files; exit status 0 if one of them
contains TEXT, 1 otherwise. Plain Python.
"""
import os
import sys


def main():
    result_dir, text = sys.argv[1], sys.argv[2]
    logs = [os.path.join(root, name) for root, _dirs, files in os.walk(result_dir)
            for name in files if name.endswith("_simulation.log")]
    if not logs:
        print(f"FAIL: no *_simulation.log under {result_dir}")
        return 1
    for path in logs:
        with open(path, errors="replace") as f:
            if text in f.read():
                print(f"PASS: '{text}' in {path}")
                return 0
    print(f"FAIL: '{text}' in none of {logs}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
