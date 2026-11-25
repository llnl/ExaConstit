#!/usr/bin/env python3
"""
Check the Conduit visualization output of a run against its VisIt output

The run writes both formats ([Visualizations] visit = true, conduit = true) at every step. For
every output folder (region_<N>, global) with VisIt output, and every step VisIt wrote, this
checks that:
- the folder has a Conduit folder <basename>_conduit with the root file <basename>_<cycle>.root,
  which names one data file per MPI rank, has the step's cycle and indexes every VisIt field;
- every rank's data file exists and holds every indexed field;
- each field's values equal those of VisIt's file for the same field, rank and step (same
  numbers, read from two formats).
It also checks that the given folders have a rank with no elements (an empty Conduit domain),
the case MFEM's Conduit writer did not handle before.

Usage:
    check_conduit_output.py <visualizations folder> <basename> <num ranks> [empty folder ...]

Needs h5py and numpy.
"""

import sys
from pathlib import Path

import h5py
import numpy as np

failures = []


def check(ok: bool, message: str) -> None:
    """Record and print one check"""
    print(f"  [{'PASS' if ok else 'FAIL'}] {message}")
    if not ok:
        failures.append(message)


def visit_values(path: Path):
    """
    Values of a VisIt (MFEM) grid function file, and their ordering

    Returns:
        (the numbers after the header's blank line, True if the components of a point are
        stored together (Ordering: 1, byVDIM) or False if each component is stored whole
        (Ordering: 0, byNODES))
    """
    header, body = path.read_text().split("\n\n", 1)
    by_vdim = "Ordering: 1" in header
    return np.array([float(v) for v in body.split()]), by_vdim


def conduit_values(field: h5py.Group, by_vdim: bool) -> np.ndarray:
    """Values of a Conduit Blueprint field, in the ordering of the VisIt file"""
    values = field["values"]
    if isinstance(values, h5py.Dataset):
        return np.asarray(values[()]).ravel() if values.shape else np.array([])
    # One dataset per component (v0, v1, ...): interleaved point by point (byVDIM) or one
    # after the other (byNODES)
    components = [values[f"v{c}"] for c in range(len(values))]
    columns = [np.asarray(c[()]).ravel() if c.shape else np.array([]) for c in components]
    return np.stack(columns, axis=1).ravel() if by_vdim else np.concatenate(columns)


def check_folder(folder: Path, basename: str, num_ranks: int, expect_empty: bool) -> None:
    """Check every step VisIt wrote in one output folder"""
    conduit_dir = folder / f"{basename}_conduit"
    check(conduit_dir.is_dir(), f"{folder.name}: Conduit folder {conduit_dir.name}")
    empty_domains = 0
    for visit_root in sorted(folder.glob(f"{basename}_*.mfem_root")):
        cycle_name = visit_root.name[:-len(".mfem_root")]  # <basename>_<cycle>
        cycle = int(cycle_name.rsplit("_", 1)[1])
        root_file = conduit_dir / f"{cycle_name}.root"
        check(root_file.exists(), f"{folder.name} step {cycle}: Conduit root file")
        if not root_file.exists():
            continue
        visit_dir = folder / cycle_name
        visit_fields = sorted({p.name.rsplit(".", 1)[0] for p in visit_dir.iterdir()
                               if p.name.rsplit(".", 1)[0] != "mesh"})
        with h5py.File(root_file, "r") as root:
            index = root["blueprint_index/mesh"]
            indexed = set(index["fields"].keys())
            num_files = int(root["number_of_files"][()][0])
            root_cycle = int(index["state/cycle"][()][0])
        check(num_files == num_ranks,
              f"{folder.name} step {cycle}: root file names {num_files} data files "
              f"(expected {num_ranks}, one per rank)")
        check(root_cycle == cycle, f"{folder.name} step {cycle}: root file cycle {root_cycle}")
        unindexed = sorted(set(visit_fields) - indexed)
        check(not unindexed, f"{folder.name} step {cycle}: root file indexes the "
                             f"{len(visit_fields)} VisIt fields (missing: {unindexed})")
        mismatched = []
        for rank in range(num_ranks):
            domain_file = conduit_dir / cycle_name / f"domain_{rank:06d}.hdf5"
            if not domain_file.exists():
                mismatched.append(f"missing {domain_file.name}")
                continue
            with h5py.File(domain_file, "r") as domain:
                if domain["fields/element_attribute/values"].shape in ((0,), None):
                    empty_domains += 1
                for name in indexed:
                    if f"fields/{name}" not in domain:
                        mismatched.append(f"{name} missing on rank {rank}")
                for name in visit_fields:
                    theirs, by_vdim = visit_values(visit_dir / f"{name}.{rank:06d}")
                    ours = conduit_values(domain[f"fields/{name}"], by_vdim)
                    if ours.shape != theirs.shape or not np.allclose(ours, theirs, rtol=1e-9,
                                                                     atol=1e-14):
                        mismatched.append(f"{name} on rank {rank}")
        check(not mismatched,
              f"{folder.name} step {cycle}: every rank's fields equal VisIt's "
              f"({'; '.join(mismatched[:3]) if mismatched else f'{len(visit_fields)} fields'})")
    if expect_empty:
        check(empty_domains > 0, f"{folder.name}: a rank writes an empty domain "
                                 f"({empty_domains} empty domain files)")


def main() -> int:
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    viz_dir = Path(sys.argv[1])
    basename = sys.argv[2]
    num_ranks = int(sys.argv[3])
    empty = set(sys.argv[4:])
    # Every folder with VisIt output must also have Conduit output
    folders = sorted({p.parent for p in viz_dir.glob(f"*/{basename}_*.mfem_root")})
    print(f"Conduit output of {viz_dir}: {[f.name for f in folders]}")
    check(bool(folders), f"output folders with VisIt files found in {viz_dir}")
    for folder in folders:
        check_folder(folder, basename, num_ranks, folder.name in empty)
    missing = empty - {f.name for f in folders}
    check(not missing, f"expected folders present ({sorted(missing)} missing)")
    print("PASSED" if not failures else f"FAILED: {len(failures)} check(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
