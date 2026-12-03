#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ExaConstit Restart Testing Framework
Runs real ExaConstit jobs and checks that restarted runs match uninterrupted ones exactly

Each test case runs a reference job once, uninterrupted, writing checkpoints along the way.
It then checks two kinds of restart against that reference:

* Chained runs: the job is stopped and restarted from its own checkpoints, one segment at a
  time (each segment extends t_final).
* Restarts from the reference's checkpoints: a continuation reads a past checkpoint of the
  reference with `[Restart] read_directory` and runs to the end, writing its own checkpoints
  elsewhere. Any number of past checkpoints can be checked this way without rerunning the
  reference.

Every checkpoint a restarted job writes is compared with the reference checkpoint of the same
cycle (scripts/restart/compare_restart_checkpoints.cpp), and the volume-average outputs are
compared row by row. Both comparisons are bitwise unless --rtol is given.

A bitwise match alone cannot tell a real restart from a run that ignored the checkpoint and
recomputed from step 0 (the runs are deterministic), so two more checks guard against that:

* Each restarted job's log must report restarting from the expected checkpoint, and the job
  must run exactly the remaining steps, starting at the step after the checkpoint.
* Negative control (needs h5py; skipped with a warning otherwise): the state variables in a
  copy of a reference checkpoint are perturbed, a continuation restarts from it, and its final
  checkpoint and outputs must DIFFER from the reference. This proves the restored state is what
  the continuation uses, and that the comparisons detect a difference.

Cases:
  cyclic       Fully reversed strain cycles along z (0 -> +amp -> -amp -> 0) at a fixed dt.
               Chains stop every cycle and every 2 cycles. Cycle ends fall inside a boundary
               condition segment, so the boundary-condition replay on restart is exercised.
  monotonic    Long tension along z at a fixed dt. A chain stops halfway; the reference is also
               restarted from its halfway checkpoint; the negative control runs here.
  empty_ranks  Short tension run on a 2-element mesh, so with more than 2 ranks every rank but
               two owns no elements. Covers checkpointing and restarting with empty ranks.
  periodic     Periodic BCs (condensed formulation unless --periodic-formulation says
               otherwise) on a 6^3 mesh, fully periodic and then periodic in x and y only.
               Covers the constraint multipliers in the checkpoint and their restoration on
               the rows of the restart step's BC segment.
  periodic_retry
               Periodic BCs with custom time steps whose long BC change step fails and is
               finished in sub-steps; restarts from before it and right after its sub-steps
               (not run by default).
  periodic_refusals
               Restarts that must abort with a clear message: periodic BCs from a checkpoint
               without them, no periodic BCs from a periodic checkpoint, and a changed
               [[BCs.periodic_bcs]] entry (not run by default).
  outputs      Short tension run with ParaView and VisIt output, and Conduit output with
               --conduit (not run by default; a short ctest of its own): checkpoints are written
               inside the run's output folder, and a restart (also from an earlier checkpoint)
               keeps the visualization files written before it, ending with exactly the files of
               an uninterrupted run.

Defaults: 16^3 = 4096 hex elements, 8 MPI ranks, 4 cycles of +/-1% strain (160 steps), 10%
monotonic strain (100 steps), a 20-step empty-rank run and a 12-step periodic run. Run with
--help for the options (mesh size, rank count, checkpoint interval and retention, which reference
checkpoints to restart from).
"""

import argparse
import random
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

# The top face is pulled in z at this velocity and every run uses this fixed time step, giving
# 1e-3 strain per step on the unit cube.
TOP_VELOCITY = 0.01
DT = 0.1


class Failure(Exception):
    """Raised when a run fails outright, which stops the whole test"""


@dataclass
class MeshSpec:
    """Auto-generated mesh used by a test case"""
    nxyz: Tuple[int, int, int]
    grain_file: str
    periodic: bool = False

    @property
    def num_elements(self) -> int:
        return self.nxyz[0] * self.nxyz[1] * self.nxyz[2]


# ============================================================================
# INPUT FILES
# ============================================================================

def find_data_dir(explicit: Optional[str]) -> Path:
    """
    Find the directory holding the Voce material input files

    Args:
        explicit: Directory given on the command line, or None to search next to this script

    Returns:
        Directory containing props_cp_voce.txt
    """
    candidates = [Path(explicit)] if explicit else [SCRIPT_DIR, SCRIPT_DIR / "data"]
    for candidate in candidates:
        if (candidate / "props_cp_voce.txt").exists():
            return candidate
    raise Failure(f"cannot find props_cp_voce.txt in {[str(c) for c in candidates]}")


def prepare_inputs(workdir: Path, data_dir: Path, meshes: List[MeshSpec], num_grains: int,
                   seed: int) -> None:
    """
    Copy the material inputs into the work directory and write one grain file per mesh

    Args:
        workdir: Work directory (created if needed)
        data_dir: Directory with the Voce material input files
        meshes: Meshes whose grain files to write
        num_grains: Number of grains (orientations) to draw from
        seed: Seed for the element-to-grain assignment, so every run gets the same grains
    """
    workdir.mkdir(parents=True, exist_ok=True)
    for name in ("props_cp_voce.txt", "state_cp_voce.txt", "voce_quats.ori"):
        shutil.copy(data_dir / name, workdir / name)
    for mesh in meshes:
        rng = random.Random(seed)
        with open(workdir / mesh.grain_file, "w") as f:
            for _ in range(mesh.num_elements):
                f.write(f"{rng.randint(1, num_grains)}\n")


def bc_block(update_steps: List[int], top_velocities: List[float]) -> str:
    """
    Build the [BCs] table for a run whose top-face velocity changes at given steps

    The bottom face is fixed in z, the x = 0 and y = 0 faces are symmetry planes, and the top
    face moves in z with the given velocity. The legacy changing-BC format is used because it
    expresses a per-step velocity schedule directly.

    Args:
        update_steps: Steps at which a new velocity takes effect (must start with 1)
        top_velocities: Top-face z velocity for each update step

    Returns:
        TOML text of the [BCs] table
    """
    ids = ", ".join(["[1, 2, 3, 4]"] * len(update_steps))
    comps = ", ".join(["[3, 1, 2, 3]"] * len(update_steps))
    vals = ",\n                      ".join(
        "[" + ", ".join(["0.0"] * 11 + [repr(v)]) + "]" for v in top_velocities)
    return f"""[BCs]
    changing_ess_bcs = true
    update_steps = {list(update_steps)}
    essential_ids = [{ids}]
    essential_comps = [{comps}]
    essential_vals = [{vals}]
"""


def periodic_bc_block(change_step: int) -> str:
    """
    Build the [BCs] table of the periodic case

    Fully periodic up to change_step - 1, with a macroscopic velocity gradient that mixes
    tension along z, lateral contraction and xz shear; from change_step on, periodic in x and y
    only, so the z faces become traction free and the constraint loses its z-face rows (the
    multipliers of the remaining rows carry over). The velocity_gradient_bcs entries only supply
    Lbar and the origin: the boundary conditions are purely periodic.

    Args:
        change_step: Step at which the second entry takes effect (> 1)

    Returns:
        TOML text of the [BCs] table
    """
    rate = TOP_VELOCITY
    lbar_1 = [[-0.5 * rate, 0.0, 0.3 * rate], [0.0, -0.5 * rate, 0.0], [0.0, 0.0, rate]]
    lbar_2 = [[-0.5 * rate, 0.2 * rate, 0.0], [0.0, -0.5 * rate, 0.0], [0.0, 0.0, rate]]

    def matrix(lbar: List[List[float]]) -> str:
        return ("[" + ",\n                             ".join(
            "[" + ", ".join(repr(v) for v in row) + "]" for row in lbar) + "]")

    return f"""[BCs]
    [BCs.time_info]
        cycle_dependent = true
        cycles = [1, {change_step}]
    [[BCs.periodic_bcs]]
        essential_ids = [1, 2, 3, 4, 5, 6]
        essential_comps = 7
    [[BCs.periodic_bcs]]
        essential_ids = [2, 3, 5, 6]
        essential_comps = 7
    [[BCs.velocity_gradient_bcs]]
        velocity_gradient = {matrix(lbar_1)}
        origin = [0.0, 0.0, 0.0]
    [[BCs.velocity_gradient_bcs]]
        velocity_gradient = {matrix(lbar_2)}
        origin = [0.0, 0.0, 0.0]
"""


def restart_block(restart: Dict[str, object]) -> str:
    """
    Build the [Restart] table

    Args:
        restart: [Restart] keys and values (bool, int, float or string)

    Returns:
        TOML text of the [Restart] table
    """
    lines = ["[Restart]"]
    for key, value in restart.items():
        if isinstance(value, bool):
            lines.append(f"    {key} = {'true' if value else 'false'}")
        elif isinstance(value, (int, float)):
            lines.append(f"    {key} = {value}")
        else:
            lines.append(f'    {key} = "{value}"')
    return "\n".join(lines) + "\n"


def write_toml(path: Path, basename: str, mesh: MeshSpec, num_grains: int, bcs: str,
               t_final: float, restart: Dict[str, object], rtmodel: str = "CPU",
               assembly: str = "FULL", visualize: bool = False, conduit: bool = False,
               krylov_solver: str = "CG", preconditioner: Optional[str] = None,
               periodic_formulation: Optional[str] = None, nl_solver: Optional[str] = None,
               periodic_warm_start: bool = False, newton_iter: int = 25,
               custom_dt_file: Optional[str] = None,
               custom_nsteps: int = 0) -> None:
    """
    Write the options file for one run

    Every run uses the same material (Voce FCC crystal plasticity through ExaCMech), solver
    settings and volume-average outputs; only the mesh, boundary conditions, final time and
    restart settings differ between runs.

    Args:
        path: Options file to write
        basename: Output basename; runs sharing it append to the same output files
        mesh: Mesh of the test case
        num_grains: Number of grains in the orientation file
        bcs: [BCs] table from bc_block()
        t_final: Final simulation time of this run
        restart: [Restart] keys and values
        rtmodel: [Solvers] rtmodel (CPU, OPENMP or GPU)
        assembly: [Solvers] assembly (FULL, PA or EA)
        visualize: Write ParaView and VisIt files at every step
        conduit: With visualize, also write Conduit (Mesh Blueprint, HDF5) files
        krylov_solver: [Solvers.Krylov] solver
        preconditioner: [Solvers.Krylov] preconditioner (None: the default)
        periodic_formulation: [Solvers.Krylov] periodic_formulation (None: the default)
        nl_solver: [Solvers.NR] nl_solver (None: the default)
        periodic_warm_start: [Solvers.NR] periodic_warm_start = true (False: the default)
        newton_iter: [Solvers.NR] iter
        custom_dt_file: If given, [Time.Custom] steps read from this file (t_final unused)
        custom_nsteps: Number of steps of custom_dt_file
    """
    viz = "true" if visualize else "false"
    periodicity = "    periodicity = true\n" if mesh.periodic else ""
    viz_conduit = "true" if visualize and conduit else "false"
    krylov_extra = ""
    if preconditioner:
        krylov_extra += f'\n        preconditioner = "{preconditioner}"'
    if periodic_formulation:
        krylov_extra += f'\n        periodic_formulation = "{periodic_formulation}"'
    nr_extra = f'\n        nl_solver = "{nl_solver}"' if nl_solver else ""
    if periodic_warm_start:
        nr_extra += "\n        periodic_warm_start = true"
    if custom_dt_file:
        time_block = (f"[Time]\n    [Time.Custom]\n        nsteps = {custom_nsteps}\n"
                      f'        floc = "{custom_dt_file}"')
    else:
        time_block = f"[Time]\n    [Time.Fixed]\n        dt = {DT}\n        t_final = {t_final!r}"
    path.write_text(f"""Version = "0.10.0"
basename = "{basename}"
grain_file = "{mesh.grain_file}"

[[Materials]]
    material_name = "voce_fcc"
    mech_type = "exacmech"
    temperature = 298.0
    [Materials.Properties]
        floc = "props_cp_voce.txt"
        num_props = 17
    [Materials.State_Vars]
        floc = "state_cp_voce.txt"
        num_vars = 24
    [Materials.Grain]
        ori_state_var_loc = 9
        ori_stride = 4
        ori_type = "quat"
        num_grains = {num_grains}
        orientation_file = "voce_quats.ori"
    [Materials.Model]
        crystal_plasticity = true
        [Materials.Model.ExaCMech]
            shortcut = "evptn_FCC_A"

{bcs}
{time_block}

[Visualizations]
    steps = 1
    visit = {viz}
    conduit = {viz_conduit}
    paraview = {viz}

[PostProcessing]
    [PostProcessing.volume_averages]
        enabled = true
        stress = true
        def_grad = true
        euler_strain = true
        plastic_work = true
        output_frequency = 1
        output_directory = "./results"

[Solvers]
    assembly = "{assembly}"
    rtmodel = "{rtmodel}"
    [Solvers.NR]
        iter = {newton_iter}
        rel_tol = 5e-5
        abs_tol = 5e-10{nr_extra}
    [Solvers.Krylov]
        iter = 1000
        rel_tol = 1e-7
        abs_tol = 1e-27
        solver = "{krylov_solver}"{krylov_extra}

[Mesh]
    type = "auto"
    ref_ser = 0
    ref_par = 0
    p_refinement = 1
{periodicity}    [Mesh.Auto]
        mxyz = [1.0, 1.0, 1.0]
        nxyz = [{mesh.nxyz[0]}, {mesh.nxyz[1]}, {mesh.nxyz[2]}]

{restart_block(restart)}""")


def time_of(steps: int) -> float:
    """
    Simulation time after a number of fixed steps

    Args:
        steps: Number of completed steps

    Returns:
        steps * DT, rounded so it prints and compares cleanly
    """
    return round(steps * DT, 10)


def checkpoint_root(name: str) -> str:
    """
    Where a run writes its checkpoints, relative to the work directory

    Every run here has basename name and [Restart] directory = "ckpt_<name>", which ExaConstit
    places inside the run's output folder, results/<basename>.

    Args:
        name: Run name (its basename)

    Returns:
        results/<name>/ckpt_<name>
    """
    return f"results/{name}/ckpt_{name}"


# ============================================================================
# RUNNING AND COMPARING
# ============================================================================

class Harness:
    """Runs ExaConstit jobs and records the outcome of every check"""

    def __init__(self, args: argparse.Namespace, workdir: Path):
        """
        Args:
            args: Parsed command-line options
            workdir: Work directory holding the inputs, checkpoints, outputs and logs
        """
        self.args = args
        self.workdir = workdir
        self.logdir = workdir / "logs"
        self.logdir.mkdir(exist_ok=True)
        self.failures: List[str] = []
        self.checks = 0

    def check(self, ok: bool, message: str) -> None:
        """
        Record and print the outcome of one check

        Args:
            ok: Whether the check passed
            message: Description of what was checked and what was found
        """
        self.checks += 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {message}", flush=True)
        if not ok:
            self.failures.append(message)

    def toml_options(self, mesh: MeshSpec, **overrides) -> Dict[str, object]:
        """
        Solver options of a run: the device and assembly of every run, plus the periodic
        solver choices (--periodic-*) for a periodic mesh

        Args:
            mesh: Mesh of the run
            overrides: write_toml() keywords that replace these

        Returns:
            Keyword arguments for write_toml()
        """
        options: Dict[str, object] = {"rtmodel": self.args.rtmodel,
                                      "assembly": self.args.assembly}
        if mesh.periodic:
            options.update(krylov_solver=self.args.periodic_krylov_solver,
                           preconditioner=self.args.periodic_preconditioner,
                           periodic_formulation=self.args.periodic_formulation,
                           nl_solver=self.args.periodic_nl_solver,
                           periodic_warm_start=self.args.periodic_warm_start)
        options.update(overrides)
        return options

    def run(self, name: str, toml_path: Path, expect_failure: Optional[str] = None) -> None:
        """
        Run ExaConstit on an options file, logging its output

        With --np 1 the binary is run directly (no MPI launcher) unless --always-mpiexec is
        given, which allows single-rank runs where the launcher cannot be used.

        Args:
            name: Run name, used for the log file
            toml_path: Options file in the work directory
            expect_failure: If given, the run must fail (non-zero exit) with a log matching this
                regular expression; recorded as a check instead of raising

        Raises:
            Failure: If the run exits with a non-zero status (without expect_failure)
        """
        if self.args.np == 1 and not self.args.always_mpiexec:
            cmd = [str(self.args.exe), "-opt", toml_path.name]
        else:
            cmd = self.args.mpiexec.split() + ["-np", str(self.args.np), str(self.args.exe),
                                               "-opt", toml_path.name]
        log = self.logdir / f"{name}.log"
        start = time.time()
        with open(log, "w") as f:
            result = subprocess.run(cmd, cwd=self.workdir, stdout=f, stderr=subprocess.STDOUT)
        elapsed = time.time() - start
        print(f"  ran {name} in {elapsed:.1f} s (log: {log.relative_to(self.workdir.parent)})",
              flush=True)
        if expect_failure is not None:
            found = re.search(expect_failure, log.read_text()) is not None
            self.check(result.returncode != 0 and found,
                       f"{name}: refused (exit code {result.returncode}) with the message "
                       f"'{expect_failure}': {'found' if found else 'NOT found'}")
            return
        if result.returncode != 0:
            tail = log.read_text().splitlines()[-30:]
            raise Failure(f"run {name} failed with exit code {result.returncode}:\n    " +
                          "\n    ".join(tail))

    def verify_restart_log(self, name: str, read_dir: str, cycle: int, end_step: int,
                           driver_steps: Optional[List[int]] = None) -> None:
        """
        Check from a run's log that it really restarted, from the expected checkpoint

        The run must report restarting from read_dir/cycle_<cycle> and restoring the state, and
        it must run exactly steps cycle+1 .. end_step. A run that ignored the checkpoint and
        started from step 0 would otherwise go unnoticed, since it produces the same results.

        Args:
            name: Run name (its log is checked)
            read_dir: Checkpoint directory the run should have read, relative to the work
                directory (a full path in the log ending in it also matches)
            cycle: Cycle of the checkpoint it should have restarted from
            end_step: Last step it should have run
            driver_steps: The driver steps it should have run, if not cycle + 1 .. end_step
                (sub-steps of a retried step add driver steps)
        """
        text = (self.logdir / f"{name}.log").read_text()
        # The log prints the directory as ExaConstit resolved it: as given for read_directory,
        # the full path for a directory inside the output folder
        expected = re.compile(r"Restarting from checkpoint (\S*/)?" + re.escape(read_dir) +
                              rf"/cycle_{cycle:010d} \(cycle {cycle},")
        restarted = bool(expected.search(text)) and "Restored checkpoint state" in text
        steps = [int(line.split(":")[1]) for line in text.splitlines()
                 if line.startswith("Simulation cycle:")]
        expected_steps = driver_steps or list(range(cycle + 1, end_step + 1))
        ran_remaining = steps == expected_steps
        detail = (f"steps {steps[0]}..{steps[-1]}" if steps else "no steps") + \
            f" (expected {expected_steps[0]}..{expected_steps[-1]})"
        self.check(restarted and ran_remaining,
                   f"{name}: restarted from {read_dir}/cycle_{cycle:010d} and ran only the "
                   f"remaining steps: {'yes' if restarted else 'NO restart message'}, {detail}")

    def checkpoint(self, ckpt_root: str, cycle: int) -> Path:
        """
        Path of a checkpoint directory

        Args:
            ckpt_root: Checkpoint root directory, relative to the work directory
            cycle: Completed cycles of the checkpoint

        Returns:
            Path of the cycle_<cycle> directory
        """
        return self.workdir / ckpt_root / f"cycle_{cycle:010d}"

    def compare_checkpoints(self, label: str, ckpt_a: Path, ckpt_b: Path,
                            expect_differ: bool = False) -> None:
        """
        Compare two checkpoints with compare_restart_checkpoints

        Args:
            label: Description used in the check message
            ckpt_a: First checkpoint directory (normally the reference)
            ckpt_b: Second checkpoint directory
            expect_differ: If True, the check passes only if the checkpoints differ
        """
        for ckpt in (ckpt_a, ckpt_b):
            if not (ckpt / "commit.json").exists():
                self.check(False, f"{label}: committed checkpoint "
                                  f"{ckpt.relative_to(self.workdir)} exists")
                return
        cmd = [str(self.args.compare_tool), str(ckpt_a), str(ckpt_b)]
        if self.args.rtol > 0:
            cmd += ["--rtol", repr(self.args.rtol)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        summary = (result.stdout.strip().splitlines() or ["(no output)"])[-1]
        if expect_differ:
            self.check(result.returncode == 1, f"{label}: must differ: {summary}")
            return
        self.check(result.returncode == 0, f"{label}: {summary}")
        if result.returncode != 0:
            for line in result.stdout.strip().splitlines()[:15]:
                print(f"      {line}")

    def compare_outputs(self, label: str, ref_basename: str, other_basename: str,
                        after_time: Optional[float] = None, expect_differ: bool = False) -> None:
        """
        Compare every volume-average output file of two runs

        The time columns must match exactly, and the values bitwise (or within --rtol).

        Args:
            label: Description used in the check message
            ref_basename: Basename of the reference run
            other_basename: Basename of the run to compare
            after_time: If given, reference rows with time <= after_time are skipped (for runs
                that restarted at that time and so only wrote the later rows)
            expect_differ: If True, the check passes only if the outputs differ
        """
        ref_dir = self.workdir / "results" / ref_basename
        other_dir = self.workdir / "results" / other_basename
        ref_files = sorted(p.name for p in ref_dir.glob("avg_*.txt"))
        if not ref_files:
            self.check(False, f"{label}: reference outputs exist in {ref_dir}")
            return
        worst = 0.0
        problems = []
        for name in ref_files:
            other = other_dir / name
            if not other.exists():
                problems.append(f"{name} missing")
                continue
            a = np.atleast_2d(np.loadtxt(ref_dir / name, comments="#"))
            b = np.atleast_2d(np.loadtxt(other, comments="#"))
            if after_time is not None:
                a = a[a[:, 0] > after_time + 1e-9]
            if a.shape != b.shape:
                problems.append(f"{name}: {b.shape[0]} rows vs {a.shape[0]} expected")
                continue
            if not np.array_equal(a[:, 0], b[:, 0]):
                problems.append(f"{name}: time columns differ")
                continue
            scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-300)
            rel = np.max(np.abs(a - b) / scale)
            worst = max(worst, rel)
            if (self.args.rtol == 0 and not np.array_equal(a, b)) or rel > self.args.rtol:
                problems.append(f"{name}: max rel diff {rel:.3e}")
        detail = "; ".join(problems) if problems else \
            f"{len(ref_files)} files, max rel diff {worst:.3e}"
        if expect_differ:
            self.check(bool(problems), f"{label}: outputs must differ from reference ({detail})")
            return
        self.check(not problems, f"{label}: outputs vs reference ({detail})")


    def visualization_files(self, basename: str) -> Dict[str, bytes]:
        """
        Every visualization file of a run, by path with the basename replaced by "BASENAME"

        Args:
            basename: Basename of the run

        Returns:
            {relative path: contents}, with the basename also replaced in the contents (VisIt
            and Conduit root files name their data files). HDF5 files (Conduit output) hold
            the time they were written, so their contents are given by hdf5_contents().
        """
        root = self.workdir / "results" / basename / "visualizations"
        files = {}
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rel = str(path.relative_to(root)).replace(basename, "BASENAME")
                if path.suffix in (".root", ".hdf5"):
                    files[rel] = hdf5_contents(path).replace(basename.encode(), b"BASENAME")
                else:
                    files[rel] = path.read_bytes().replace(basename.encode(), b"BASENAME")
        return files

    def compare_visualizations(self, label: str, ref_basename: str, other_basename: str) -> None:
        """
        Check that a run has exactly the visualization files of the reference, byte for byte

        Args:
            label: Description used in the check message
            ref_basename: Basename of the reference run
            other_basename: Basename of the run to compare
        """
        ref = self.visualization_files(ref_basename)
        other = self.visualization_files(other_basename)
        missing = sorted(set(ref) - set(other))
        extra = sorted(set(other) - set(ref))
        differ = sorted(k for k in set(ref) & set(other) if ref[k] != other[k])
        problems = [f"{len(v)} {what} (e.g. {v[0]})" for v, what in
                    ((missing, "missing"), (extra, "extra"), (differ, "differ")) if v]
        self.check(bool(ref) and not problems,
                   f"{label}: visualization files vs reference ("
                   f"{'; '.join(problems) if problems else f'{len(ref)} files identical'})")

    def paraview_times(self, basename: str) -> Dict[str, List[float]]:
        """
        Times listed in each ParaView collection (.pvd) of a run

        Args:
            basename: Basename of the run

        Returns:
            {collection file relative to the visualizations folder: times in file order}
        """
        root = self.workdir / "results" / basename / "visualizations"
        return {str(pvd.relative_to(root)): [float(t) for t in
                                              re.findall(r'timestep="([^"]+)"', pvd.read_text())]
                for pvd in sorted(root.rglob("*.pvd"))}


def hdf5_contents(path: Path) -> bytes:
    """
    Contents of an HDF5 file without the file layout and the times HDF5 stores

    HDF5 records when each object was written, so two runs writing the same data give
    different files. This lists every group, dataset and attribute in name order, with each
    dataset's type, shape and raw values, so equal data gives equal bytes.

    Args:
        path: HDF5 file (needs h5py)

    Returns:
        The listing, as bytes
    """
    import h5py

    lines = []

    def add(name: str, obj) -> None:
        for key in sorted(obj.attrs):
            lines.append(f"{name}@{key}={obj.attrs[key]!r}".encode())
        if not isinstance(obj, h5py.Dataset):
            lines.append(f"{name}/".encode())
        elif obj.shape is None:
            # Empty dataset (no values)
            lines.append(f"{name}:{obj.dtype}:empty".encode())
        elif obj.dtype.kind == "S" and obj.dtype.itemsize == 1:
            # Conduit stores a string as an array of characters ending in a NUL; its shape
            # depends on the string, so the string itself is listed
            lines.append(f"{name}:string=".encode() + obj[()].tobytes().rstrip(b"\0"))
        else:
            lines.append(f"{name}:{obj.dtype}:{obj.shape}=".encode() + obj[()].tobytes())

    with h5py.File(path, "r") as f:
        add("", f)
        f.visititems(add)
    return b"\n".join(lines)


# ============================================================================
# TEST CASE BUILDING BLOCKS
# ============================================================================

def parse_cycles(spec: Optional[str], available: List[int], default: List[int]) -> List[int]:
    """
    Interpret a --*-restart-from option

    Args:
        spec: "all", "none", a comma-separated list of cycles, or None for the default
        available: Reference checkpoint cycles that can be restarted from
        default: Cycles to use when spec is None

    Returns:
        Cycles to restart from
    """
    if spec == "all":
        return list(available)
    if spec == "none":
        return []
    if spec is None:
        return default
    return [int(s) for s in spec.split(",") if s]


def run_reference(h: Harness, name: str, mesh: MeshSpec, bcs: str, total_steps: int,
                  interval: int, options: Optional[Dict[str, object]] = None) -> List[int]:
    """
    Run a case's uninterrupted reference job, writing checkpoints along the way

    Args:
        h: Test harness
        name: Reference run name (also its basename and checkpoint directory suffix)
        mesh: Mesh of the case
        bcs: [BCs] table
        total_steps: Number of steps to run
        interval: Checkpoint interval in steps
        options: write_toml() keywords that replace the defaults (h.toml_options())

    Returns:
        Cycles of the complete checkpoints the reference kept
    """
    write_toml(h.workdir / f"{name}.toml", name, mesh, h.args.num_grains, bcs,
               time_of(total_steps),
               {"write": True, "interval": interval, "write_final": True,
                "keep_last": h.args.keep_last, "directory": f"ckpt_{name}"},
               **h.toml_options(mesh, **(options or {})))
    h.run(name, h.workdir / f"{name}.toml")
    ref_cycles = sorted(int(p.name.split("_")[1])
                        for p in (h.workdir / checkpoint_root(name)).glob("cycle_*")
                        if (p / "commit.json").exists())
    print(f"  reference checkpoints kept: {ref_cycles}")
    return ref_cycles


def run_chain(h: Harness, ref: str, ref_cycles: List[int], name: str, mesh: MeshSpec, bcs: str,
              stops: List[int]) -> None:
    """
    Run a job in segments, each restarting from the previous one, and compare with the reference

    Segment 1 starts fresh; every later segment restarts from the newest checkpoint in the
    chain's own checkpoint directory and extends t_final to its stop. Every segment writes a
    final checkpoint. All segments share one basename, so their volume-average outputs append
    into the same files, which are then compared with the reference's in full.

    Args:
        h: Test harness
        ref: Reference run name
        ref_cycles: Cycles of the reference's checkpoints
        name: Chain name (its basename and checkpoint directory suffix)
        mesh: Mesh of the case
        bcs: [BCs] table
        stops: Step at which each segment stops, increasing; the last is the end of the run
    """
    for i, stop in enumerate(stops):
        segment = f"{name}_seg{i + 1}"
        restart = {"write": True, "interval": 0, "write_final": True, "keep_last": 0,
                   "directory": f"ckpt_{name}"}
        if i > 0:
            restart["read"] = True
        write_toml(h.workdir / f"{segment}.toml", name, mesh, h.args.num_grains, bcs,
                   time_of(stop), restart, **h.toml_options(mesh))
        h.run(segment, h.workdir / f"{segment}.toml")
        if i > 0:
            h.verify_restart_log(segment, checkpoint_root(name), stops[i - 1], stop)
    for stop in stops:
        if stop in ref_cycles:
            h.compare_checkpoints(f"{name} cycle {stop}",
                                  h.checkpoint(checkpoint_root(ref), stop),
                                  h.checkpoint(checkpoint_root(name), stop))
    h.compare_outputs(name, ref, name)


def run_from_reference(h: Harness, ref: str, ref_cycles: List[int], from_cycles: List[int],
                       mesh: MeshSpec, bcs: str, total_steps: int,
                       options: Optional[Dict[str, object]] = None,
                       time_at: Optional[Callable[[int], float]] = None,
                       driver_steps: Optional[Callable[[int], List[int]]] = None) -> None:
    """
    Restart from past reference checkpoints and compare each continuation with the reference

    Each continuation reads the reference's checkpoint through [Restart] read_directory and
    writes its own checkpoints to a separate directory, so the reference's checkpoints are never
    touched. Its final checkpoint is compared with the reference's final one, and its outputs
    with the reference rows after the restart time.

    Args:
        h: Test harness
        ref: Reference run name
        ref_cycles: Cycles of the reference's checkpoints
        from_cycles: Cycles to restart from
        mesh: Mesh of the case
        bcs: [BCs] table
        total_steps: Last step of the run
        options: write_toml() keywords that replace the defaults (h.toml_options())
        time_at: Simulation time after a number of completed steps (default time_of())
        driver_steps: The driver steps a run restarted from a given cycle must run (default:
            cycle + 1 .. total_steps, which holds without sub-steps)
    """
    time_at = time_at or time_of
    for cycle in from_cycles:
        if cycle not in ref_cycles:
            h.check(False, f"{ref}: requested restart cycle {cycle} is among the kept "
                           f"checkpoints {ref_cycles}")
            continue
        name = f"{ref}_from{cycle}"
        write_toml(h.workdir / f"{name}.toml", name, mesh, h.args.num_grains, bcs,
                   time_of(total_steps),
                   {"write": True, "interval": 0, "write_final": True, "keep_last": 0,
                    "read": True, "read_cycle": cycle, "read_directory": checkpoint_root(ref),
                    "directory": f"ckpt_{name}"},
                   **h.toml_options(mesh, **(options or {})))
        h.run(name, h.workdir / f"{name}.toml")
        h.verify_restart_log(name, checkpoint_root(ref), cycle, total_steps,
                             driver_steps(cycle) if driver_steps else None)
        h.compare_checkpoints(f"{name} final cycle {total_steps}",
                              h.checkpoint(checkpoint_root(ref), total_steps),
                              h.checkpoint(checkpoint_root(name), total_steps))
        h.compare_outputs(name, ref, name, after_time=time_at(cycle))


def run_negative_control(h: Harness, ref: str, ref_cycles: List[int], mesh: MeshSpec, bcs: str,
                         total_steps: int, target: str = "state_variables",
                         cycle: Optional[int] = None) -> None:
    """
    Restart from a perturbed copy of a reference checkpoint; the result must differ

    A reference checkpoint is copied and part of its state on one rank is scaled by
    (1 + 1e-12): every beginning-of-step state variable on rank 0 (target "state_variables";
    the end-of-step partners are stored as copies of those values, so they are perturbed
    consistently), or the periodic BC multipliers (target "periodic_multipliers", an owned
    solver vector) on the first rank that has any. A continuation then restarts from the copy,
    and its final checkpoint and outputs must differ from the reference. This shows that
    the restored state is what the continuation actually uses, and that the comparisons pick up
    even a tiny difference. Skipped with a warning if h5py is not available.

    Args:
        h: Test harness
        ref: Reference run name
        ref_cycles: Cycles of the reference's checkpoints
        mesh: Mesh of the case
        bcs: [BCs] table
        total_steps: Last step of the run
        target: What to perturb: "state_variables" or "periodic_multipliers"
        cycle: Checkpoint to copy (default: the latest one before the end)
    """
    try:
        import h5py
    except ImportError:
        print("  WARNING: h5py is not available; skipping the negative control")
        return
    candidates = [c for c in ref_cycles if c < total_steps]
    if not candidates:
        return
    if cycle is None:
        cycle = candidates[-1]  # the latest one keeps this extra run short
    name = f"{ref}_perturbed{cycle}"
    source = h.workdir / f"ckpt_{name}_src"
    shutil.copytree(h.checkpoint(checkpoint_root(ref), cycle), source / f"cycle_{cycle:010d}")
    copy = source / f"cycle_{cycle:010d}"
    rank_files = sorted(copy.glob("rank_*.hdf5"))
    if target == "periodic_multipliers":
        # Owned view: its data lives in the Sidre buffer the view points at. A rank without
        # constraint rows has a zero-length view without a buffer, so take the first rank that
        # has values.
        view = "sidre/groups/solver_vectors/groups/periodic_multipliers/views/values"
        for rank_file in rank_files:
            with h5py.File(rank_file, "r") as f:
                if view + "/buffer_id" in f:
                    break
        else:
            h.check(False, f"{name}: found periodic multipliers to perturb on some rank")
            return
    else:
        rank_file = rank_files[0]
    with h5py.File(rank_file, "r+") as f:
        if target == "periodic_multipliers":
            paths = [f"sidre/buffers/buffer_id_{int(f[view + '/buffer_id'][0])}/data"]
            labels = ["periodic_multipliers"]
        else:
            paths = [f"sidre/external/qfuncs/{g}/values" for g in f["sidre/external/qfuncs"]
                     if g.startswith("state_var_beg")]
            labels = [p.split("/")[3] for p in paths]
        if not paths:
            h.check(False, f"{name}: found {target} arrays to perturb on {rank_file.name}")
            return
        for path in paths:
            f[path][...] = f[path][...] * (1.0 + 1e-12)
    print(f"  negative control: perturbed {', '.join(labels)} by 1e-12 (relative) in "
          f"{rank_file.name} of a copy of {ref} cycle {cycle}")
    write_toml(h.workdir / f"{name}.toml", name, mesh, h.args.num_grains, bcs,
               time_of(total_steps),
               {"write": True, "interval": 0, "write_final": True, "keep_last": 0,
                "read": True, "read_cycle": cycle, "read_directory": source.name,
                "directory": f"ckpt_{name}"},
               **h.toml_options(mesh))
    h.run(name, h.workdir / f"{name}.toml")
    h.verify_restart_log(name, source.name, cycle, total_steps)
    h.compare_checkpoints(f"{name} (negative control) final cycle {total_steps}",
                          h.checkpoint(checkpoint_root(ref), total_steps),
                          h.checkpoint(checkpoint_root(name), total_steps), expect_differ=True)
    h.compare_outputs(f"{name} (negative control)", ref, name, after_time=time_of(cycle),
                      expect_differ=True)


# ============================================================================
# TEST CASES
# ============================================================================

def run_cyclic(h: Harness, mesh: MeshSpec) -> None:
    """
    Cyclic case: fully reversed strain cycles, chained every 1 and 2 cycles

    Each cycle goes 0 -> +amp -> -amp -> 0 in z, with the top-face velocity reversing at the
    peaks, so a cycle takes 4 * steps_per_quarter steps. The boundary-condition update steps
    fall at the peaks, while the checkpoints fall at cycle ends, in the middle of a segment, so
    restarting exercises the boundary-condition replay.

    Args:
        h: Test harness
        mesh: Mesh of the case
    """
    args = h.args
    quarter = args.steps_per_quarter
    steps_per_cycle = 4 * quarter
    total_steps = args.cycles * steps_per_cycle
    # +v for the first quarter, then alternating -v / +v for half a cycle each.
    update_steps = [1]
    velocities = [TOP_VELOCITY]
    step = 1 + quarter
    sign = -1.0
    while step <= total_steps:
        update_steps.append(step)
        velocities.append(sign * TOP_VELOCITY)
        step += 2 * quarter
        sign = -sign
    bcs = bc_block(update_steps, velocities)
    amplitude = quarter * TOP_VELOCITY * DT
    interval = args.cyclic_checkpoint_interval or steps_per_cycle
    print(f"\n== cyclic: {args.cycles} cycles of +/-{amplitude * 100:g}% strain, {total_steps} "
          f"steps, BC updates at {update_steps}, reference checkpoints every {interval} steps")

    ref = "cyclic_ref"
    ref_cycles = run_reference(h, ref, mesh, bcs, total_steps, interval)

    for stride in args.cyclic_chain_strides:
        stops = list(range(stride * steps_per_cycle, total_steps + 1, stride * steps_per_cycle))
        if stops[-1] != total_steps:
            stops.append(total_steps)
        run_chain(h, ref, ref_cycles, f"cyclic_chain{stride}", mesh, bcs, stops)

    restartable = [c for c in ref_cycles if c < total_steps]
    from_cycles = parse_cycles(args.cyclic_restart_from, restartable, restartable)
    run_from_reference(h, ref, ref_cycles, from_cycles, mesh, bcs, total_steps)


def run_monotonic(h: Harness, mesh: MeshSpec) -> None:
    """
    Monotonic case: long tension in z, chained halfway, plus the negative control

    Args:
        h: Test harness
        mesh: Mesh of the case
    """
    args = h.args
    total_steps = args.monotonic_steps
    half = total_steps // 2
    bcs = bc_block([1], [TOP_VELOCITY])
    interval = args.monotonic_checkpoint_interval or max(1, total_steps // 10)
    print(f"\n== monotonic: {total_steps * TOP_VELOCITY * DT * 100:g}% tensile strain along z, "
          f"{total_steps} steps, reference checkpoints every {interval} steps")

    ref = "mono_ref"
    ref_cycles = run_reference(h, ref, mesh, bcs, total_steps, interval)
    run_chain(h, ref, ref_cycles, "mono_chain_half", mesh, bcs, [half, total_steps])

    restartable = [c for c in ref_cycles if c < total_steps]
    default_from = [half] if half in ref_cycles else \
        [min(restartable, key=lambda c: abs(c - half))] if restartable else []
    from_cycles = parse_cycles(args.monotonic_restart_from, restartable, default_from)
    run_from_reference(h, ref, ref_cycles, from_cycles, mesh, bcs, total_steps)
    if args.negative_control:
        run_negative_control(h, ref, ref_cycles, mesh, bcs, total_steps)


def run_empty_ranks(h: Harness, mesh: MeshSpec) -> None:
    """
    Empty-rank case: a short tension run on a 2-element mesh

    With fewer elements than ranks, MFEM puts element i on rank i, so ranks 0 and 1 own one
    element each (and share a face) while every other rank owns nothing. Those ranks must still
    write and read their (empty) checkpoint files and take part in every collective step. The
    reference is chained halfway and restarted from its halfway checkpoint, like the monotonic
    case.

    Args:
        h: Test harness
        mesh: Mesh of the case (2 x 1 x 1 elements)
    """
    args = h.args
    total_steps = args.empty_ranks_steps
    half = total_steps // 2
    bcs = bc_block([1], [TOP_VELOCITY])
    interval = max(1, total_steps // 4)
    empty = max(0, args.np - mesh.num_elements)
    print(f"\n== empty_ranks: {mesh.num_elements} elements on {args.np} rank(s) ({empty} without "
          f"elements), {total_steps} steps, reference checkpoints every {interval} steps")

    ref = "empty_ref"
    ref_cycles = run_reference(h, ref, mesh, bcs, total_steps, interval)
    run_chain(h, ref, ref_cycles, "empty_chain_half", mesh, bcs, [half, total_steps])
    from_cycles = [half] if half in ref_cycles else []
    run_from_reference(h, ref, ref_cycles, from_cycles, mesh, bcs, total_steps)


def run_periodic(h: Harness, mesh: MeshSpec) -> None:
    """
    Periodic case: periodic BCs whose constraint rows change mid-run

    The restarted runs must continue with the constraint multipliers of the checkpointed step
    (saved as a solver vector of the checkpoint), on the constraint rows of the boundary
    condition segment the checkpoint was written in. The periodicity changes at step
    change_step (periodic_bc_block()), so the chain's segments and the restarts cover a
    checkpoint before the change (the next step is the update step) and after it (the update
    is replayed before the multipliers are put back). The reference checkpoints compared
    bitwise include the multipliers. A negative control restarts from a copy of the checkpoint
    before the change with the multipliers on rank 0 perturbed by 1e-12, and must differ.

    Args:
        h: Test harness
        mesh: Mesh of the case (periodicity = true)
    """
    args = h.args
    total_steps = args.periodic_steps
    change_step = total_steps // 2 - 1
    bcs = periodic_bc_block(change_step)
    interval = 2
    print(f"\n== periodic: {total_steps} steps, fully periodic, then x and y only from step "
          f"{change_step}; reference checkpoints every {interval} steps")

    ref = "periodic_ref"
    ref_cycles = run_reference(h, ref, mesh, bcs, total_steps, interval)
    run_chain(h, ref, ref_cycles, "periodic_chain", mesh, bcs,
              [change_step - 2, change_step + 1, total_steps])
    restartable = [c for c in ref_cycles if c < total_steps]
    default_from = [c for c in (change_step - 1, change_step + 1) if c in restartable]
    from_cycles = parse_cycles(args.periodic_restart_from, restartable, default_from)
    run_from_reference(h, ref, ref_cycles, from_cycles, mesh, bcs, total_steps)
    if args.negative_control and change_step - 1 in ref_cycles:
        # The restored multipliers must be the ones the continuation starts from
        run_negative_control(h, ref, ref_cycles, mesh, bcs, total_steps,
                             target="periodic_multipliers", cycle=change_step - 1)


def run_periodic_retry(h: Harness, mesh: MeshSpec) -> None:
    """
    Periodic retry case: restarts around a step that failed and was finished in sub-steps

    Custom time steps 0.1, 0.1, 0.1, 0.4, 0.1, 0.1 with the periodic BCs of periodic_bc_block()
    changing at the long step 4. Newton is allowed few iterations
    (--periodic-retry-newton-iter), so step 4 fails, is retried from the last converged state
    at dt / 4 (with this step's boundary values and the change's corrector repeated at that dt)
    and is finished in sub-steps: 4 driver steps for schedule step 4. Checkpoints fall due every
    schedule step; the one of step 4 is written after its sub-steps. Restarts from the
    checkpoint before the failing step (the restarted run fails and retries it the same way)
    and from the one written right after the sub-steps (it continues with the multipliers of
    the last sub-step, on the rows of the new segment) must equal the reference bitwise.

    Args:
        h: Test harness
        mesh: Mesh of the case (periodicity = true)
    """
    dts = [0.1, 0.1, 0.1, 0.4, 0.1, 0.1]
    retried_step = 4
    substeps = 4  # dt / 4: the retry that converges and three more sub-steps
    total_steps = len(dts)
    bcs = periodic_bc_block(retried_step)
    dt_file = "periodic_retry_dt.txt"
    (h.workdir / dt_file).write_text("".join(f"{dt!r}\n" for dt in dts))
    options = {"custom_dt_file": dt_file, "custom_nsteps": total_steps,
               "newton_iter": h.args.periodic_retry_newton_iter}
    print(f"\n== periodic_retry: custom steps {dts}, the BCs change at step {retried_step}, "
          f"Newton iter = {h.args.periodic_retry_newton_iter}; checkpoints every step")

    def driver_step_after(cycle: int) -> int:
        """Driver steps run once `cycle` schedule steps are complete"""
        return cycle + (substeps - 1 if cycle >= retried_step else 0)

    def time_at(cycle: int) -> float:
        return round(sum(dts[:cycle]), 10)

    ref = "periodic_retry_ref"
    ref_cycles = run_reference(h, ref, mesh, bcs, total_steps, 1, options)
    text = (h.logdir / f"{ref}.log").read_text()
    steps = [int(line.split(":")[1]) for line in text.splitlines()
             if line.startswith("Simulation cycle:")]
    retries = text.count("retrying the step")
    h.check(retries == 1 and steps == list(range(1, driver_step_after(total_steps) + 1)),
            f"{ref}: step {retried_step} was retried once and finished in {substeps} sub-steps: "
            f"{retries} retries, {len(steps)} driver steps (expected 1 and "
            f"{driver_step_after(total_steps)})")
    restartable = [c for c in (retried_step - 1, retried_step) if c in ref_cycles]
    run_from_reference(h, ref, ref_cycles, restartable, mesh, bcs, total_steps, options, time_at,
                       lambda cycle: list(range(driver_step_after(cycle) + 1,
                                                driver_step_after(total_steps) + 1)))


def run_periodic_refusals(h: Harness, mesh: MeshSpec) -> None:
    """
    Periodic refusal case: restarts that must abort with a clear message

    Two 2-step references on the same mesh write a checkpoint every step: one with periodic
    BCs and one without. Then, each of which must fail with its message (on every rank: run at
    2 ranks or more, where a check made only on rank 0 would let the other ranks crash first):
    - a periodic run restarted from the checkpoint without periodic BCs (no multipliers);
    - a run without periodic BCs restarted from the periodic checkpoint;
    - a periodic run whose [[BCs.periodic_bcs]] entry of the completed steps ties other
      components (essential_comps = 3 instead of 7) than the checkpointed run's.
    The reference without periodic BCs has no solver vectors, so its checkpoint has no
    solver_vectors group, as checkpoints written before the group existed.

    Args:
        h: Test harness
        mesh: Mesh of the case (periodicity = true)
    """
    plain_mesh = MeshSpec(mesh.nxyz, mesh.grain_file)
    periodic_bcs = periodic_bc_block(3)
    plain_bcs = bc_block([1], [TOP_VELOCITY])
    print("\n== periodic_refusals: restarts across periodic and non-periodic checkpoints, and "
          "with a changed periodic BC entry")
    periodic_ref = "refuse_periodic_ref"
    plain_ref = "refuse_plain_ref"
    run_reference(h, periodic_ref, mesh, periodic_bcs, 2, 1)
    run_reference(h, plain_ref, plain_mesh, plain_bcs, 2, 1)
    changed_bcs = periodic_bcs.replace("essential_comps = 7", "essential_comps = 3", 1)
    cases = [
        ("refuse_periodic_from_plain", mesh, periodic_bcs, plain_ref,
         "has no periodic boundary condition multipliers"),
        ("refuse_plain_from_periodic", plain_mesh, plain_bcs, periodic_ref,
         "written by a run with periodic boundary conditions"),
        ("refuse_changed_periodic_entry", mesh, changed_bcs, periodic_ref,
         "tie different face nodes or velocity components"),
    ]
    for name, run_mesh, bcs, ref, message in cases:
        write_toml(h.workdir / f"{name}.toml", name, run_mesh, h.args.num_grains, bcs,
                   time_of(2),
                   {"write": False, "read": True, "read_cycle": 1,
                    "read_directory": checkpoint_root(ref), "directory": f"ckpt_{name}"},
                   **h.toml_options(run_mesh))
        h.run(name, h.workdir / f"{name}.toml", expect_failure=message)


def run_outputs(h: Harness, mesh: MeshSpec) -> None:
    """
    Output case: where checkpoints go, and visualization files across restarts

    A short tension run with ParaView and VisIt output at every step, and Conduit output with
    --conduit. The reference runs
    uninterrupted, writing checkpoints. A chain stops after step 2 and restarts to the end, then
    restarts once more from its checkpoint of step 1 (an earlier one), as when a run is redone
    from an older checkpoint. Checks:
    - checkpoints are written inside the run's output folder, results/<basename>/<directory>,
      and nowhere in the work directory;
    - a restart keeps the visualization files written before it: the first segment's step 0 is
      not rewritten, and after each restart the visualization files (ParaView .pvd collections,
      VTU pieces, VisIt root and data files, Conduit root and HDF5 files) are byte for byte
      those of the uninterrupted run (HDF5 files: same groups, datasets and values), with every
      step listed once in each .pvd file;
    - with --conduit, each output folder has a Conduit root file for every step.

    Args:
        h: Test harness
        mesh: Mesh of the case
    """
    total_steps = 4
    stop = 2
    bcs = bc_block([1], [TOP_VELOCITY])
    conduit = h.args.conduit
    formats = "ParaView, VisIt and Conduit" if conduit else "ParaView and VisIt"
    print(f"\n== outputs: {total_steps} steps with {formats} output, chain stopped at "
          f"step {stop}, then restarted again from step 1")

    ref = "out_ref"
    write_toml(h.workdir / f"{ref}.toml", ref, mesh, h.args.num_grains, bcs,
               time_of(total_steps),
               {"write": True, "interval": 1, "write_final": True, "keep_last": 0,
                "directory": f"ckpt_{ref}"},
               **h.toml_options(mesh), visualize=True,
               conduit=conduit)
    h.run(ref, h.workdir / f"{ref}.toml")
    inside = h.workdir / checkpoint_root(ref) / f"cycle_{total_steps:010d}" / "commit.json"
    h.check(inside.exists() and not (h.workdir / f"ckpt_{ref}").exists(),
            f"{ref}: checkpoints are in {checkpoint_root(ref)} (inside the output folder), "
            f"not in the work directory")
    expected_times = [time_of(step) for step in range(total_steps + 1)]
    ref_times = h.paraview_times(ref)
    h.check(bool(ref_times) and all(t == expected_times for t in ref_times.values()),
            f"{ref}: every .pvd lists steps 0..{total_steps} ({ref_times})")
    if conduit:
        # One root file per step in <basename>_conduit/ of every folder with ParaView output
        viz_root = h.workdir / "results" / ref / "visualizations"
        folders = [pvd.parent.parent / f"{ref}_conduit" for pvd in viz_root.rglob("*.pvd")]
        missing = [str(folder / f"{ref}_{step:06d}.root") for folder in folders
                   for step in range(total_steps + 1)
                   if not (folder / f"{ref}_{step:06d}.root").exists()]
        h.check(bool(folders) and not missing,
                f"{ref}: Conduit root files for steps 0..{total_steps} in {len(folders)} "
                f"folder(s) (missing: {missing[:3]})")

    chain = "out_chain"
    segments = [(f"{chain}_seg1", stop, {}),
                (f"{chain}_seg2", total_steps, {"read": True}),
                (f"{chain}_seg3", total_steps, {"read": True, "read_cycle": 1})]
    step0 = None
    for i, (segment, end, read) in enumerate(segments):
        restart = {"write": True, "interval": 1, "write_final": True, "keep_last": 0,
                   "directory": f"ckpt_{chain}", **read}
        write_toml(h.workdir / f"{segment}.toml", chain, mesh, h.args.num_grains, bcs,
                   time_of(end), restart, **h.toml_options(mesh),
                   visualize=True, conduit=conduit)
        h.run(segment, h.workdir / f"{segment}.toml")
        files = h.visualization_files(chain)
        if i == 0:
            # Step 0: ParaView's Cycle000000 pieces, and the VisIt and Conduit files of cycle 0
            # (BASENAME_000000.root, BASENAME_000000/...)
            step0 = {k: v for k, v in files.items()
                     if "Cycle000000" in k or "BASENAME_000000" in k}
            continue
        h.verify_restart_log(segment, checkpoint_root(chain), read.get("read_cycle", stop), end)
        kept = all(files.get(k) == v for k, v in step0.items())
        h.check(bool(step0) and kept,
                f"{segment}: the {len(step0)} step-0 visualization files of the first segment "
                f"are still there, unchanged")
        times = h.paraview_times(chain)
        h.check(bool(times) and all(t == expected_times for t in times.values()),
                f"{segment}: every .pvd lists steps 0..{total_steps} once ({times})")
        h.compare_visualizations(segment, ref, chain)
        if i == 1:
            # Volume-average files are only appended to, so they are compared before segment 3
            # computes steps 2..4 again
            h.compare_outputs(segment, ref, chain)


# ============================================================================
# MAIN
# ============================================================================

def main() -> int:
    """
    Parse the options, run the requested cases and report the results

    Returns:
        0 if every check passed, 1 if a check or run failed, 2 for a setup error
    """
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--np", type=int, default=8, help="MPI ranks (default 8)")
    p.add_argument("--rtmodel", default="CPU", choices=["CPU", "OPENMP", "GPU"],
                   help="[Solvers] rtmodel of every run (default CPU)")
    p.add_argument("--assembly", default="FULL", choices=["FULL", "PA", "EA"],
                   help="[Solvers] assembly of every run (default FULL)")
    p.add_argument("--mpiexec", default="mpirun", help="MPI launcher (default mpirun)")
    p.add_argument("--always-mpiexec", action="store_true",
                   help="use the launcher even with --np 1 (default: run the binary directly)")
    p.add_argument("--exe", default=str(SCRIPT_DIR / ".." / "bin" / "mechanics"))
    p.add_argument("--compare-tool",
                   default=str(SCRIPT_DIR / ".." / "bin" / "compare_restart_checkpoints"))
    p.add_argument("--data-dir", default=None, help="directory with props_cp_voce.txt etc.")
    p.add_argument("--workdir", default=str(Path.cwd() / "restart_runs"))
    p.add_argument("--cases", default="cyclic,monotonic,empty_ranks,periodic",
                   help="comma-separated cases to run (default cyclic,monotonic,empty_ranks,"
                        "periodic; also outputs, periodic_retry and periodic_refusals)")
    p.add_argument("--nxyz", type=int, default=16,
                   help="cyclic/monotonic: elements per cube edge (default 16)")
    p.add_argument("--num-grains", type=int, default=500)
    p.add_argument("--seed", type=int, default=12345, help="seed for the element-to-grain map")
    p.add_argument("--rtol", type=float, default=0.0, help="0 = bitwise (default)")
    p.add_argument("--keep-last", type=int, default=0,
                   help="[Restart] keep_last for the reference runs (0 = keep every checkpoint)")
    p.add_argument("--cycles", type=int, default=4, help="cyclic: number of cycles (default 4)")
    p.add_argument("--steps-per-quarter", type=int, default=10,
                   help="cyclic: steps from 0 to peak strain; 1e-3 strain per step "
                        "(default 10 = 1%%)")
    p.add_argument("--cyclic-chain-strides", default="1,2",
                   help="cyclic: chained runs stopping every N cycles (default 1,2)")
    p.add_argument("--cyclic-checkpoint-interval", type=int, default=0,
                   help="cyclic: reference checkpoint interval in steps (default: one cycle)")
    p.add_argument("--cyclic-restart-from", default=None,
                   help="cyclic: reference cycles to restart from: list, 'all' or 'none' "
                        "(default all kept, except the last)")
    p.add_argument("--monotonic-steps", type=int, default=100,
                   help="monotonic: steps; 1e-3 strain per step (default 100 = 10%%)")
    p.add_argument("--monotonic-checkpoint-interval", type=int, default=0,
                   help="monotonic: reference checkpoint interval in steps (default steps/10)")
    p.add_argument("--monotonic-restart-from", default=None,
                   help="monotonic: reference cycles to restart from: list, 'all' or 'none' "
                        "(default: the halfway checkpoint)")
    p.add_argument("--empty-ranks-steps", type=int, default=20,
                   help="empty_ranks: steps (default 20)")
    p.add_argument("--periodic-steps", type=int, default=12,
                   help="periodic: steps (default 12; the periodicity changes at steps/2 - 1)")
    p.add_argument("--periodic-nxyz", type=int, default=6,
                   help="periodic: elements per cube edge (default 6)")
    p.add_argument("--periodic-restart-from", default=None,
                   help="periodic: reference cycles to restart from: list, 'all' or 'none' "
                        "(default: the checkpoints just before and just after the change)")
    p.add_argument("--periodic-formulation", default=None, choices=["CONDENSED", "SADDLE_POINT"],
                   help="periodic cases: [Solvers.Krylov] periodic_formulation (default: "
                        "ExaConstit's, CONDENSED)")
    p.add_argument("--periodic-nl-solver", default=None, choices=["NR", "NRLS", "TRDOG"],
                   help="periodic cases: [Solvers.NR] nl_solver (default: ExaConstit's, NR)")
    p.add_argument("--periodic-warm-start", action="store_true",
                   help="periodic cases: [Solvers.NR] periodic_warm_start = true (default: "
                        "ExaConstit's, a cold start)")
    p.add_argument("--periodic-krylov-solver", default="CG",
                   choices=["CG", "GMRES", "MINRES", "BICGSTAB"],
                   help="periodic cases: [Solvers.Krylov] solver (default CG; SADDLE_POINT needs "
                        "another)")
    p.add_argument("--periodic-preconditioner", default=None,
                   help="periodic cases: [Solvers.Krylov] preconditioner (default: ExaConstit's, "
                        "JACOBI; AMGF needs SADDLE_POINT and FULL)")
    p.add_argument("--periodic-retry-newton-iter", type=int, default=7,
                   help="periodic_retry: [Solvers.NR] iter: the long change step needs 8, a "
                        "quarter of it 7 (default 7, so the step is retried once)")
    p.add_argument("--conduit", action="store_true",
                   help="outputs: also write and check Conduit output (MFEM built with Conduit)")
    p.add_argument("--no-negative-control", dest="negative_control", action="store_false",
                   help="skip the perturbed-checkpoint negative control")
    args = p.parse_args()
    args.cyclic_chain_strides = [int(s) for s in args.cyclic_chain_strides.split(",") if s]
    args.exe = Path(args.exe).resolve()
    args.compare_tool = Path(args.compare_tool).resolve()

    for tool in (args.exe, args.compare_tool):
        if not tool.exists():
            print(f"ERROR: {tool} not found")
            return 2

    cases: Dict[str, Tuple[Callable[[Harness, MeshSpec], None], MeshSpec]] = {
        "cyclic": (run_cyclic, MeshSpec((args.nxyz,) * 3, "grains.txt")),
        "monotonic": (run_monotonic, MeshSpec((args.nxyz,) * 3, "grains.txt")),
        "empty_ranks": (run_empty_ranks, MeshSpec((2, 1, 1), "grains_empty_ranks.txt")),
        "outputs": (run_outputs, MeshSpec((args.nxyz,) * 3, "grains.txt")),
        "periodic": (run_periodic, MeshSpec((args.periodic_nxyz,) * 3, "grains_periodic.txt",
                                            periodic=True)),
        "periodic_retry": (run_periodic_retry,
                           MeshSpec((args.periodic_nxyz,) * 3, "grains_periodic.txt",
                                    periodic=True)),
        "periodic_refusals": (run_periodic_refusals,
                              MeshSpec((args.periodic_nxyz,) * 3, "grains_periodic.txt",
                                       periodic=True)),
    }
    requested = [c.strip() for c in args.cases.split(",") if c.strip()]
    unknown = [c for c in requested if c not in cases]
    if unknown:
        print(f"ERROR: unknown case(s) {unknown}; choose from {list(cases)}")
        return 2

    workdir = Path(args.workdir).resolve()
    if workdir.exists():
        shutil.rmtree(workdir)
    try:
        meshes = {cases[c][1].grain_file: cases[c][1] for c in requested}
        prepare_inputs(workdir, find_data_dir(args.data_dir), list(meshes.values()),
                       args.num_grains, args.seed)
        h = Harness(args, workdir)
        print(f"Restart run tests: {args.np} rank(s), rtmodel {args.rtmodel}, assembly "
              f"{args.assembly}, workdir {workdir}")
        for case in requested:
            run_case, mesh = cases[case]
            run_case(h, mesh)
    except Failure as e:
        print(f"\nERROR: {e}")
        return 1

    print(f"\n{h.checks - len(h.failures)}/{h.checks} checks passed")
    for failure in h.failures:
        print(f"  FAILED: {failure}")
    return 0 if not h.failures else 1


if __name__ == "__main__":
    sys.exit(main())
