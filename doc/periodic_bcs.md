# Periodic Boundary Conditions

ExaConstit can impose periodic boundary conditions on a box-shaped representative volume
element (RVE). The box is loaded by a macroscopic velocity gradient, and opposite faces are tied
so that the box deforms like one cell of an infinite, periodic microstructure. The ties use the
mortar method, so the meshes on opposite faces do not have to match: unstructured tetrahedral
meshes of polycrystals (Neper, gmsh) work as well as voxel-style hexahedral meshes.

This guide covers what the boundary conditions do, how to set them up, which solver options to
use, how to check a run, and what is not supported. The mathematics, with every derivation, is
in the theory manual, [`periodic_bcs_theory.md`](periodic_bcs_theory.md) (cited below as
"theory §n"). Every option is also listed in `src/options.toml`; the source code is in
`src/periodic_bcs/` (see the developer guide, `developers_guide.md`).

## Contents
1. [What the boundary conditions do](#what-the-boundary-conditions-do)
2. [Requirements and a minimal deck](#requirements-and-a-minimal-deck)
3. [Choosing the periodic faces and components](#choosing-the-periodic-faces-and-components)
4. [Solver options](#solver-options)
5. [Higher order, tetrahedra and B-bar](#higher-order-tetrahedra-and-b-bar)
6. [Restart and GPU runs](#restart-and-gpu-runs)
7. [Worked example](#worked-example)
8. [Diagnostics and troubleshooting](#diagnostics-and-troubleshooting)
9. [Limits and known open items](#limits-and-known-open-items)
10. [References](#references)

## What the boundary conditions do

An RVE is a small piece of the material, with enough grains to stand for the whole, that is
loaded by the macroscopic (average) deformation of a material point in a larger part. The
question it answers is "what stress does this microstructure carry under that deformation?".
The boundary conditions decide how the average deformation is applied to the box. Prescribing
the affine velocity on every face (`[[BCs.velocity_gradient_bcs]]` alone) forces the faces to
stay flat, and the box comes out too stiff (an upper bound on the effective stiffness).
Periodic boundary conditions let the faces wrinkle, but in the same way on opposite faces, so
that copies of the deformed box still fit together. For a given RVE size they give effective
properties closer to those of the bulk material (theory §1.1, §4; Miehe 2003).

ExaConstit solves for the velocity v. With periodic boundary conditions it is split into the
affine part of the macroscopic velocity gradient L̄ (`velocity_gradient` of
`[[BCs.velocity_gradient_bcs]]`) and a fluctuation ṽ that takes the same value at matching
points of opposite faces:

    v(x) = L̄ (x - x0) + ṽ(x),      ṽ(x on the maximum face) = ṽ(x on the minimum face).

As a consequence, the average of the deformation gradient over the reference volume equals the
macroscopic one, F̄, for any material (theory §15.1). ExaConstit writes the average over the
*current* volume, which differs from F̄ wherever det F varies through the box. This applies to
every run: the difference is small (about 1e-8 in the worked example below) and largest with
B-bar (a few 1e-6 at p = 2).

Periodic BCs prescribe the macroscopic velocity gradient L̄ in the periodic velocity components;
the average stress is the result. To leave a direction stress free, make that velocity
component non-periodic and leave it traction free (see the uniaxial tension example under
[Recipes](#recipes)).

You do not need the rest of this section to set up a run; it explains how the code does it and
where the theory manual covers each part.

**Words used in this guide:**

| Word | Meaning |
|---|---|
| affine part | The uniform-deformation part of the velocity, L̄ (x - x0). |
| fluctuation | What the microstructure adds to the affine part; periodic BCs make it equal on opposite faces. |
| mortar / non-mortar side | The two faces of a periodic pair: the non-mortar side (minimum coordinate) is tied to the mortar side (maximum coordinate). |
| tie, C v = g | The equations that make the fluctuation periodic, one per non-mortar node and velocity component. |
| Lagrange multiplier | The unknown force that enforces one tie; physically the traction holding the faces together. |
| DOF, true DOF | Degree of freedom: one velocity component at one node. A true DOF is one owned by a single MPI rank. |
| LOR | Low-order refined: at order p ≥ 2 each boundary face element is split into p² linear elements. |
| warm start | A predicted starting velocity for the first Newton iteration of a step whose BCs change. |
| condensed / saddle point | The two ways of solving each Newton step (see [Solver options](#solver-options)). |
| Krylov solver, preconditioner | The iterative linear solver (CG, GMRES, MINRES, BiCGSTAB) and the approximate inverse that speeds it up. |

How it is done:

- **The box hierarchy** (theory §10). The boundary splits into 8 corners, 12 edges and
  6 faces. The corners are fixed to the affine velocity L̄ (x - x0), which removes the rigid
  translation. The edges are tied in groups of four parallel edges, the faces in pairs of
  opposite faces. Every boundary node is tied once, by the lowest-dimensional entity it lies on
  (corner, then edge, then face), so no node is constrained twice.
- **The mortar tie** (theory §6, §7). On each face pair, the face at the minimum coordinate is
  the *non-mortar* side and the face at the maximum coordinate the *mortar* side. The tie is a
  weak (integral) condition, C v = g, enforced with one Lagrange multiplier per non-mortar node
  and velocity component. The multipliers are the tractions that hold the faces together. A
  dual (biorthogonal) multiplier basis makes the non-mortar side's part of C diagonal, so each
  non-mortar velocity is a weighted average of the mortar velocities near its image; on matching
  meshes it is an exact copy.
- **Non-matching faces** (theory §11.2). Each non-mortar element is clipped against the mortar
  elements it overlaps, and the overlaps are integrated exactly.
- **The reference configuration** (theory §3). C is built once from the reference coordinates and
  never changes during the run; the loading enters only through the right-hand side g, which
  uses the exact F̄ computed from the corner positions (theory §3.1, (3.8)).

| Concept | Theory manual |
|---|---|
| Why periodic BCs, and why the mortar method | §1 |
| Velocity-primal form and the constraint on the velocity | §3 |
| The total-velocity convention ExaConstit uses | §5.2 |
| Weak form, D and A^m, the dual basis | §6, §7 |
| Order p ≥ 2 (the boundary is refined into linear elements, "LOR") | §9, §9.7 |
| Corners, edges and faces; crosspoint modification | §10 |
| Non-matching faces | §11 |
| Partial periodicity and corner pinning | §12 |
| The saddle-point system and the warm start | §13 |
| The condensed solver, the rigid-mode correction, the trust region | §14.7, §14.8, §14.9 |
| The average theorem and the consistency checks | §15 |

## Requirements and a minimal deck

- **The mesh is an axis-aligned box** in its reference configuration, in 3D. Every boundary
  attribute must lie on one box face, and all six faces must carry boundary elements; otherwise
  the run stops at setup with "Periodic boundary conditions need an axis-aligned box RVE: ...".
  The faces are found from the coordinates, so the attribute numbers can be anything. A face may
  carry several attributes.
- **Mesh files from gmsh or Neper**: use `[Mesh] type = "file"` with the `.msh` file and give
  each box face its own physical surface (one boundary attribute, or several, per face), as the
  tetrahedral test mesh does (`test/periodic_bcs/data/periodic_tet_nonmatching.geo`, written in
  gmsh's MSH 2.2 format; deck `periodic_tet_p2.toml.in`). The formats ExaConstit reads are
  listed in [`microstructure.md`](microstructure.md), section 3.1. The attribute numbers are
  those of your mesher.
- **A `[[BCs.velocity_gradient_bcs]]` table** is required: its `velocity_gradient` is L̄ and
  its `origin` is x0 (default: the minimum corner of the mesh). With periodic BCs only these
  two are used. Give it `essential_ids = []` and `essential_comps = []` (or leave both out):
  ExaConstit checks that no boundary attribute and component is fixed by both `velocity_bcs` and
  `velocity_gradient_bcs`, so listing faces there that also carry `[[BCs.velocity_bcs]]` stops
  the run.
- **ExaConstit is built with Axom** (it always is: `AXOM_DIR` is required at configure time).
  The `AMGF` preconditioner also needs MFEM built with SuperLU_DIST (`MFEM_USE_SUPERLU`; the
  GPU install scripts build it by default, with SuperLU_DIST built for the GPU, and the CPU
  scripts with `MFEM_USE_SUPERLU=ON`), and `FULL` assembly on a GPU needs hypre built for CUDA or
  HIP (the GPU install scripts do this).
- Meshes may be graded, and the length unit is arbitrary: every tolerance is relative to the
  box or to the element size.

A minimal deck: fully periodic, extension along z with a volume-preserving velocity gradient
(tr L̄ = 0) that prescribes the lateral contraction, on an auto-generated 5×5×5 box. Everything
not shown is as in any other ExaConstit deck.

```toml
[Mesh]
    type = "auto"
    periodicity = true
    [Mesh.Auto]
        mxyz = [1.0, 1.0, 1.0]
        nxyz = [5, 5, 5]

[BCs]
    [BCs.time_info]
        cycle_dependent = true
        cycles = [1]
    [[BCs.velocity_gradient_bcs]]
        essential_ids = []       # with periodic BCs only velocity_gradient (Lbar)
        essential_comps = []     # and origin are used
        velocity_gradient = [[-0.0005, 0.0, 0.0],
                             [0.0, -0.0005, 0.0],
                             [0.0, 0.0, 0.001]]
        origin = [0.0, 0.0, 0.0]

[Solvers]
    assembly = "EA"
    rtmodel = "CPU"
    [Solvers.Krylov]
        solver = "CG"
        preconditioner = "JACOBI"
```

Without a `[[BCs.periodic_bcs]]` table every face pair is periodic in all three velocity
components. The solver defaults (`periodic_formulation = "CONDENSED"`) work with every assembly
type and every Krylov solver.

To convert an existing deck: set `periodicity = true`, replace its velocity BCs by a
`[[BCs.velocity_gradient_bcs]]` table as above (keep `velocity_bcs` only on faces or components
that are not periodic), and keep everything else.

## Choosing the periodic faces and components

### `[[BCs.periodic_bcs]]`

```toml
[[BCs.periodic_bcs]]
    essential_ids   = [2, 3, 5, 6]   # boundary attributes of the periodic faces
    essential_comps = [7, 7, 7, 7]   # velocity components tied on each, or one code for all
```

- `essential_ids`: boundary attributes of the periodic faces. **Both faces of a pair must be
  listed with the same code**; a face pair that is not listed is not periodic. With the auto
  mesh the attributes are 1 / 4 for the z faces (minimum / maximum), 2 / 5 for x and 3 / 6
  for y.
- `essential_comps`: the velocity components tied on each listed face, with the component codes
  of every ExaConstit boundary condition: 0 none, 1 x, 2 y, 3 z, 4 xy, 5 yz, 6 xz, 7 xyz. One
  integer applies to every listed face. Leaving the key out means 7.
- Checked when the options are read: the two lists have the same, non-zero length, the codes are
  0 to 7, the attributes are positive, and `[Mesh] periodicity = true`. Checked at setup (the run
  stops with a message): every listed attribute is on a box face, a face is not listed with two
  codes, and both faces of a pair have the same code.

What follows from the codes (theory §12):

- A face pair ties component c when its code contains c. A box edge ties c when both face pairs
  that meet there tie c; otherwise the face ties run along the edge themselves.
- **Corner pins.** The corner at the minimum of every axis (the *anchor*) is fixed in all three
  components; the other seven corners are fixed in every component that some face pair ties.
  They follow the affine velocity L̄ (x - x0).
- **Rotation pins.** If a rigid rotation is still free (for instance only x is periodic and
  nothing fixes y or z), one more corner component is fixed for each free rotation, again to its
  affine value (a 3-2-1 support of the remaining rigid motion, theory §12.3). This is automatic.
- **Ordinary BCs on the other components.** `[[BCs.velocity_bcs]]` may fix the components that
  are *not* periodic on a face, for example v_z on the z faces of a box periodic in x and y.
  Fixing a periodic component of a periodic face stops the run ("BCs.velocity_bcs on boundary
  attribute ... fixes velocity component ..., which is periodic on that face"). A
  `velocity_bcs` value on a corner takes precedence over the corner pin.
- Faces and components that are neither periodic nor fixed are traction free.

### Recipes

Complete `[BCs]` blocks for the auto mesh (attributes 1 / 4 = z minimum / maximum, 2 / 5 = x,
3 / 6 = y); with a mesh file, use your mesher's attributes.

**Uniaxial tension along z.** Every face periodic in z only; x and y are free, so the lateral
average stresses come out zero (σ̄xx and σ̄yy at round-off in a 1000-grain run) and the box
contracts as the material wants:

```toml
[BCs]
    [BCs.time_info]
        cycle_dependent = true
        cycles = [1]
    # every face periodic in z only; x and y are traction free
    [[BCs.periodic_bcs]]
        essential_ids = [1, 2, 3, 4, 5, 6]
        essential_comps = [3, 3, 3, 3, 3, 3]
    # supplies only Lbar and the origin
    [[BCs.velocity_gradient_bcs]]
        essential_ids = []
        essential_comps = []
        velocity_gradient = [[0.0, 0.0, 0.0],
                             [0.0, 0.0, 0.0],
                             [0.0, 0.0, 0.001]]
        origin = [0.0, 0.0, 0.0]
```

**Extension along z with prescribed lateral contraction** (x and y periodic, the z faces held
by `velocity_bcs`; the test deck `test/periodic_bcs/data/periodic_partial.toml.in`). The lateral
contraction L̄₁₁ = L̄₂₂ is imposed, not free, so the lateral average stresses are whatever that
contraction produces; this is not uniaxial tension. L̄₃₃ has no effect here: the z faces are
driven by the `velocity_bcs` value (a constant face velocity, i.e. a constant engineering strain
rate).

```toml
[BCs]
    [BCs.time_info]
        cycle_dependent = true
        cycles = [1]
    [[BCs.periodic_bcs]]
        essential_ids = [2, 3, 5, 6]
        essential_comps = 7
    [[BCs.velocity_bcs]]
        essential_ids = [1, 4]
        essential_comps = [3, 3]
        essential_vals = [0.0, 0.0, 0.0, 0.0, 0.0, 0.001]
    [[BCs.velocity_gradient_bcs]]
        essential_ids = []
        essential_comps = []
        velocity_gradient = [[-0.0005, 0.0, 0.0],
                             [0.0, -0.0005, 0.0],
                             [0.0, 0.0, 0.001]]
        origin = [0.0, 0.0, 0.0]
```

**Simple shear.** Fully periodic (no `[[BCs.periodic_bcs]]` table) with a shear velocity
gradient, for example `velocity_gradient = [[0.0, 0.001, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]`
(v_x = 0.001 y).

**A strain-rate history.** Give one `[[BCs.velocity_gradient_bcs]]` table per entry of
`[BCs.time_info] cycles`: table k is active from cycle `cycles[k]` on, so L̄ is piecewise
constant (any 3×3, shear and spin included), and each change starts a new Newton solve (cold by
default, see [Nonlinear solvers and failed steps](#nonlinear-solvers-and-failed-steps)). Give
exactly one table per entry: any other number of tables is an input error. For
example, extension along z for cycles 1 and 2, then shear:

```toml
[BCs]
    [BCs.time_info]
        cycle_dependent = true
        cycles = [1, 3]
    [[BCs.velocity_gradient_bcs]]
        essential_ids = []
        essential_comps = []
        velocity_gradient = [[-0.0005, 0.0, 0.0],
                             [0.0, -0.0005, 0.0],
                             [0.0, 0.0, 0.001]]
        origin = [0.0, 0.0, 0.0]
    [[BCs.velocity_gradient_bcs]]
        essential_ids = []
        essential_comps = []
        velocity_gradient = [[0.0, 0.001, 0.0],
                             [0.0, 0.0, 0.0],
                             [0.0, 0.0, 0.0]]
        origin = [0.0, 0.0, 0.0]
```

The macroscopic F̄ follows the steps actually taken, F̄ = Πₖ (I + dtₖ L̄ₖ), also after a step is
cut back.

Driving L̄ from a target macroscopic stress (mixed stress / strain control) is not implemented.

### Changing the periodic faces during a run

Give one `[[BCs.periodic_bcs]]` table for the whole run, or one table per entry of
`[BCs.time_info] cycles`: table k is active from cycle `cycles[k]` on (these become
`BCs.update_steps`, as for every other ExaConstit BC). At a change the
constraint is re-assembled from the integrals computed at setup (no new search or integration),
the multipliers of the ties that remain are kept, and the step starts cold or, with
`periodic_warm_start = true`, from a warm start through the previous tangent (theory §12.4,
§13.4). Any other number of tables is an error. The test
deck `periodic_mask_change.toml.in` goes from fully periodic to periodic in x and y.

### `[Mesh]` options

| Key | Default | Meaning |
|---|---|---|
| `periodicity` | `false` | Turn periodic BCs on. |
| `periodic_tolerance` | `1.0e-10` | A node lies on a box face, edge or corner when its distance from the box plane(s) is below this fraction of the box diagonal; the same test assigns the boundary attributes to faces. Must be in (0, 1e-3). Raise it only for meshes whose boundary nodes are off the box planes by the round-off of a mesh writer. |

## Solver options

**Which to pick.** If you are not sure, set nothing: keep your deck's solver settings;
`"CONDENSED"` is the default and works with all of them. With `EA` or `PA` (the GPU path), use
CG with `JACOBI` or `BLOCK_JACOBI`. With `FULL` on the CPU, `"CONDENSED"` with CG and `AMG` was
the fastest choice in the solver study from 20³ elements on (solver study: a 1000-grain RVE on
10³ to 30³ hexahedra, 1 to 4 ranks, one workstation). On the saddle-point formulation, `ILU`,
`CHEBYSHEV` and `JACOBI` stalled on the 1000-grain RVE at the default augmentation.

### Two ways to solve each Newton step

`[Solvers.Krylov] periodic_formulation` chooses how the linear system of each Newton iteration
is solved. Both give the same Newton iterates (to the Krylov tolerance).

- **`"CONDENSED"` (default; theory §14.7).** The non-mortar velocities are computed from the
  constraint instead of being solved for, which removes the multipliers from the linear solve.
  What is left is a symmetric positive definite system of the velocity's size, so **every
  Krylov solver (CG included) and every preconditioner the assembly type allows** works on it,
  as without periodic BCs. The constraint holds to round-off whatever the Krylov tolerance.
  Use this unless you have a reason not to.
- **`"SADDLE_POINT"`.** The velocities and the multipliers are solved together. The system is
  indefinite, so `solver` must be `"GMRES"`, `"MINRES"` or `"BICGSTAB"` (CG is refused at
  validation). GMRES gets a block upper-triangular preconditioner, MINRES a symmetric block
  diagonal one (`src/periodic_bcs/saddle_point_preconditioner.hpp`). It is needed only for
  `AMGF`. MINRES assumes a symmetric tangent and a symmetric positive definite preconditioner;
  ExaConstit checks neither, so choosing MINRES with a non-symmetric material tangent or with
  `AMGF` is your responsibility (many models that are non-symmetric in theory are symmetric in
  practice).

The other `[Solvers.Krylov]` keys (`rel_tol`, `abs_tol`, `iter`, `adaptive_rel_tol`) mean what
they mean without periodic BCs; with `"CONDENSED"` they apply to the condensed solve.

### Preconditioners

The usual rules of the assembly type apply (see `src/options.toml`; any other choice is replaced
by `JACOBI` with a warning):

| Assembly / device | Allowed `preconditioner` | Notes with periodic BCs |
|---|---|---|
| `EA` or `PA` (CPU or GPU) | `JACOBI`, `BLOCK_JACOBI` | Condensed: Jacobi or node-block Jacobi of the condensed matrix, built without assembling it. Saddle point: Jacobi or node-block Jacobi of K. |
| `FULL`, CPU | `JACOBI`, `AMG`, `ILU`, `L1GS`, `CHEBYSHEV`, `AMGF` | Condensed: the preconditioner acts on the assembled condensed matrix. `AMGF` only with `"SADDLE_POINT"`. |
| `FULL`, GPU (hypre built for the GPU) | `JACOBI`, `AMG`, `CHEBYSHEV`, `AMGF` | `AMGF` only with `"SADDLE_POINT"` and SuperLU_DIST built with GPU support. |

- **`AMG` settings for periodic runs** (automatic; `src/solvers/systems_amg.hpp`,
  `SetPeriodicCoarsening()`). The ties across the box make the default AMG hierarchy larger than
  for the same mesh without periodic BCs. With hypre on the CPU, periodic runs use aggressive
  coarsening on the finest level, at most 3 interpolation entries per row and a strength
  threshold of 0.25. With hypre on a GPU only the threshold 0.25 is changed (MFEM's GPU AMG
  defaults stay; hypre's GPU interpolation on an aggressive level differs from the CPU one).
- **The rigid-mode correction** (automatic, no option; theory §14.8). A periodic box is held
  against rigid motion only by its pinned corners, so the six rigid body modes are nearly free
  and point-wise preconditioners (Jacobi) cannot represent them; AMG does only approximately.
  Both formulations wrap the chosen preconditioner in a coarse correction that solves exactly for
  the rigid part of every residual. It costs two global reductions of at most 6 numbers per
  Krylov iteration and 13 velocity-sized vectors per rank (a variant with one reduction was tried
  and gave no gain; theory §14.8). For a symmetric positive definite
  system and preconditioner (the condensed formulation) it does not increase the effective
  condition number (Tang et al. 2009).
- **`periodic_augmentation`** (default `3.0`; `"SADDLE_POINT"` with `FULL` only). The
  velocity-block preconditioner is built from the augmented matrix
  K + γ Cᵀ Ŝ⁻¹ C, γ = `periodic_augmentation`, which adds the ties across the box that the
  material stiffness K alone lacks (Ŝ: the diagonal approximation of the multiplier Schur
  complement, which gives the added term the local scale of K). γ is dimensionless; 3 had the
  fewest Krylov iterations overall in the preconditioner study (theory §14.2 shows its
  figures); larger values help `ILU` slightly and slow `JACOBI`, `L1GS` and `CHEBYSHEV`; 0 turns
  it off. It must be ≥ 0. It has no
  effect with `"CONDENSED"` or with `EA` / `PA`.
- **`AMGF`** (AMG with filtering; Petrides et al. 2025; theory §14.3). AMG plus an exact
  SuperLU_DIST solve on the velocity DOFs the constraint couples, i.e. the box surface. Needs
  `"SADDLE_POINT"`, `FULL` and MFEM with SuperLU_DIST, and with `rtmodel = "GPU"` a SuperLU_DIST
  built with GPU support; every other combination is refused at validation. The surface is 45 % of the DOFs of a 10³ hex mesh and about 6/n of
  those of an n³ mesh for large n, and its direct solve is the part of the run whose time and memory grow fastest with
  the mesh. Without ParMETIS, SuperLU_DIST gathers the subspace's sparsity pattern on every rank
  to order it, so its memory does not scale with the rank's share of the boundary. In the solver
  study it needed few iterations but was slower and larger than condensed CG + AMG at every
  size. It is kept for experiments; it is not recommended.

### Nonlinear solvers and failed steps

- `nl_solver = "NR"` and `"NRLS"` work with both formulations. `"NRLS"` (Newton with a line
  search) helps on hard first steps, such as a large plastic step from an elastic start with
  B-bar at p = 2 (see below).
- `nl_solver = "TRDOG"` (trust-region dogleg) works only with `"CONDENSED"` (refused otherwise).
  It runs on the residual with the constraint eliminated, which is a force residual as without
  periodic BCs, so its trust region does not depend on the length unit (theory §14.9). As
  without periodic BCs, `adaptive_rel_tol` is ignored with a warning.
- **`periodic_warm_start`** (`[Solvers.NR]`, default `false`; theory §13.4). How a step where
  the boundary conditions change (step 1 included) starts. By default it starts cold: from the
  last converged velocities with the new corner values and the last multipliers. With `true` it
  starts from a warm start, a predictor through the previous step's tangent. In the measurements
  of theory §13.4 the warm start saved Newton iterations on a small RVE at step 1 (4 instead of
  17) but needed more on a 1000-grain polycrystal, and it diverged at a load reversal (tension
  to compression) on every small-RVE deck, so it is off unless a run is measured to gain from
  it. If a warm-started step fails, it is retried once at the same dt with a cold start before
  any dt cut. The log then shows `Periodic warm start: the step did not converge; retrying it at
  the same dt with a cold start`, and every warm-started step that converges prints `Periodic
  warm start step converged:` followed by `warm start`, `cold-start retry at the same dt`,
  `warm start at a smaller dt` or `cold start at a smaller dt (the warm start failed)`. If the
  warm start itself fails (a material model that throws, or a linear solve that fails as
  described under failed steps below), the step starts cold, with the warning `Periodic warm
  start failed: the step starts cold`.
- **Failed steps** are retried with a smaller dt exactly as without periodic BCs (see `[Time]`
  in `src/options.toml`): `[Time.Auto]` continues from the smaller dt, fixed and custom steps
  finish the step in sub-steps. Every attempt starts from the last converged velocities and the
  multipliers of the start of the step; with `periodic_warm_start = true`, on a step where the
  boundary conditions change, the warm start is repeated at the smaller dt. F̄ follows the steps
  actually taken. A linear solve that fails because the tangent is not positive definite on the
  rigid body modes (a diverging Newton iterate, see the rigid-mode correction above) fails the
  step the same way, with the message `RigidModeCorrection: coarse mode ... <= 0`.
- The monotonic z-loading BC (`BCs.expt_mono_def_flag`) cannot be combined with periodic BCs.

## Higher order, tetrahedra and B-bar

- **Order p = 2** (`p_refinement = 2`) works on hexahedra and tetrahedra, with matching and
  non-matching faces, with both formulations. The boundary of each order-p face element is
  refined into p² linear elements ("low-order refined", LOR), the multipliers live on that
  refined boundary, and they are made biorthogonal to the order-p shape functions, so that a
  uniform traction is balanced with the consistent nodal forces on both sides (theory §9.7). A homogeneous RVE is then solved exactly by the
  affine field on non-matching faces too (the patch test). Order 3 passes the same patch test in
  the unit tests but has no regression deck.
- **Tetrahedral meshes with non-matching faces** at p = 2 are the case this was built for: the
  regression deck `periodic_tet_p2` runs a gmsh tetrahedral cube whose opposite faces do not
  match, and its derived decks run it with B-bar and with the saddle-point formulation.
- **Setup warnings at p ≥ 2** (the run continues, but the patch test is no longer exact on the
  elements concerned): boundary elements whose nodes are not at the straight-sided positions of
  their vertices, and box faces meshed with both triangles and quadrilaterals.
- **B-bar** (`integ_model = "BBAR"`) works with periodic BCs at p = 1 and p = 2. On the hex
  p = 2 B-bar decks, plain Newton (`"NR"`) diverged on the first, strongly plastic step with
  periodic and with affine Dirichlet BCs alike; `"NRLS"` converges it. B-bar makes the
  current-volume caveat of [the first section](#what-the-boundary-conditions-do) largest: the
  written average deformation gradient differs from F̄ by a few 1e-6 at p = 2 (the
  reference-volume average matches F̄ to round-off).
- The velocity space must be ExaConstit's usual H1 space with Gauss-Lobatto nodes (always the
  case) and order-p shape functions whose integrals are not negative (true for every order
  ExaConstit builds).

## Restart and GPU runs

**Restart** works with periodic BCs (see [`restart.md`](restart.md)). The checkpoint stores the
multipliers of the last converged step; everything else (the constraint, the corner pins, the
solver objects) is rebuilt from the restored mesh. `[[BCs.periodic_bcs]]`, `velocity_bcs` on
non-periodic faces, the steps at which they change and `Mesh.periodic_tolerance` must stay as
they were up to the restart step; a checkpoint of a periodic run cannot be restarted without
periodicity, nor the other way round. On the same number of ranks a restart continued bitwise
in every restart test, also with AMGF, the trust region and retried steps: tested on 1 to 8
ranks on the CPU and on 2 ranks on a GPU (the restart tests listed in `restart.md`).

**GPU** (`rtmodel = "GPU"`):

- Everything runs on the GPU. Tested on the device: both formulations, `NR` and `TRDOG`,
  `EA` / `PA` / `FULL`, partial periodicity, a change of the periodic faces, p = 2 tetrahedra
  with and without B-bar, and `AMGF` when SuperLU_DIST is built with GPU support (the decks
  `_pv_gpu_decks` in `test/periodic_bcs/CMakeLists.txt`).
- The periodic setup (finding the box, pairing the faces, assembling C) runs once on the host;
  every per-iteration operation (C v, Cᵀ λ, the right-hand side, the condensation, the
  preconditioners, the rigid-mode correction) runs on the device.
- The rigid-mode correction adds two small host synchronizations per Krylov iteration: each
  copies at most 6 numbers from the device and sums them over the ranks (`MPI_Allreduce`).
- `EA` and `PA` with `"CONDENSED"` and `JACOBI` or `BLOCK_JACOBI` is the GPU path without a
  global matrix.
- `FULL` needs hypre built for CUDA or HIP (validation refuses it otherwise). With `FULL` the
  periodic solver keeps only the matrix it preconditions with (the condensed matrix, or the
  augmented matrix for `"SADDLE_POINT"`) and not K as well. On one GPU, from 20³ to 50³
  elements, the device memory peak was 1.4 % to 6.2 % (condensed) and 1.9 % to 11 % (saddle
  point) above that of the same run without periodic BCs (one sampled run per size; 1.5 % and
  4 % at 50³).
- `AMGF` with `rtmodel = "GPU"` needs SuperLU_DIST built with GPU support (`TPL_ENABLE_CUDALIB`
  or `TPL_ENABLE_HIPLIB`; the GPU install scripts build it so by default): its subspace is then
  factored on the GPU. With a host-only SuperLU_DIST, validation refuses it. The triangular
  solves of each AMGF application stay on the host unless the job sets `SUPERLU_ACC_SOLVE=1`
  (see `developers_guide.md`).
- `FULL` + `AMG` on a GPU needed 1.5 to 1.8 times the Krylov iterations of the CPU on a
  periodic uniaxial deck; without periodic BCs, MFEM's GPU AMG defaults needed about 4.4 times
  the CPU iterations on the matching deck. The GPU AMG relaxation has not been tuned.

## Worked example

The regression deck `test/periodic_bcs/data/periodic_voce_ea.toml.in` is a 5×5×5 box of 125
FCC Voce grains (one grain per element), fully periodic, under isochoric extension along z at
1e-3 /s for 5 steps of dt = 1 (into the elastic-plastic transition). It uses element assembly,
the condensed formulation with MINRES and Jacobi, and writes the volume-average stress and the
periodic diagnostics.

**Through the test suite** (in a configured build directory):

```bash
ctest -R "periodic_voce_ea_((clean_|reference_|diagnostics_)?np|ranks)" --output-on-failure
```

This runs the deck on 1 and 2 ranks (9 tests) and checks that the average stress matches the stored
reference (`data/periodic_voce_ea_avg_stress.txt`, to 1e-6 relative), that 1 and 2 ranks agree,
and that the periodic diagnostics are good (`check_periodic_diagnostics.py`: F̄ equals
(I + dt L̄)ⁿ, η_F and η_C at round-off, η_HM and η_S below 2e-5). `ctest -R periodic` runs every
periodic test, including the variants of this deck with other solvers and a homogeneous version
(`periodic_voce_ea_uniform`, one crystal orientation), whose η_HM is at round-off.

**By hand**, from the deck CMake writes into the build directory:

```bash
cp <build>/test/periodic_bcs/periodic_voce_ea/np1/periodic_voce_ea.toml .
mpirun -np 2 <build>/bin/mechanics -opt periodic_voce_ea.toml
```

What to look for in the output (2 ranks; the numbers are those of this deck):

```text
  Linear solver:
    Type: MINRES
    Preconditioner: Jacobi
    Periodic formulation: condensed
...
Periodic BCs: 0 boundary elements without a multiplier, 0 covered by an extended neighbouring multiplier
...
Changing boundary conditions this step: 1
Newton iteration  0 : ||r|| = 0.0248902
...
Newton iteration  4 : ||r|| = 4.73706e-07, ||r||/||r_0|| = 1.90318e-05
...
```

The first step starts from a warm start (it changes the boundary conditions, from none to
these; the regression decks set `periodic_warm_start = true`, see [Nonlinear solvers and failed
steps](#nonlinear-solvers-and-failed-steps)); the five steps converge in 4, 4, 3, 2 and 2 Newton
iterations. Without the option the first step starts cold and needs more Newton iterations
(17 on this deck's load path in theory §13.4); the answer agrees to the Newton tolerance. The results are in
`results/periodic_voce_ea/`: `avg_stress_global.txt` (Cauchy stress, Voigt order xx yy zz yz xz
xy) and the four `periodic_*_global.txt` files of the periodic diagnostics. In
`periodic_macro_F_global.txt`, after step 1, F11 = F22 = 0.9995 and F33 = 1.001 = 1 + dt L̄₃₃,
the off-diagonal entries are 0, and η_F is 1e-15. The other files, step 1 and step 5:

| File | Column | Step 1 | Step 5 |
|---|---|---|---|
| `periodic_consistency_global.txt` | eta_C | 1e-16 | 9e-17 |
| `periodic_hill_mandel_global.txt` | Macro_Power, Internal_Power | 4.21076e-05, 4.21077e-05 | 5.379105e-05, 5.379105e-05 |
| | eta_HM | 2.0e-6 | 5.1e-9 |
| `periodic_multiplier_stress_global.txt` | eta_S | 4.2e-6 | 4.0e-8 |

η_HM and η_S follow the Newton residual: step 1 stops at a relative residual of 1.9e-5 (just
below `rel_tol = 5e-5`), step 5 much further down. [Is the result right?](#is-the-result-right-the-periodic-diagnostics)
explains the columns.

## Diagnostics and troubleshooting

### What a periodic run prints

- In the options summary: `Periodicity: Enabled` and `Periodic formulation: condensed` (or
  `saddle point`).
- After setup, on rank 0:
  - `Periodic BCs: N boundary elements without a multiplier, M covered by an extended
    neighbouring multiplier`. M counts non-mortar elements all of whose nodes are tied at a lower
    level (edges, corners, ordinary BCs); a neighbouring multiplier is extended over them. N
    should be 0: those elements have no multiplier testing their area.
  - `Periodic BCs: AMGF subspace of S of T velocity DOFs` (AMGF only).
  - The two p ≥ 2 warnings of [Higher order, tetrahedra and B-bar](#higher-order-tetrahedra-and-b-bar).
- The Newton lines are the usual ones. With NR or NRLS, ‖r‖ is the norm of the whole residual:
  the force residual and the constraint violation C v − g. With TRDOG it is the force residual
  with the constraint eliminated.
- In a performance run only (ExaConstit built with Caliper and Caliper running, for example
  `CALI_CONFIG=runtime-report mpirun -np 4 mechanics -opt deck.toml`): once, after the first
  converged step, `Memory per rank after the first step`, a table of min / mean / max over the
  ranks in MiB. Besides the lines of every run (mesh, spaces, quadrature-point data, stiffness
  storage, solvers, peak resident memory, device memory on a GPU) it has a `periodic BCs`
  section: surface nodes and constraint rows on the rank, the constraint and its integrals, the
  constrained operator's work vectors, the condensation or saddle-point preconditioner, the
  rigid-mode correction, the condensed or augmented matrix that replaces K, the multipliers, and
  the growth of the peak resident memory during the periodic setup (a lower bound). See
  [Memory Report](../developers_guide.md#memory-report) in the developer's guide.
- Output files: periodic runs write the same volume averages as any run
  (`[PostProcessing.volume_averages]`): `avg_stress_global.txt` is the current-volume average of
  the Cauchy stress, the macroscopic stress of the RVE. With `periodic_diagnostics = true` they
  also write the four files of the next section. The multipliers themselves are not written.

### Is the result right? The periodic diagnostics

A periodic run can converge (the Newton residual falls) and still not do what was asked: a wrong
face pair, a constraint that does not hold, a macroscopic deformation that is not the one
imposed. The periodic diagnostics check a run from its own output, at every output step, with
the identities of theory §15. They are off by default:

```toml
[PostProcessing.volume_averages]
    enabled = true                 # needed: the diagnostics are written with the averages
    periodic_diagnostics = true
    # optional file names (each gets the usual "_global" suffix)
    # periodic_consistency_fname = "periodic_consistency.txt"
    # periodic_macro_F_fname = "periodic_macro_F.txt"
    # periodic_hill_mandel_fname = "periodic_hill_mandel.txt"
    # periodic_multiplier_stress_fname = "periodic_multiplier_stress.txt"
```

The option needs `[Mesh] periodicity = true` and `enabled = true`; a run without them stops at
validation with an error saying so. The files are written at the volume averages'
`output_frequency`, in the same folder (or, with `output_format = "hdf5"`, as the groups
`volume/periodic_consistency/global`, ... of `post_processing.hdf5`). Each row starts with Time
and Volume (the current volume |Ω|, as in every volume average file). Everything is of the end of
the step, on the deformed mesh, with the converged stresses. Averages ⟨·⟩ are over the current
volume with the solver's integration points, as ExaConstit's volume averages, except ⟨F⟩₀, which
is over the reference volume.

| File | Columns | Meaning | Good values |
|---|---|---|---|
| `periodic_consistency_global.txt` | Max_Cv_minus_g, Max_g | largest \|C v − g\| and \|g\| over the constraint rows (velocity × area) | |
| | eta_C | η_C = Max_Cv_minus_g / max(Max_g, max \|C v\|): how well the constraint holds | round-off (1e-16) with the condensed formulation; about the Krylov tolerance with the saddle-point one |
| | eta_C_x, eta_C_y, eta_C_z | the same over the rows whose tie spans the x, y or z period (face rows of that pair and their edge rows), same denominator | as eta_C; a large one names the face pair |
| `periodic_macro_F_global.txt` | F11 F21 F31 F12 F22 F32 F13 F23 F33 | F̄, the macroscopic deformation gradient from the box corners, column by column | exactly Πₖ (I + dtₖ L̄) in the periodic columns |
| | eta_F | η_F = max \|⟨F⟩₀ − F̄\| over the entries (i, j) whose face pair j ties component i, divided by max \|F̄\|: the average theorem (theory §15.1) | round-off (1e-15), also with B-bar and at p = 2 |
| `periodic_hill_mandel_global.txt` | Macro_Power | σ̄ : L̄_eff, with σ̄ = ⟨σ⟩ and L̄_eff = Ḟ̄ F̄⁻¹ (below), per unit volume | |
| | Internal_Power | v · f_int / \|Ω\| = ⟨σ : ∇v⟩, the stress power of the converged solution (B-bar: its B̄ v), per unit volume | |
| | HM_Residual, eta_HM | their difference, and η_HM = \|HM_Residual\| / \|Macro_Power\|: the Hill–Mandel condition (theory §15.2) | at the level of the Newton tolerance (below 1e-5 in the tests); round-off for a homogeneous RVE |
| `periodic_multiplier_stress_global.txt` | Sxx Syy Szz Syz Sxz Sxy | σ̄_λ, the stress of the boundary forces (theory §15.3): the first moment Σₐ bₐ ⊗ xₐ / \|Ω\| of the multipliers' forces and of the reactions at the pinned corners and `velocity_bcs` | equal to `avg_stress_global.txt` |
| | eta_S | η_S = max \|σ̄_λ − σ̄\| / max \|σ̄\| | at the level of the Newton tolerance |

A ratio whose numerator and denominator are both 0 is written as 0 (a zero denominator alone
gives `inf`).

**L̄_eff.** The constraint ties the velocity jumps across the box to L̄ times the period at the
*start* of the step, Ḟ̄ = L̄ F̄ₙ. On the end-of-step geometry that is the velocity gradient
L̄_eff = Ḟ̄ F̄⁻¹ = L̄ (I + dt L̄)⁻¹, which differs from L̄ by O(dt L̄²). The Hill–Mandel check uses
L̄_eff: it is the one the power balance holds for exactly, so η_HM measures the solver and not
the time step.

**What the numbers tell you.**
- η_C large: the constraint does not hold. With the saddle-point formulation, tighten the Krylov
  tolerance; with the condensed one it is a bug. The per-axis columns show which pair.
- F̄ not equal to Πₖ (I + dtₖ L̄) in a periodic column: the corners do not follow the imposed
  velocity gradient (a `velocity_bcs` table fixing a corner, for instance). Columns of
  non-periodic pairs follow the corners, which the ordinary boundary conditions move.
- η_F large while η_C is small: the face pairs are periodic in the weak (mortar) sense but the
  fluctuation is not periodic on average; report it, it is not expected.
- η_HM or η_S large while the Newton solve converged: the multipliers or the constraint
  right-hand side do not belong to the converged state. η_HM is expected to be large only when
  part of the boundary is not periodic and does work: `velocity_bcs` on a non-periodic pair add
  their power to Internal_Power (η_HM of 1e-3 in the `periodic_partial` deck). Traction-free
  non-periodic faces add nothing.
- η_HM and η_S scale with the Newton residual: they are larger at the first step of a loading
  (where Newton stops just below `rel_tol`) and drop when a step converges further.

**Visualization.** With visualization on, the run also writes the field `Fluctuation Velocity`,
ṽ = v − L̄_eff (x − x₀), with x₀ the anchor corner (the box minimum), so ṽ is 0 at the corners
(in the components the face pairs tie) and periodic across the faces. Its size against the velocity shows how heterogeneous the RVE
response is; it is 0 for a homogeneous RVE. The affine part is `Velocity` − `Fluctuation
Velocity`.

**Cost.** Nothing is computed when the option is off. When on, at each output step: one
evaluation of the internal forces from the stored stresses (no material model call), one
product with Cᵀ and one with C, ten dot products over the velocity DOFs, and one pass
over the integration points for ⟨F⟩₀. The diagnostics keep no state between steps, so restarts
need nothing extra.

### How to spot a bad setup

| Symptom | Likely cause |
|---|---|
| Setup stops with "need an axis-aligned box RVE: boundary attribute a has k boundary elements that do not lie on a face of the axis-aligned box ..." | The mesh is not a box, is rotated, or one attribute covers a curved or interior surface. The message gives the largest distance from a face plane: if it is round-off of the mesh writer, raise `periodic_tolerance`. |
| "... covers more than one box face (the z minimum and the x minimum faces)" or "no boundary element lies on the x maximum face of the box" | An attribute spans two faces, or a face has no boundary elements; give each face its own attribute(s). |
| "BCs.periodic_bcs: list both x faces of the box with the same component code: ..." | Only one face of a pair is listed, or the two have different codes; the message gives each face's attribute and code. |
| "BCs.periodic_bcs: boundary attributes a and b both lie on the x minimum face of the box but have different component codes (c and d)" | Two attributes of one face are listed with different codes; give a face one code. |
| "`BCs.velocity_gradient_bcs` has n table(s) but there are m update step(s)" | Give one `[[BCs.velocity_gradient_bcs]]` table (and one `[[BCs.velocity_bcs]]` table, if any) per entry of `[BCs.time_info] cycles`. |
| "BCs.velocity_bcs ... fixes velocity component 3 (z), which is periodic on that face" | A `velocity_bcs` table fixes a periodic component; make that component non-periodic on the pair or drop the BC. |
| "`BCs` for update step k has boundary attribute a with the ... component(s) constrained by both `velocity_bcs` (...) and `velocity_gradient_bcs` (...). A DOF may only be constrained by one BC type." | The velocity gradient table lists a face that also carries `velocity_bcs`; give it `essential_ids = []` and `essential_comps = []`. |
| Validation error "the periodic saddle-point system is indefinite; CG cannot solve it" | `"SADDLE_POINT"` with CG; use `"CONDENSED"` or GMRES / MINRES / BICGSTAB. |
| Validation error on `AMGF` | It needs `"SADDLE_POINT"`, `FULL` and MFEM with SuperLU_DIST; with `rtmodel = "GPU"`, a SuperLU_DIST built with GPU support. |
| `avg_def_grad_global.txt` differs from Πₖ (I + dtₖ L̄) in a periodic column | That file averages F over the current volume: it equals F̄ only up to the covariance of F with det F (a few 1e-6 with B-bar at p = 2). Use `periodic_diagnostics`: F̄ and η_F (reference-volume average) are exact. |
| η_C, η_F, η_HM or η_S far above the values of [the periodic diagnostics](#is-the-result-right-the-periodic-diagnostics) | See "What the numbers tell you" there. |
| `RigidModeCorrection: a coarse mode without energy (the operator is not positive definite on the selected DOFs)` | The tangent lost positive definiteness at a far Newton iterate (seen when plain NR walked away on a hard plastic step); try `"NRLS"` or a smaller first step. |
| Many Krylov iterations with `FULL` on the saddle-point path | Use `"CONDENSED"` with CG + AMG, or check `periodic_augmentation` (0 turns the augmentation off). |

## Limits and known open items

**Not supported:**
- Boxes that are not aligned with the coordinate axes, and RVEs that are not boxes.
- Fluctuation-only formulations, uniform-traction boundary conditions, and stabilized
  multipliers (theory §9.3 R3); the theory manual describes them, the code does not implement
  them.
- Restart on a different number of ranks (as for every restart).
- Driving L̄ from a target macroscopic stress (mixed stress / strain control).

**Performance and memory** (from the scaling study on one workstation, 1 to 12 ranks and up
to 128 oversubscribed ranks; not yet measured on a large machine; restart was tested bitwise on
up to 8 ranks, 2 on a GPU):
- The periodic objects added 1.6 % to 4 % to the peak memory of the same run without periodic
  BCs on the CPU; with `FULL` the condensed path's peak was lower than the non-periodic one,
  since the condensed matrix takes the place of K.
- Messages and bytes per rank and per Krylov iteration grew less than twofold from 16 to 128
  ranks. The constraint products exchange data only with the ranks that own face partners;
  BoomerAMG's coarse levels talk to many more ranks, with or without periodic BCs.
- The constraint, its integrals and the multipliers are proportional to the rank's share of the
  boundary (a rank without a periodic face holds none). The operator's work vectors, the
  condensed solver's (5 to 10) or the saddle-point preconditioner's (2) work vectors and the
  rigid-mode correction (13 velocity-sized vectors) are proportional to the rank's velocity DOFs,
  on every rank, including ranks without a periodic face; the condensation's non-mortar masks
  and diagonal exist only on ranks with non-mortar DOFs.
- The rigid-mode correction's reductions per Krylov iteration are a larger share of a cheap
  EA + Jacobi iteration than of an AMG iteration; how they behave on a large machine has not been
  measured.

**Open items:**
- Order p ≥ 3 on non-matching periodic faces converges below the optimal rate (H1 error about
  h^2 instead of h^p), from an error in a band along the box edges, where the edge ties stay
  linear (theory §9.7, "Convergence"). Matching faces (p = 1-4 measured) and non-matching faces at p ≤ 2
  converge at the optimal rates.
- `FULL` + `AMG` on a GPU needs more Krylov iterations than on the CPU (above).
- Tested on NVIDIA GPUs (CUDA) only, not on AMD GPUs (HIP).

## References

The mathematics and its sources are in the theory manual, §18. The works this guide refers to
directly:

- Wohlmuth, B. I. (2000). A mortar finite element method using dual spaces for the Lagrange
  multiplier. *SIAM Journal on Numerical Analysis* 38(3), 989–1012.
  doi:10.1137/S0036142999350929. (The dual multiplier basis.)
- Miehe, C. (2003). Computational micro-to-macro transitions for discretized micro-structures of
  heterogeneous materials at finite strains based on the minimization of averaged incremental
  energy. *Computer Methods in Applied Mechanics and Engineering* 192(5–6), 559–591.
  doi:10.1016/S0045-7825(02)00564-9. (Periodic boundary conditions in computational
  homogenization.)
- Rodrigues Lopes, I. A., Ferreira, B. P. & Andrade Pires, F. M. (2021). On the efficient
  enforcement of uniform traction and mortar periodic boundary conditions in computational
  homogenisation. *Computer Methods in Applied Mechanics and Engineering* 384, 113930.
  doi:10.1016/j.cma.2021.113930. (Mortar periodic boundary conditions; the total-velocity
  convention.)
- Benzi, M., Golub, G. H. & Liesen, J. (2005). Numerical solution of saddle point problems.
  *Acta Numerica* 14, 1–137. doi:10.1017/S0962492904000212. (Saddle-point solvers, the
  null-space method behind the condensed formulation.)
- Tang, J. M., Nabben, R., Vuik, C. & Erlangga, Y. A. (2009). Comparison of two-level
  preconditioners derived from deflation, domain decomposition and multigrid methods. *Journal
  of Scientific Computing* 39(3), 340–370. doi:10.1007/s10915-009-9272-6. (The rigid-mode
  correction.)
- Petrides, S., Hartland, T., Kolev, T., Lee, C. S., Puso, M., Solberg, J., Chin, E. B.,
  Wang, J. & Petra, C. (2025). Algebraic multigrid with filtering: an efficient preconditioner
  for interior point methods in large-scale contact mechanics optimization. arXiv:2505.18576.
  (AMGF.)
- Nocedal, J. & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.). Springer.
  doi:10.1007/978-0-387-40065-5. (Trust-region methods.)
