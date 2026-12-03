# ExaConstit Developer's Guide

## Table of Contents
1. [Introduction](#introduction)
2. [Prerequisites](#prerequisites)
3. [Installation](#installation)
4. [Dependency Version Compatibility](#dependency-version-compatibility)
5. [Codebase Overview](#codebase-overview)
6. [Source Directory Structure](#source-directory-structure)
7. [Key Components](#key-components)
8. [Configuration System](#configuration-system)
9. [Advanced Solver Configuration](#advanced-solver-configuration)
10. [Building and Testing](#building-and-testing)
11. [Development Workflow](#development-workflow)
12. [UMAT Development Resources](#umat-development-resources)
13. [Contributing Guidelines](#contributing-guidelines)

## Introduction

ExaConstit is a high-performance, velocity-based, updated Lagrangian finite element code for nonlinear solid mechanics problems with a focus on micromechanics modeling. Built on the MFEM library, it specializes in crystal plasticity simulations and bulk constitutive property determination for polycrystalline materials.

**Key Features:**
- Velocity-based updated Lagrangian formulation
- Crystal plasticity and micromechanics modeling
- GPU acceleration with CUDA/HIP support
- MPI parallelization for HPC systems
- Integration with ExaCMech material library
- UMAT interface support
- Advanced post-processing capabilities

## Prerequisites

### Required Knowledge
- **C++17**: Modern C++ standards and best practices
- **Finite Element Method (FEM)**: Theory and implementation
- **Solid Mechanics**: Nonlinear mechanics, crystal plasticity
- **Numerical Methods**: Newton-Raphson, Krylov iterative solvers
- **Parallel Computing**: MPI, OpenMP, GPU programming concepts

### System Requirements
- C++17 compatible compiler (GCC 7+, Clang 5+, Intel 19+)
- MPI implementation (OpenMPI, MPICH, Intel MPI)
- CMake 3.24 or higher
- Git for version control

## Installation

### Quick Start
For detailed installation instructions, refer to the build scripts in `scripts/install/`:

- **Linux/Unix (Intel CPU)**: `scripts/install/unix_cpu_intel_install.sh`
- **macOS (CPU)**: `scripts/install/unix_cpu_mac_install.sh`
- **GPU (CUDA)**: `scripts/install/unix_gpu_cuda_install.sh`
- **GPU (HIP/AMD)**: `scripts/install/unix_gpu_hip_install.sh`

### Dependencies

**Core Dependencies:**
- **MFEM** (v4.9+, ExaConstit fork): Finite element library with parallel/GPU support
- **ExaCMech** (v0.4.3+): Crystal plasticity constitutive model library
- **RAJA** (≥2025.12.x): Performance portability framework
- **UMPIRE** (≥2025.12.x): (GPU-only) Performance portability framework
- **CHAI** (≥2025.12.x): (GPU-only) Performance portability framework
- **BLT**: LLNL build system
- **SNLS**: Nonlinear solver library
- **Axom** (with Sidre, Conduit and HDF5): Checkpoint/restart support and the polygon clipping of periodic BCs; `-DAXOM_DIR=<axom install>/lib/cmake` (see `doc/restart.md`)

**Optional Dependencies:**
- **ADIOS2**: (MFEM-based) High-performance I/O for visualization
- **Caliper**: Performance profiling

### Basic Build Process
```bash
git submodule init && git submodule update

# Create build directory
mkdir build && cd build

# Configure
cmake .. \
  -DENABLE_MPI=ON \
  -DENABLE_FORTRAN=OFF \
  -DMFEM_DIR=${MFEM_INSTALL_DIR} \
  -DECMECH_DIR=${EXACMECH_INSTALL_DIR} \
  -DRAJA_DIR=${RAJA_INSTALL_DIR} \
  -DSNLS_DIR=${SNLS_INSTALL_DIR}

# Build
make -j 4
```

## Dependency Version Compatibility

### **MFEM Requirements**
ExaConstit requires a specific MFEM development branch with ExaConstit-specific features:

#### **Current Requirements**
- **Repository**: https://github.com/rcarson3/mfem.git
- **Branch**: `new_perf_updates` on this development branch; `exaconstit-dev` for releases
- **Version Dependencies**:
  - **Development (`new_perf_updates`)**: needs the MFEM fork's `new_perf_updates` branch (FULL
    assembly of vector nonlinear forms, the node-block EA gradient and the PA gradient through
    the element restriction); its hash will be listed here once it is merged into
    `exaconstit-dev`. It is based on `exaconstit-latest` (MFEM v4.10), which the microstructure
    generator needs.
  - **v0.10.1**: Compatible with MFEM hash `74ded90191cacabfa294b974e7d69d11ea84d364` (MFEM v4.9.1 based)
  - **v0.10.0**: Compatible with MFEM hash `74ded90191cacabfa294b974e7d69d11ea84d364` (MFEM v4.9.1 based)
  - **v0.9.0**: Compatible with MFEM hashes `a6bb7b7c2717e991b52ad72460f212f7aec1173e`
  - **v0.8.0**: Compatible with MFEM hashes `31b42daa3cdddeff04ce3f59befa769b262facd7` or `29a8e15382682babe0f5c993211caa3008e1ec96`
  - **v0.7.0**: Compatible with MFEM hash `78a95570971c5278d6838461da6b66950baea641`
  - **v0.6.0**: Compatible with MFEM hash `1b31e07cbdc564442a18cfca2c8d5a4b037613f0`
  - **v0.5.0**: Required MFEM hash `5ebca1fc463484117c0070a530855f8cbc4d619e`

#### **MFEM Build Requirements**
```bash
# Required dependencies for MFEM
cmake .. \
  -DMFEM_USE_MPI=ON \
  -DMFEM_USE_METIS_5=ON \
  -DMFEM_USE_HYPRE=ON \    # v3.1.0 tested
  -DMFEM_USE_RAJA=ON \     # v2025.12.x+
  -DMFEM_USE_ADIOS2=ON \   # Optional: high-performance I/O
  -DMFEM_USE_CONDUIT=ON \  # Optional: Conduit visualization output; needs CONDUIT_DIR, HDF5_DIR
  -DMFEM_USE_ZLIB=ON \     # Optional: compressed mesh support
  -DMFEM_USE_SUPERLU=ON    # Optional: the AMGF preconditioner of periodic BCs; SuperLU_DIST
                           # without ParMETIS works (AMGF orders with minimum degree); GPU
                           # runs need SuperLU_DIST built with TPL_ENABLE_CUDALIB (or HIPLIB)
```

**SuperLU_DIST with GPU support**: AMGF with the `GPU` rtmodel needs the MFEM fork commit that value-initializes `SuperLUSolver`'s solve structure (`[Claude] Value-initialize SuperLUSolver's solve structure`, on the fork's `periodic_bcs` branch that the install scripts fetch). Without it, a GPU build of SuperLU_DIST (9.1.0 checked) frees uninitialized device pointers at every refactorization, and the next MFEM kernel launch aborts with a CUDA "invalid argument" error. ExaConstit detects a GPU build of SuperLU_DIST from `HAVE_CUDA` / `HAVE_HIP` in its `superlu_dist_config.h`; such a build also factors on the GPU in `CPU` rtmodel runs (set `SUPERLU_ACC_OFFLOAD=0` to keep it on the host). SuperLU_DIST's triangular solves, done at every AMGF application, stay on the host unless the environment sets `SUPERLU_ACC_SOLVE=1`, which moves them to the GPU as well.

**`SUPERLU_ACC_SOLVE=1`** (a SuperLU_DIST environment variable, for AMGF with the `GPU` rtmodel): the triangular solves of the AMGF subspace then run on the GPU, which makes each subspace solve faster. The GPU triangular solves round differently, so GMRES takes about a quarter more Krylov iterations; the converged answer is the same. ExaConstit does not set it; set it in the environment or the job script to use it.

**Conduit**: MFEM's Conduit visualization output (`[Visualizations] conduit = true`) needs the fork commit that makes `ConduitDataCollection` compile with the fork's shared quadrature spaces and write ranks without elements (`[Claude] Build ConduitDataCollection again and let it write ranks without elements`); `74ded90191cacabfa294b974e7d69d11ea84d364` and `733857e0292c167f63702bff1c23a63d0ac7cf9e` predate it and do not compile with `MFEM_USE_CONDUIT=ON`. Conduit is optional for MFEM: without it, ExaConstit still builds, and runs skip `conduit = true` with a note.

**Note**: Future releases will integrate these changes into MFEM master branch, eliminating the need for the development fork.

### **ExaCMech Version Requirements**
- **Repository**: https://github.com/LLNL/ExaCMech.git
- **Version**: the `expt/carson16/no_team` branches of ExaCMech and SNLS on this development branch
  (install scripts and CI; the regression baselines were made with them). v0.10.x used the
  ExaCMech `v0.4.3` and SNLS `v0.4.4` tags.
- **SNLS Dependency**: https://github.com/LLNL/SNLS.git

### **RAJA Portability Suite**
For GPU builds of ExaCMech >= v0.4.3:

#### **Required Components**
- **RAJA**: Performance portability framework
- **Umpire**: Memory management
- **CHAI**: Array abstraction

#### **Version Requirements**
- **Tag**: `v2025.12.x` for all RAJA Portability Suite repositories (see `scripts/install/common/dependency_versions.sh` for the exact tags)
- **Important**: All RAJA suite components (RAJA, Umpire, CHAI) must use matching versions
- **Minimum RAJA**: v2025.12.0
- **Note**: Version mismatch between RAJA components can cause build failures or runtime errors. Umpire must be v2025.12.0 or newer, as it includes a fix (git hash 091305d8ef40aa8f2d75d684fbabeabff2e0c1fc) for a segfault at program shutdown caused by conflicts between Umpire's internal logging and our own.

### **Additional Dependencies**
- **HYPRE**: v3.1.0 tested (algebraic multigrid / various preconditioners)
- **METIS**: Version 5 (mesh partitioning)
- **ADIOS2**: Optional (high-performance parallel I/O)
- **Conduit** (with HDF5): Optional for MFEM (Conduit visualization output); also needed by Axom's Sidre (restart files)
- **ZLIB**: Optional (compressed mesh and data support)

## Codebase Overview

ExaConstit follows a modular architecture designed for extensibility and performance:

```
ExaConstit/
├── src/                   # Main source code
├── test/                  # Test cases and examples
├── scripts/               # Build scripts and utilities
├── workflows/             # Optimization and UQ workflows
└── cmake/                 # Build system configuration
```

### Design Philosophy
- **Modularity**: Clear separation of concerns between FEM operators, material models, and solvers
- **Performance**: GPU acceleration and memory-efficient algorithms
- **Extensibility**: Plugin architecture for material models and boundary conditions
- **Standards**: Modern C++17 practices and comprehensive documentation

## Source Directory Structure

The `src/` directory contains the core ExaConstit implementation organized into modular components:

### Primary Files
- **`mechanics_driver.cpp`**: Main application entry point and simulation orchestration
- **`system_driver.hpp/cpp`**: Core driver class managing the Newton-Raphson solution process
- **`userumat.h`**: Interface definitions for UMAT material model integration

### Key Directories

#### `boundary_conditions/`
**Purpose**: Boundary condition management and enforcement
- **`BCData.hpp/cpp`**: Data structures for boundary condition storage
- **`BCManager.hpp/cpp`**: Boundary condition application and management

**Key Features**:
- Dirichlet velocity and velocity gradient boundary conditions
- Time-dependent BC scaling and ramping
- Component-wise BC application for selective spatial directions
- Support for multiple BC regions with different behaviors

#### `fem_operators/`
**Purpose**: Finite element operators and integration routines
- **`mechanics_operator.hpp/cpp`**: Nonlinear mechanics operator implementation
- **`mechanics_operator_ext.hpp/cpp`**: Extended operator functionality
- **`mechanics_integrators.hpp`**: Integrator declarations (`ExaNLFIntegrator`, B-bar `ICExaNLFIntegrator`)
- **`mechanics_integrators.cpp`**: Element-by-element (legacy) residual and tangent stiffness
- **`mechanics_integrators_pa.cpp`**: Partial assembly (PA): residual, tangent action and transpose, diagonal
- **`mechanics_integrators_ea.cpp`**: Element assembly (EA) of the tangent stiffness
- **`mechanics_integrators_tensor.hpp/cpp`**: Sum factorization PA tangent action for hexahedra of order 1 and 2 (standard and B-bar)
- **`mechanics_integrators_kernels.hpp`**: Quadrature point operations shared by the PA and EA kernels

**Key Features**:
- Element assembly (EA) and partial assembly (PA) modes
- B-bar integration for near-incompressible materials
- GPU-optimized kernel implementations
- Matrix-free operator evaluation

#### `models/`
**Purpose**: Material constitutive model interface and implementations
- **`mechanics_model.hpp/cpp`**: Abstract base class `ExaModel` interface
- **`mechanics_ecmech.hpp/cpp`**: ExaCMech crystal plasticity integration
- **`mechanics_umat.hpp/cpp`**: UMAT interface implementation
- **`mechanics_multi_model.hpp/cpp`**: Multi-region material management

**Supported Models**:
- ExaCMech crystal plasticity (FCC, BCC, HCP)
- User-defined UMAT subroutines
- Multi-material region support

#### `options/`
**Purpose**: Configuration file parsing and option management
- **`option_parser_v2.hpp/cpp`**: Modern TOML-based parser
- **`option_material.cpp`**: Material configuration parsing
- **`option_mesh.cpp`**: Mesh and geometry options
- **`option_boundary_conditions.cpp`**: BC configuration parsing
- **`option_solvers.cpp`**: Linear and nonlinear solver settings
- **`option_time.cpp`**: Time-stepping parameters
- **`option_post_processing.cpp`**: Post-processing configuration
- **`option_restart.cpp`**: Checkpoint/restart configuration
- **`option_enum.cpp`**: Enumeration type conversions
- **`option_util.hpp`**: Utility functions for option parsing

**Features**:
- Backward compatibility with legacy formats
- Hierarchical configuration structure
- Comprehensive validation and error reporting

#### `periodic_bcs/`
**Purpose**: Periodic boundary conditions for RVEs, by the mortar method (user guide:
`doc/periodic_bcs.md`; theory and equations: `doc/periodic_bcs_theory.md`; namespace
`exaconstit::periodic`; how the pieces fit together: [Periodic Boundary Conditions](#periodic-boundary-conditions))
- **`periodic_box.hpp/cpp`**: Box bounds, boundary attributes to faces, face / edge / corner numbering
- **`periodicity_mask.hpp`**: Active face pairs and components, and the edge-tie, corner-pin and multiplier-drop rules derived from them
- **`periodic_surface.hpp/cpp`**: Boundary submesh, multiplier space and node maps (MFEM's own maps)
- **`mortar_pairing.hpp/cpp`**, **`sparse_exchange.hpp/cpp`**: Opposite-face element pairs from a tile rendezvous with neighbour-only messages
- **`plane_polygon.hpp/cpp`**, **`mortar_dual_basis.hpp/cpp`**: Overlap clipping (Axom) and dual multiplier bases
- **`plane_element_map.hpp`**: Map of a mortar face element in its face plane and its inverse (exact for triangles, Newton relative to the element for quadrilaterals)
- **`mortar_assembly.hpp/cpp`**, **`periodic_constraints.hpp/cpp`**: The constraint C v = g as a HypreParMatrix, corner pins, F_bar
- **`constrained_mech_operator.hpp/cpp`**, **`saddle_point_preconditioner.hpp/cpp`**: The [v; lambda] residual, its Jacobian and the saddle-point preconditioner (GMRES / MINRES)
- **`periodic_condensation.hpp/cpp`**: The default formulation: an exact Newton-step solve that condenses the non-mortar velocities, for any Krylov solver (theory §14.7)
- **`rigid_mode_correction.hpp/cpp`**: Balanced coarse correction with the rigid body modes around the condensed solve's preconditioner (theory §14.8); two reductions per application. A tangent that is not positive definite on the modes throws `std::runtime_error` from `SetOperator()`, which fails the Newton step (retried by `SystemDriver::Solve()`)
- **`condensed_mech_operator.hpp/cpp`**: The periodic residual on the constraint manifold, for the TRDOG solver, and its linear solver (theory §14.9)
- **`periodic_amgf.hpp/cpp`**: AMG with filtering for the saddle-point path (FULL assembly, `MFEM_USE_SUPERLU`; with the GPU rtmodel only when SuperLU_DIST has GPU support)
- **`periodic_warm_start.hpp/cpp`**: The warm start at a BC change (theory (13.2c)); opt-in, `[Solvers.NR] periodic_warm_start`
- **`periodic_diagnostics.hpp/cpp`**: The opt-in periodic diagnostics (theory §15, "Implementation"): the solver's part (`PeriodicSolverDiagnostics`) and the file rows (`MakePeriodicDiagnosticRows()`)
- **`block_vector_utils.hpp/cpp`**, **`hypre_matrix_utils.hpp`**: Block copies of [v; lambda] (no views; see the file for why), small hypre matrix kernels and the byte counts of the memory report. Sums of hypre matrices use `mfem::AddLowMemory()` of the ExaConstit MFEM fork (the result of `mfem::Add()` without hypre's device workspace)

**Used by**: `SystemDriver` when `[Mesh] periodicity = true`

#### `postprocessing/`
**Purpose**: Output management and field calculations
- **`postprocessing_driver.hpp/cpp`**: Main post-processing orchestration
- **`postprocessing_file_manager.hpp`**: File I/O and directory management
- **`projection_class.hpp/cpp`**: Field projection operations
- **`viz_point_map.hpp/cpp`**: Table pairing each visualization node with its source quadrature point (shared by zone and quadrature output)
- **`volume_statistics.hpp/cpp`**: Volume-weighted statistics and histograms of a quantity per region, and their exact combination over regions
- **`postprocessing_hdf5_file.hpp/cpp`**: The single HDF5 file of `output_format = "hdf5"` (Conduit relay): rows queued on every rank, gathered to rank 0 and appended at the end of each update; cut back to the checkpoint on restart. `PostProcessingFileManager::WriteVolumeAverage()` / `WriteSurfaceQuantity()` route rows there, so new outputs written through them appear in the file with no extra code
- **`mechanics_lightup.hpp/cpp`**: Lattice strain calculations

**Capabilities**:
- Volume-averaged stress/strain/deformation gradient
- Lattice strain calculations for diffraction experiments
- Visualization output (VisIt, ParaView, Conduit, ADIOS2)
- Structured output file organization

#### `sim_state/`
**Purpose**: Simulation state management and field storage
- **`simulation_state.hpp/cpp`**: Central state container class
- **`restart_checkpoint.hpp/cpp`**: Writing checkpoints and restarting from them (requires Axom; see `doc/restart.md`)
- **`exa_sidre_parmesh.hpp/cpp`**: Writing and rebuilding the parallel mesh for checkpoints
- **`microstructure_hook.hpp/cpp`**: The `[Mesh.Microstructure]` hook: runs the microstructure generator in memory on mechanics' own mesh and hands the grains, orientations and region map to `SimulationState`

**Manages**:
- Finite element spaces and mesh data
- Solution vectors (displacement, velocity)
- Material properties and state variables
- Time-stepping information

#### `solvers/`
**Purpose**: Linear and nonlinear solver implementations
- **`mechanics_solver.hpp/cpp`**: Newton-Raphson solver and variants

**Features**:
- Standard Newton-Raphson
- Newton with line search
- Adaptive step size control
- Device-aware implementations

#### `umat_tests/`
**Purpose**: Example UMAT implementations for testing
- **`umat.f`**: Example Fortran UMAT implementation
- **`umat.cxx`**: Example C++ UMAT implementation
- **`userumat.cxx`**: UMAT loader example
- **`userumat.h`**: UMAT interface definitions

#### `utilities/`
**Purpose**: Helper functions and utility classes
- **`mechanics_log.hpp`**: Logging and performance monitoring
- **`memory_report.hpp/cpp`**: The per-rank memory report of performance runs (see [Memory Report](#memory-report))
- **`unified_logger.hpp/cpp`**: Unified logging system for all components
- **`mechanics_kernels.hpp/cpp`**: Computational kernels for mechanics operations
- **`assembly_ops.hpp`**: Assembly operation utilities
- **`rotations.hpp`**: Rotation and orientation utilities
- **`strain_measures.hpp`**: Strain computation utilities
- **`dynamic_umat_loader.hpp/cpp`**: Runtime UMAT library loading

**Provides**:
- Performance profiling integration
- Mathematical operations for mechanics
- Debugging and diagnostic tools
- Dynamic loading of user material models

#### `mfem_expt/`
**Purpose**: MFEM extensions and experimental features
- **`partial_qspace.hpp/cpp`**: Partial quadrature space implementations
- **`partial_qfunc.hpp/cpp`**: Partial quadrature function utilities

**Features**:
- Experimental finite element enhancements
- Performance optimizations for specific use cases
- Research and development components

#### `microstructure/`
**Purpose**: The microstructure generator: places grain seeds in any hex or tet mesh (curved ones included), assigns every element a grain, orientations and regions, and optionally moves the nodes so the element faces follow the grain boundaries. It is used both by the standalone tool `bin/microstructure_generator` and by the `[Mesh.Microstructure]` hook in `sim_state/`. Built when `ENABLE_MICROSTRUCTURE=ON` (the default; requires Axom).
- **`microstructure_driver.hpp/cpp`**: `GenerateMicrostructure`, the entry point shared by the tool and the hook
- **`microstructure_options.hpp/cpp`**: The generator options and their validation; the user reference is `src/microstructure_options.toml`
- **`seeding/`**: Seed placement (random, minimum distance, Johnson-Mehl nucleation, seed tables, regions of interest) and the partition-independent element and point searches
- **`labeling/`**: Grain labels per element: Voronoi and Laguerre cells, voxel maps, distances along the material (connected and geodesic modes) and fragment cleanup
- **`morphology/`**: Lloyd relaxation and the weight fit that matches target grain sizes
- **`conformal/`**: Label repair and the node fit that makes element faces follow grain boundaries
- **`geometry/`, `mesh/`, `io/`, `orientation/`, `regions/`, `util/`**: Seed search index and distance metrics; mesh adjacency, masks and sampling; file readers and writers; orientation and region assignment; random numbers and collective error helpers
- **`tools/microstructure_generator.cpp`**: The standalone tool

**Rules for changes**:
- Results must not depend on the number of MPI ranks or on the partition: every choice is made by a partition-independent key (element or vertex key) with ties broken by the smallest key, and the tests compare runs on different rank counts.
- The user guide with pictures, theory and file formats is `doc/microstructure.md`; every option is described in `src/microstructure_options.toml`, and `test_options` checks that file against the defaults in `microstructure_options.hpp`. The code map, the rules for changes, algorithm details and the test suite are in `doc/microstructure_developers.md`.
- The Python converters for measured and simulated data (HEXRD, MIDAS, ExaCA, SPPARKS) are in `scripts/microstructure/`.

### Organization Principles
- **Modular Design**: Clear separation between components
- **Header/Implementation Pairs**: Consistent `.hpp/.cpp` organization
- **Device Portability**: GPU-aware implementations throughout
- **Template Usage**: Modern C++17 templates for performance
- **Namespace Structure**: `exaconstit::` for internal components

### Device Kernels and nvcc
`mfem::forall`, `mfem::reduce` and RAJA kernels take `__host__ __device__` lambdas, which nvcc
compiles as extended lambdas. nvcc restricts where they may appear, and some breaches compile but
fail at run time, so follow these rules in every build, CPU-only ones included:
- **No device lambda in a private or protected member function, or in any member of a private
  nested class.** nvcc refuses to compile it. Put the kernel in a file-local helper (an anonymous
  namespace in the `.cpp`) and call it from the member.
- **No device lambda in an inline non-template function in a header.** It compiles, but nvcc keeps
  the lambda's host stub in file-local statics, so the copy the linker keeps from one translation
  unit can call a null pointer in another (a crash at the first launch). Define such a function in
  a `.cpp` instead. Templates are not affected.
- **Types named in a device lambda's parameter list must be public**, e.g. the value type of an
  `mfem::reduce`, even when they are an implementation detail of a class.

## Key Components

### SystemDriver Class
The `SystemDriver` class orchestrates the entire simulation workflow, managing the Newton-Raphson solution process and coordinating between components.

**Responsibilities**:
- Newton-Raphson nonlinear solution management
- Linear solver and preconditioner setup
- Boundary condition enforcement and updates
- Material model coordination
- Solution advancement

**Key Methods**:
```cpp
void SystemDriver::Solve();           // Main Newton-Raphson solution
void SystemDriver::SolveInit();       // Initial corrector step for BC changes
void SystemDriver::UpdateEssBdr();    // Update essential boundary conditions
void SystemDriver::UpdateVelocity();  // Apply velocity boundary conditions
void SystemDriver::UpdateModel();     // Update material models after convergence
```

### Memory Report
In a performance run, `SystemDriver::ReportMemory()` prints once, after the first converged
step, a table of the memory each rank holds (min / mean / max over the ranks, in MiB): elements
and velocity true DOFs; the mesh (an estimate from its entity counts, as MFEM keeps no total),
the finite element spaces and the nodal fields; the material state variables and the other
quadrature-point data (`SimulationState::MemoryBytes()`); the element matrices (EA, FULL), the
assembled matrices (FULL), the integrator's arrays and the operator's work vectors
(`NonlinearMechOperator::MemoryBytes()`); the Newton work vectors, the Krylov work vectors (an
estimate from the solver type and the operator size) and the preconditioner (the EA / PA Jacobi
smoother or the BoomerAMG hierarchy; "not counted" for the other hypre preconditioners and
AMGF); the periodic objects when present; the peak resident memory and, on a GPU run, the device
memory in use (`cudaMemGetInfo()` / `hipMemGetInfo()`, the whole GPU).

**When it prints**: only when ExaConstit is built with Caliper (`-DENABLE_CALIPER=ON`) and
Caliper is running, that is when at least one Caliper channel is active
(`exaconstit::memory::CaliperIsRunning()`). ExaConstit creates no channel itself, so this means
the user configured Caliper for the run, for example `CALI_CONFIG=runtime-report mpirun -np 4
mechanics -opt deck.toml` (or `CALI_SERVICES_ENABLE`, or a `caliper.config` file). Otherwise
nothing is counted, reduced or printed. The report costs two `MPI_Reduce` calls of one small
array and runs in the Caliper region `system_driver_memory_report`.

**Extending it**: the generic helpers (byte counts of vectors, sparse and hypre matrices and a
BoomerAMG hierarchy, the mesh and space estimates, the peak resident and device memory, and the
`MemoryReport` table) are in `src/utilities/memory_report.hpp`. A class that holds a large array
counts it in its `MemoryBytes()`, and `ReportMemory()` adds a line for it. Not counted today:
the material models' own work arrays (ExaCMech and UMAT scratch), the quadrature spaces' index
arrays, the post-processing data, and MPI and hypre internal buffers. Tests:
`test_memory_report_np*` (the helpers and the rule) and, in Caliper builds,
`test_memory_report_caliper_on` / `_off` (one step of `voce_ea.toml` with and without
`CALI_CONFIG`).

### NonlinearMechOperator Class
The finite element operator extending MFEM's NonlinearForm that provides:
- Residual evaluation for Newton-Raphson iterations
- Jacobian computation and assembly
- Essential DOF management
- Support for different assembly strategies (PA/EA/FULL)

### SimulationState Class
Central container managing all simulation data and providing unified access to:
- Mesh and finite element spaces
- Solution fields (velocity, displacement)
- Material properties and state variables
- Quadrature functions for field data
- Time-stepping information

### Material Model Interface
Base class `ExaModel` defines the constitutive model interface:
```cpp
// Main execution method for material model computations
virtual void ModelSetup(nqpts, nelems, space_dim, nnodes, 
                       jacobian, loc_grad, vel) = 0;

// Update state variables after converged solution
virtual void UpdateModelVars() = 0;

// Get material properties for this region
const std::vector<double>& GetMaterialProperties() const;
```

### MultiExaModel Class
Manages multiple material regions within a single simulation:
- Coordinates material model execution across regions
- Routes region-specific data from SimulationState
- Handles heterogeneous material configurations

### PostProcessingDriver Class
Manages all output and post-processing operations:
- Volume averaging calculations (stress, strain, etc.)
- Field projections for visualization
- File output management
- Support for VisIt, ParaView, and ADIOS2

### BCManager Class
Singleton pattern manager for boundary conditions:
- Tracks time-dependent boundary condition changes
- Manages multiple BC types (velocity, velocity gradient)
- Provides BC data to SystemDriver and operators

### Periodic Boundary Conditions
`SystemDriver` owns the periodic objects when `[Mesh] periodicity = true` (code in
`src/periodic_bcs/`, theory in `doc/periodic_bcs_theory.md`, user guide in
`doc/periodic_bcs.md`). The unknowns of the Newton solve become [v; lambda], the velocity
and one multiplier per constraint row.

**Setup** (`SystemDriver::SetupPeriodic()`, once, host only):
1. `PeriodicConstraints` builds the `PeriodicBox` (bounds and attribute-to-face map from the
   reference coordinates), the `PeriodicSurface` (the boundary `ParSubMesh`, the multiplier
   space, the LOR boundary at p >= 2 and MFEM's index maps), pairs every non-mortar element with
   the mortar elements it overlaps (`PairMortarElements()`: a tile rendezvous over
   `SparseExchange()`), integrates once (`IntegrateSurface()`, kept as `SurfaceIntegrals`) and
   assembles C_e and C_c as `HypreParMatrix` objects for the active `PeriodicityMask`.
2. `ConstrainedMechOperator` wraps `NonlinearMechOperator` into the residual on [v; lambda];
   its gradient is a `SaddlePointJacobian`.
3. The linear solver: `CondensedSaddlePointSolver` (default, `periodic_formulation =
   "CONDENSED"`), which replaces Newton's linear solver; or `SaddlePointPreconditioner`
   (`"SADDLE_POINT"`) around the user's Krylov solver, optionally with `PeriodicAMGF`. Both wrap
   their preconditioner in a `RigidModeCorrection`. With TRDOG, `CondensedMechOperator` and
   `CondensedStepSolver` replace the Newton operator and its linear solver.
4. With FULL assembly the mechanics operator defers its assembly (`DeferredGradient`): only the
   matrix the periodic solver preconditions with is assembled, never K as well.

**Per step**: `Solve()` sets g = C (Lbar F_bar X) from the exact F_bar of the corners
(`PeriodicRightHandSide()`), then runs Newton on [v; lambda]. A step that changes the BCs
starts cold by default (`SolveInit()` returns at once). With `[Solvers.NR] periodic_warm_start =
true` it starts with `SolveInit()`, which calls `SolvePeriodicWarmStart()` (if that solve
throws on any rank, every rank keeps the cold start); if the warm-started attempt fails,
`Solve()` retries the step once at the same dt with a cold start (`RestartCycle()`, the step's
boundary values, `m_lambda_before_corrector`) before the dt-cut retries, and prints which start
converged. A new `[[BCs.periodic_bcs]]`
entry or new `velocity_bcs` DOFs go through `UpdatePeriodicBCs()`, which re-assembles C from
the kept integrals and carries lambda over to the rows that remain. In a performance run (see
[Memory Report](#memory-report)), `AddPeriodicMemoryLines()` adds the periodic objects to the
memory report.

**Periodic diagnostics** (`[PostProcessing.volume_averages] periodic_diagnostics = true`, off by
default; user guide `doc/periodic_bcs.md`, "Is the result right?"): `mechanics_driver.cpp` hands
`PostProcessingDriver::SetPeriodicDiagnosticsSource()` a callback to
`SystemDriver::ComputePeriodicDiagnostics()`. At volume-average output steps (and visualization
steps, for the `Fluctuation Velocity` field) `PostProcessingDriver::UpdatePeriodicDiagnostics()`
asks the solver for its part (C v - g, F_bar and its rate, v . f_int from
`NonlinearMechOperator::ComputeInternalForce()`, the first moment of the boundary forces), adds the
current-volume stress average and the reference-volume F average, and writes the rows of
`MakePeriodicDiagnosticRows()` through `PostProcessingFileManager::WriteVolumeAverage()` (calc
types `periodic_consistency`, `periodic_macro_F`, `periodic_hill_mandel`,
`periodic_multiplier_stress`; column names in `GetVolumeAverageColumnNames()`). Nothing runs when
the option is off; nothing is kept between steps (no restart state). A new diagnostic: add its
solver-side numbers to `PeriodicSolverDiagnostics`, its definition and column to
`MakePeriodicDiagnosticRows()` and the file manager, a check to
`test/periodic_bcs/check_periodic_diagnostics.py`, and its meaning to the user guide's table.

**Extending it:**
- *A new preconditioner* reaches the periodic solvers as `J_prec`, like any other: the condensed
  solver applies it to the assembled condensed matrix (FULL), the saddle-point preconditioner to
  K_gamma. EA / PA get their Jacobi or block Jacobi from the condensation itself
  (`CondensedSaddlePointSolver::CondensedDiagonal()`). Add any refusal to
  `ExaOptions::validate_periodic_bcs()`, with a `test_periodic_refuses_<case>` test (the
  `_refuse_cases` list in `test/periodic_bcs/CMakeLists.txt`).
- *A new face geometry* needs its linear element in `LinearFaceElement()`
  (`plane_element_map.hpp`), its edges in `LinearElementEdges()` and the surface code's element
  lists; *a new order* only needs order-p shape functions with non-negative integrals (checked at
  setup) and a patch test.
- *A new rule on which DOFs are tied* belongs in `PeriodicityMask`; everything downstream reads
  it from there.
- Keep the theory manual's section numbers in comments current, and derive any new numerics in
  the comments, with the theory's symbols.

**Rules every periodic change follows** (they are meant to keep the code scaling to thousands
of ranks; scaling has been measured up to 128 oversubscribed ranks on one workstation so far,
and the `PeriodicScaling.*` tests check the rules at test size):
- **No global-sized containers.** Nothing on a rank is sized by the global boundary, the global
  mesh or the number of ranks. Containers are sized by the rank's boundary entities, its velocity
  DOFs or its neighbour count, and each member's doxygen says which.
- **No collectives with large payloads.** Only `Allreduce`s of a few numbers, and point-to-point
  exchanges with the ranks that actually share data (`SparseExchange()`, the non-blocking
  consensus exchange of Hoefler, Siebert & Lumsdaine 2010).
- **Ranks without a periodic face hold empty periodic objects** and do no periodic work beyond
  the collectives they must join. Recorded exceptions: the rigid-mode correction's 13
  velocity-sized vectors (T, A T and a work vector) and its two reductions per Krylov iteration
  (theory §14.8); and the work vectors of the solve that replaces
  Newton's linear solve on every rank. `CondensedSaddlePointSolver` holds its five `Mult()`
  vectors (sized at the first call: an object that only runs `SolveCondensed()` holds none),
  plus for EA / PA the condensed diagonal or node blocks and the
  condensed operator's two vectors; its non-mortar mask, `Pi_nm Delta` and block-Jacobi masks
  are empty on a rank without non-mortar DOFs, and diag(K_e) is a setup temporary.
  `SaddlePointPreconditioner` holds two velocity-sized work vectors, and `SaddlePointJacobian`
  sizes its block copies at its first `Mult()` (only the saddle-point Krylov solve applies it).
- **Setup is local** (work proportional to the rank's boundary elements and their partners), and
  scratch such as the partner copies is freed once the integrals exist. Nothing is rebuilt per
  step except at a change of the periodic BCs.
- **Memory is reported.** A new member that holds data gets counted in its class's
  `MemoryBytes()` (use `VectorBytes()` / `MatrixBytes()` from `hypre_matrix_utils.hpp`), and a
  new class in `SystemDriver::AddPeriodicMemoryLines()`. The budget is 10 % of the peak memory of
  the same run without periodic BCs, on the host and on the device.
- **Host setup, device iterations.** Setup runs on the host; everything per Krylov or Newton
  iteration runs on the device (RAJA views or `mfem::Reshape` in kernels). Arrays used on both
  sides are read on the host through `HostRead()`. `test_periodic_unit_debug_np1` runs every
  periodic unit test on MFEM's debug device, which catches host/device validity bugs without a
  GPU.
- **Restart.** State that carries from one step to the next and is not rebuilt from the restored
  mesh and options goes through `SimulationState::SetSolverCheckpointVector()` (today only the
  multipliers) and is listed in the doxygen of `SystemDriver::RestoreSolverState()`; see
  [Keeping New State Restartable](#keeping-new-state-restartable). A checkpoint's periodic state
  must be rejected on every rank when it does not match the rebuilt constraint rows.
- Caliper regions in `src/periodic_bcs/` are named `periodic_*`; the driver's are
  `system_driver_periodic_setup` and `system_driver_periodic_restore`.

**Tests** (`test/periodic_bcs/`, all in the default suite; `ctest -R periodic`): gtest suites
per class (box, dual basis, plane map, pairing, assembly, constraints, rigid-mode correction,
sparse exchange, matrix helpers, scaling) at 1 to 6 ranks; patch tests of the whole saddle-point
system on hex and tet meshes, matching and non-matching, order 1 to 3; the regression decks
`periodic_*` with their derived solver variants, each checked against a stored average stress,
between 1 and 2 ranks, and for <F> = (I + dt Lbar)^n; the option refusals; and the periodic
restart tests (`doc/restart.md`). GPU builds add device runs of the unit suites and a set of
decks.

## Configuration System

ExaConstit uses TOML-based configuration files for all simulation parameters:

### Main Configuration File (`options.toml`)
```toml
basename = "simulation_name"
version = "0.10.1"

[Mesh]
filename = "mesh.mesh"
refine_serial = 0

[Time.Fixed]
dt = 1.0e-3
t_final = 1.0
[Solvers]
  assembly = "ea"
  [Solvers.Krylov]
    rel_tol = 1.0e-12
    abs_tol = 1.0e-30
    linear_solver = "CG"

[Materials]
# Material definitions...

[BCs]
# Boundary condition specifications...
```

### Modular Configuration
- **External material files**: `materials = ["material1.toml", "material2.toml"]`
- **Grain data files**: `grain_file = "grain.txt"`, `orientation_file = "orientations.txt"`

## Advanced Solver Configuration

### **Assembly Methods**
ExaConstit supports multiple finite element assembly strategies optimized for different hardware:

#### **Partial Assembly (PA)**
```toml
[Solvers]
assembly = "PA"
```
- **Memory efficient**: No global matrix formation
- **GPU optimized**: Ideal for GPU acceleration only for very high p-refinement
- **Matrix-free**: Jacobian actions computed on-the-fly
- **Sum factorization**: A dedicated kernel for hexahedra of order 1 and 2; other elements use
  the general kernel
- **Preconditioning**: JACOBI or BLOCK_JACOBI

#### **Element Assembly (EA)**
```toml
[Solvers]
assembly = "EA"
```
- **Element-level**: Only element matrices formed
- **Memory balanced**: minimal memory requirements for quadratic or fewer elements
- **GPU compatible**: Supports GPU execution
- **Flexibility**: Suitable for complex material models
- **Preconditioning**: JACOBI or BLOCK_JACOBI
- **Node blocks** (`ea_node_blocks = true`): once per Newton iteration the element matrices are
  summed into a sparse matrix of 3x3 node blocks, which each Krylov iteration applies instead of
  the element matrices; often faster for tetrahedra and for hexahedra of order 1


#### **Full Assembly**
```toml
[Solvers]
assembly = "FULL"
```
- **Traditional**: Complete global matrix assembly, from the same element matrices as EA
  (MFEM assembles them into a `HypreParMatrix`)
- **Preconditioning**: Full preconditioner options available on the CPU; on the GPU (hypre built
  with GPU support) JACOBI, AMG and CHEBYSHEV
- **Memory intensive**: Requires moderate memory for large problems due to sparse matrix formats
- **CPU optimized**: Best initial set-up for investigating new material models

### **Integration Schemes**

#### **Default Integration**
```toml
[Solvers]
integ_model = "DEFAULT"
```
- **Full integration**: Complete quadrature point evaluation
- **Standard**: Traditional finite element approach
- **Most materials**: Suitable for general material models

#### **B-Bar Integration**
```toml
[Solvers]
integ_model = "BBAR"
```
- **Mixed formulation**: Deviatoric fully integrated and elemental averaged volume contribution 
- **Near-incompressible**: Prevents volumetric locking
- **Advanced**: Based on Hughes-Brezzi formulation (Equation 23)
- **All assembly types**: FULL, PA and EA

### **Linear Solver Options**

#### **Krylov Methods**
```toml
[Solvers.Krylov]
linear_solver = "GMRES"    # or "cg", "minres"
rel_tol = 1.0e-6
abs_tol = 1.0e-10
max_iter = 1000
```

**Adaptive tolerance** (`adaptive_rel_tol = true`, with `max_rel_tol`): the NR and NRLS
solvers loosen the relative tolerance of each linear solve while Newton is far from converged
(Eisenstat-Walker forcing terms, `ExaNewtonSolver::UpdateLinearTolerance`), between `rel_tol`
and `max_rel_tol`. The solution meets the same Newton tolerance but is not bitwise the same as
with a fixed tolerance, so keep it off when comparing runs.

**GMRES**: General minimal residual
- **Nonsymmetric systems**: Handles general Jacobian matrices
- **Memory**: Requires restart for memory management
- **Robust**: Suitable for challenging material models

**Conjugate Gradient (CG)**: 
- **Symmetric positive definite**: Requires symmetric Jacobian
- **Memory efficient**: Minimal memory requirements
- **Fast convergence**: Optimal for appropriate problems

**MINRES**: Minimal residual for symmetric indefinite
- **Symmetric indefinite**: Handles saddle point problems
- **Specialized**: Useful for constrained problems

#### **Preconditioner Options**
```toml
[Solvers.Krylov]
preconditioner = "JACOBI"   # Assembly-dependent options
```

**Assembly-Dependent Availability:**

For **PA/EA Assembly** (limited to):
- **JACOBI**: Diagonal scaling, GPU-compatible (the default; other values fall back to it)
- **BLOCK_JACOBI**: Inverse of each node's 3x3 block, GPU-compatible

For **FULL Assembly** (all options available):
- **JACOBI**: Diagonal scaling
- **AMG**: Algebraic multigrid
- **ILU**: Incomplete LU factorization  
- **L1GS**: ℓ¹-scaled Gauss-Seidel
- **CHEBYSHEV**: Polynomial smoother
- **AMGF**: AMG with filtering, periodic BCs with the saddle-point formulation only (CPU, MFEM
  with SuperLU_DIST; see `doc/periodic_bcs.md`)

With periodic BCs (`doc/periodic_bcs.md`) the same choices apply to the condensed system, and
`AMG` uses a leaner coarsening (`SystemsBoomerAMG::SetPeriodicCoarsening()`).

**Preconditioner Details:**

**JACOBI** (Diagonal Scaling):
- **Characteristics**: Simple and fast, works everywhere but slow convergence
- **Assembly**: Works with PA, EA, and FULL
- **GPU**: Fully GPU-compatible
- **Use case**: Default for PA/EA assembly, baseline option

**BLOCK_JACOBI** (Nodal 3x3 Block Jacobi, PA/EA only):
- **Characteristics**: Inverts each node's 3x3 block of the tangent, so the coupling between a
  node's three velocity components is kept; set up once per Newton iteration (one 3x3
  inverse per node)
- **GPU**: Fully GPU-compatible
- **Use case**: When the components of a node are strongly coupled; otherwise close to JACOBI

**AMG** (Algebraic Multigrid):
- **Characteristics**: Fewer iterations but expensive setup, can fail on some problems
- **Implementation**: HYPRE BoomerAMG
- **Configuration**: Pre-tuned for 3D elasticity
- **Use case**: Large-scale problems with single materials

**ILU** (Incomplete LU Factorization):
- **Characteristics**: Good middle-ground option
- **Implementation**: HYPRE Euclid
- **Use case**: Particularly useful for multi-material systems
- **Try this**: If JACOBI convergence is too slow

**L1GS** (ℓ¹-Scaled Gauss-Seidel):
- **Characteristics**: Advanced smoother
- **Implementation**: HYPRE smoother
- **Use case**: Multi-material systems with contrasting properties
- **Try this**: When materials have very different stiffness values

**CHEBYSHEV** (Chebyshev Polynomial):
- **Characteristics**: Polynomial smoother
- **Implementation**: HYPRE smoother
- **Use case**: Problems with multiple material scales
- **Try this**: For heterogeneous material distributions

**Practical Selection Guidelines:**

For **Single Material Problems**:
- Start with JACOBI (simple, predictable)
- Try AMG if convergence is slow
- Use ILU as a reliable alternative

For **Multi-Material Systems**:
- Start with ILU (good middle-ground)
- Try L1GS for contrasting material properties
- Use CHEBYSHEV for multiple material scales
- AMG may struggle with material interfaces

**Performance Tips**:
- PA/EA assembly uses JACOBI or BLOCK_JACOBI
- If JACOBI convergence is too slow with FULL assembly, try ILU → L1GS → CHEBYSHEV
- AMG has high setup cost but fewer iterations
- Multi-material systems often benefit from experimenting with different preconditioners

### **Nonlinear Solver Configuration**

#### **Newton-Raphson Variants**
```toml
[Solvers.NR]
nonlinear_solver = "NR"           # or "NRLS"
rel_tol = 1.0e-5
abs_tol = 1.0e-10
max_iter = 25
```

**Standard Newton-Raphson**:
- **Full steps**: Always takes complete Newton step
- **Fast convergence**: Quadratic convergence near solution
- **Robustness**: May fail for poor initial guesses

**Newton with Line Search**:
- **Globalization**: Backtracking line search for robustness
- **Convergence**: Improved convergence from poor starting points
- **Cost**: Additional function evaluations per iteration

## Building and Testing

### Build Configuration Options
```bash
# Enable GPU support
-DENABLE_CUDA=ON
-DENABLE_HIP=ON

# Enable specific features
-DENABLE_CALIPER=ON

# Microstructure generator (default ON, needs Axom) and its optional strict floating point
# mode (-ffp-contract=off in its kernels, fewer CPU/GPU round-off differences)
-DENABLE_MICROSTRUCTURE=ON
-DMICROSTRUCTURE_STRICT_FP=ON

# Register the extensive (non-CI) tests, including all microstructure tests
-DEXACONSTIT_ENABLE_EXTENSIVE_TESTS=ON
```

### Running Tests
```bash
# Run example simulations
cd test/data
mpirun -np 4 ../../build/mechanics -opt example.toml
```

### Adding a C++ Test
Every test executable links all of ExaConstit and its libraries, tens of MB on the CPU and about
half a GB in GPU builds, so the C++ tests added on top of `exaconstit-dev` share one executable,
`exaconstit_tests`, instead of one each (`test_grad_oper`, the original test, keeps its own). To
add a test file:
- write gtest `TEST`s with a suite name of their own and no `main`. The shared one
  (`test/exaconstit_tests_main.cpp`) starts MPI and HYPRE and creates the process's one
  `mfem::Device` (unconfigured, which runs on the host, or configured with `--device <config>`),
  so a test never initializes or finalizes MPI or HYPRE or creates a device itself (a test that
  configures the device gets it from `exaconstit::test::Device()`);
- add the file with `exaconstit_add_test_sources(my_test.cpp)` (in `test/CMakeLists.txt` or a
  test subdirectory; unlike a bare `target_sources`, it has GPU builds compile the file as
  CUDA / HIP), and register each run with the filter of its suite:
  `blt_add_test(NAME my_test_np2 COMMAND exaconstit_tests --gtest_filter=my_suite.* NUM_MPI_TASKS 2)`.
  A filter that matches no test fails, so a renamed suite is noticed;
- read command line input (an input deck, a case name) after the gtest flags with
  `exaconstit::test::Arguments()`, and register a helper program the test needs with
  `EXACONSTIT_TEST_TOOL("name", main_function)`, run as `exaconstit_tests --tool name ...`
  (both in `test/exaconstit_tests.hpp`). A tool runs before MPI is started and initializes MPI
  itself if it needs it;
- keep the file's helpers in an anonymous namespace, since all test files share one program,
  and keep MPI or MFEM objects out of file-scope variables (they would outlive MPI).

To run one test by hand, from the build directory:
`mpirun -np 2 ./bin/exaconstit_tests --gtest_filter='my_suite.*'`.

### Long Tests
Some tests take too long for CI and are only registered when configured with
`-DEXACONSTIT_ENABLE_LONG_TESTS=ON`. They currently cover the checkpoint/restart code on real
simulations; anyone changing that code must run them locally and make sure they pass:
```bash
ctest -L long --output-on-failure
```
The microstructure tests (registered with `-DEXACONSTIT_ENABLE_EXTENSIVE_TESTS=ON`) carry the
label `microstructure`; anyone changing `src/microstructure` or the hook must run them:
```bash
ctest -L microstructure --output-on-failure
```

No test uses more MPI ranks than `EXACONSTIT_TEST_MAX_MPI_TASKS`, which defaults to the
number of logical cores detected at configure time.

GPU builds also register a GPU version of them (`test_restart_runs_gpu`; `ctest -L gpu` runs
only that one). No test uses more MPI ranks than `EXACONSTIT_TEST_MAX_MPI_TASKS`, which defaults
to the number of physical cores detected at configure time (Open MPI's default number of slots).

### Example Workflows
The `test/data/` directory contains various example cases:
- **Crystal plasticity simulations**
- **Multi-material problems**
- **Complex boundary condition examples**
- **GPU acceleration tests**

## Development Workflow

### Code Organization Best Practices
1. **Header-only utilities**: Place in `utilities/` directory
2. **New material models**: Extend `ExaModel` base class in `models/`
3. **Post-processing features**: Add to `postprocessing/` directory
4. **Configuration options**: Update corresponding `option_*.cpp` files

### Adding New Features

#### New Material Model
1. Create header/source in `models/mechanics_newmodel.hpp/cpp`
2. Inherit from `ExaModel` base class
3. Implement required virtual methods
4. Register every per-point quantity that carries history between steps with `SimulationState::AddQuadratureFunction()` (see [Keeping New State Restartable](#keeping-new-state-restartable))
5. Add configuration parsing support
6. Update `CMakeLists.txt`

#### New Boundary Condition Type
1. Extend `BCManager` class
2. Add parsing support in `option_boundary_conditions.cpp`
3. Update documentation and examples

#### User Functions
Users can add their own state variable names, initial values and post-processing quantities
without changing ExaConstit, through plain C++ functions in a shared library (see the USER
FUNCTIONS section of `src/options.toml` and `examples/user_functions`). The pieces:
- `src/utilities/user_function_loader.hpp`: the required signatures, loading through
  `DynamicFunctionLoader`, and the startup check (`CheckUserFunctions`, called from
  `mechanics_driver.cpp`) that finds each function by the compiler's symbol name for the exact
  signature.
- `MultiExaModel::RunStateVariableUserFunctions` calls the register / initialize functions;
  `PostProcessingDriver::SetupUserFunctions` sets up the post-processing ones.
- `cmake/ExaConstitConfig.cmake.in` and `cmake/ExaConstitUserLibrary.cmake`: the installed CMake
  package and `exaconstit_add_user_library()`, also used by the tests in `test/user_functions`.
When changing a signature, update the `using` aliases in `user_function_loader.hpp`, the docs in
`src/options.toml`, the example and the test library together.

#### Keeping New State Restartable
Checkpoints (`src/sim_state/restart_checkpoint.*`, described in `doc/restart.md`) save some
state automatically and some only because it is listed explicitly. Any new feature that
carries state from one step to the next must fit one of the cases below, or a restarted run
will silently continue from the wrong state.

**Quadrature point data is saved automatically if it is registered.** Every function in
SimulationState's quadrature-function registry is written and restored, whichever component
registered it; the only exception is `tangent_stiffness`, which is recomputed before use.
- Create history data with `SimulationState::AddQuadratureFunction()`. Data kept in a model's
  own `mfem::Vector` or `PartialQuadratureFunction` is not saved, and nothing warns about it.
  Scratch data recomputed every step can stay private.
- Register it while the objects are being constructed (SimulationState, SystemDriver, the
  models, PostProcessingDriver). The driver restores the checkpoint after all of them exist;
  anything registered later keeps its initial value.
- Register beginning/end-of-step pairs with `AddUpdateVariablePairNames()` as usual; the
  checkpoint then stores an identical end-of-step function as a reference to its partner.
- Data computed once in a constructor is fine if it depends only on the reference
  configuration, the mesh and the options, since a restarted run reproduces those exactly.

**Nodal data is not automatic.** Only the reference and current coordinates and the velocity
are saved; the other SimulationState grid functions are derived from them after a restart. A
new grid function of a SimulationState-owned space that carries history (an additional primal
variable, for example), whose size the restarted run knows before `RestoreFromCheckpoint()`,
must be added explicitly to `WriteNodalFields()` and to the binding in
`BindFieldsAndQuadratureFunctions()`, with a check that the rebuilt space has the same size.
Store true DOFs where possible.

**Solver state outside SimulationState** (vectors a solver owns whose layout exists only after
the solver's setup or the boundary condition replay, such as the periodic BC multipliers in
`SystemDriver`) goes through `SimulationState::SetSolverCheckpointVector()` instead: the owner
hands over its values with one key per value after every converged step, and on a restart
takes them back with `GetRestoredSolverCheckpointVector()` once its own layout is rebuilt,
mapping them by key (see `SystemDriver::RestoreSolverState()`). Every rank must set the vector,
with zero entries if it has none, so every rank file holds the same names. Keys must identify
each entry independently of how the owner orders them, and the owner must abort on every rank
if they do not match its rebuilt layout. The doxygen of `SystemDriver::RestoreSolverState()`
lists the periodic solver state that carries between steps and why the rest needs no
checkpoint.

**Only the volume mesh is saved.** Submeshes, surface meshes and other topologies built on top
of it must be rebuilt in the restarted run from the restored mesh, which is identical to the
original, local numbering included. Anything that cannot be rebuilt that way needs its own
checkpoint data.

**Test it.** `test/test_restart_e2e.cpp` compares a restarted SimulationState with the
original bitwise; add any new state to it, and run the [long tests](#long-tests) for anything
that changes what a simulation evolves.

### Performance Considerations
- **GPU kernels**: Use RAJA for performance portability
- **Memory management**: Follow MFEM memory patterns
- **MPI communication**: Minimize collective operations
- **Assembly strategy**: Choose PA vs EA based on problem size

### Debugging and Profiling
- **Caliper integration**: Built-in performance profiling
- **MFEM debugging**: Use MFEM's debugging capabilities
- **GPU debugging**: CUDA/HIP debugging tools
- **MPI debugging**: TotalView, DDT support

## UMAT Development Resources

### **Interface Requirements**
While UMAT interfaces are traditionally described using Fortran signatures, ExaConstit supports implementation in **Fortran, C++, or C**:

#### **Standard UMAT Signature** (Fortran style)
```fortran
SUBROUTINE UMAT(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
 1 RPL,DDSDDT,DRPLDE,DRPLDT,
 2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
 3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
 4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC)
```

#### **C++ Implementation Example**
```cpp
extern "C" void umat_(double* stress, double* statev, double* ddsdde,
                     double* sse, double* spd, double* scd,
                     // ... additional parameters
                     int* ndi, int* nshr, int* ntens, int* nstatv,
                     double* props, int* nprops,
                     // ... remaining parameters
                     );
```

### **UMAT Development Best Practices**

#### **Memory Management**
- **ExaConstit handles**: State variable allocation and persistence
- **UMAT responsible**: Local variable management within subroutine
- **No dynamic allocation**: Avoid malloc/new within UMAT calls

#### **Thread Safety**
- **No global variables**: UMATs must be thread-safe
- **Local computations**: All calculations using passed parameters
- **State persistence**: Only through provided state variable arrays

#### **Error Handling**
- **Convergence issues**: Set appropriate flags for Newton-Raphson
- **Material failure**: Handle through state variables or stress reduction
- **Numerical stability**: Check for divide-by-zero and overflow conditions

#### **Performance Considerations**
- **CPU execution only**: No current GPU acceleration for UMATs but might be possible in future updates
- **Vectorization**: Ensure compiler optimization is possible
- **Minimal function calls**: Reduce computational overhead within UMAT

### **Development Resources**

#### **Reference Implementations**
- **`src/umat_tests/`**: Example UMAT implementations and conversion guides
- **Template UMATs**: Starting points for custom development

#### **External Resources**
- **NJIT UMAT Collection**: https://web.njit.edu/~sac3/Software.html
- **Academic examples**: Various constitutive models available
- **License considerations**: Verify licensing before use

#### **Build System Integration**
```bash
# Compile UMAT to shared library (Fortran)
gfortran -shared -fPIC -o my_umat.so my_umat.f90

# Compile UMAT (C++)
g++ -shared -fPIC -o my_umat.so my_umat.cpp

# Compile UMAT (C)
gcc -shared -fPIC -o my_umat.so my_umat.c
```

#### **Configuration Integration**
```toml
[Materials.regions.model.UMAT]
library_path = "/path/to/my_umat.so"
num_props = 8
num_state_vars = 12
props = [
    210000.0,  # Young's modulus
    0.3,       # Poisson's ratio
    # ... additional parameters
]
```

## Contributing Guidelines

### Code Standards
- **C++17 compliance**: Use modern C++ features
- **Documentation**: Doxygen-style comments for all public interfaces
- **Testing**: Include test cases for new features
- **Performance**: Maintain GPU and MPI scalability
- **Name Formating**:
   - Function names should be in `PascalCase` for any file but those related to IO (src/options/* and src/utilities/unified_loggers.*) which are `snake_case`.
   - Class / enum names should be in `PascalCase`
   - Enum values should be `UPPER_CASE`
   - Class member variables going forward should be `snake_case` and preferably have a `m_` prefix. However, the `m_` prefix is **not** required if it makes things harder to understand. We're still converting variables over from previous in-consistent naming conventions so if you spot something that needs fixing please do so.
   - Local / function variables going forward should be `snake_case`. Like above we are slowly in the process of converting old code over to this new format so feel free to help out if you can.
   - If doing formatting changes split those into their own commits so it's easier to track changes. Additionally try to change the world all at once and do things in piece meal as it makes it easier to track down where a bug might have been introduced during renaming of things.
- **Code Formating**: We have a `.clang-format` that we make use to enfore a unified coding experience across the code base. An example of how to run the formatter is: `find src -type f \( -name "*.cpp" -o -name "*.hpp" -o -name "*.h" \) ! -path "*/TOML_Reader/*" -exec $CLANG_FORMAT -i {} +` . Note, if you see any changes in the `src/TOML_Reader` directory to revert those changes as that is a TPL that we directly include in the repo and not something we want to update unless directly bringing in the changes from its upstream repo.

### Pull Request Process
1. Fork the repository (if non-LLNL employee)
2. Create feature branch from `exaconstit-dev`
3. Implement changes with tests
4. Ensure all existing tests pass
5. Submit pull request with detailed description

### Licensing
- **BSD-3-Clause license**: All contributions must use this license
- **Third-party code**: Ensure compatible licensing for external dependencies

### Getting Help
- **Primary Developer**: Robert A. Carson (carson16@llnl.gov)
- **GitHub Issues**: Report bugs and feature requests
- **Documentation**: Refer to MFEM and ExaCMech documentation for underlying libraries

## Additional Resources

### Related Projects
- **ExaCMech**: Crystal plasticity library (https://github.com/LLNL/ExaCMech)
- **MFEM**: Finite element library (https://mfem.org)
- **ExaCA**: Cellular automata for microstructure generation

### Workflows and Applications
- **Optimization workflows**: Multi-objective genetic algorithm parameter optimization
- **UQ workflows**: Uncertainty quantification for additive manufacturing
- **Post-processing tools**: Python scripts for data analysis

### Citation
If using ExaConstit in your research, please cite:
```bibtex
@misc{ exaconstit,
title = {{ExaConstit}},
author = {Carson, Robert A. and Wopschall, Steven R. and Bramwell, Jamie A.},
abstractNote = {The principal purpose of this code is to determine bulk constitutive properties and response of polycrystalline materials. This is a nonlinear quasi-static, implicit solid mechanics code built on the MFEM library based on an updated Lagrangian formulation (velocity based). Within this context, there is flexibility in the type of constitutive model employed, with the code allowing for various UMATs to be interfaced within the code framework or for the use of the ExaCMech library. Using crystal-mechanics-based constitutive models, the code can be used, for example, to compute homogenized response behavior over a polycrystal. },
howpublished = {[Computer Software] \url{https://doi.org/10.11578/dc.20191024.2}},
url = {https://github.com/LLNL/ExaConstit},
doi = {10.11578/dc.20191024.2},
year = {2019},
month = {Aug},
annote = {
   https://www.osti.gov//servlets/purl/1571640
   https://www.osti.gov/biblio/1571640-exaconstit
}
}
```

---

This guide provides a foundation for new developers to understand and contribute to ExaConstit. For specific implementation details, refer to the extensive inline documentation throughout the codebase and the example configurations in `test/data/`.