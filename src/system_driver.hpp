#ifndef mechanics_system_driver_hpp
#define mechanics_system_driver_hpp

#include "fem_operators/mechanics_operator.hpp"
#include "models/mechanics_model.hpp"
#include "options/option_parser_v2.hpp"
#include "sim_state/simulation_state.hpp"
#include "solvers/mechanics_solver.hpp"
#include "solvers/systems_amg.hpp"
#include "utilities/memory_report.hpp"

#include "mfem.hpp"

#include <memory>

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/condensed_mech_operator.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"
#include "periodic_bcs/periodic_amgf.hpp"
#include "periodic_bcs/periodic_condensation.hpp"
#include "periodic_bcs/periodic_constraints.hpp"
#include "periodic_bcs/periodic_diagnostics.hpp"
#include "periodic_bcs/periodic_warm_start.hpp"
#include "periodic_bcs/saddle_point_preconditioner.hpp"
/**
 * @brief Primary driver class for ExaConstit's velocity-based finite element simulations.
 *
 * SystemDriver orchestrates the entire nonlinear mechanics simulation workflow for ExaConstit,
 * implementing a velocity-based, updated Lagrangian finite element framework for solid mechanics
 * problems with emphasis on crystal plasticity and micromechanics modeling. The class manages
 * the Newton-Raphson solution process, boundary condition enforcement, and model state updates
 * throughout the simulation.
 *
 * The driver integrates multiple components:
 * - Newton-Raphson nonlinear solver with optional line search
 * - Krylov iterative linear solvers (GMRES, CG, MINRES) with preconditioning
 * - Essential boundary condition management (velocity and velocity gradient BCs)
 * - Constitutive model integration and state variable updates
 * - Device-aware execution supporting CPU, OpenMP, and GPU backends
 *
 * Key simulation capabilities:
 * - Multi-material nonlinear solid mechanics with large deformations
 * - Crystal plasticity simulations with grain-specific material behavior
 * - Complex loading conditions including velocity gradient boundary conditions
 * - Automated time stepping with adaptive control
 * - Parallel MPI execution with domain decomposition
 *
 * The class follows the MFEM finite element framework conventions while extending
 * functionality for ExaConstit's specialized micromechanics applications. It serves
 * as the central coordination point between mesh management, material models,
 * solvers, and postprocessing systems.
 *
 * @ingroup ExaConstit_system
 */
class SystemDriver {
private:
    /// @brief Newton-Raphson solver instance for nonlinear equation systems
    /// Handles the main iterative solution process for F(x) = 0 using Newton's method or Newton
    /// with line search
    std::unique_ptr<ExaNewtonSolver> newton_solver;

    /// @brief Linear solver for Jacobian system solution within Newton iterations
    /// Solves the linearized system J*dx = -F at each Newton step using Krylov methods
    /// (GMRES/CG/MINRES)
    std::shared_ptr<mfem::IterativeSolver> J_solver;

    /// @brief Preconditioner for the Jacobian linear system to improve convergence
    /// Typically algebraic multigrid (BoomerAMG) or Jacobi preconditioning for efficiency
    std::shared_ptr<mfem::Solver> J_prec;

    /// @brief Material model interface for constitutive relationship evaluation
    /// Manages material property evaluation, state variable updates, and stress computation
    std::shared_ptr<ExaModel> model;

    /// @brief Nonlinear mechanics operator encapsulating the finite element discretization
    /// Provides residual evaluation, Jacobian computation, and essential DOF management for the
    /// mechanics problem
    std::shared_ptr<NonlinearMechOperator> mech_operator;

    /// @brief Number of Newton iterations performed in current solve
    int newton_iter;

    /// @brief Device execution model (CPU/OpenMP/GPU) for RAJA kernels
    RTModel class_device;

    /// @brief Boundary condition attribute arrays organized by BC type
    /// Keys: "total", "ess_vel", "ess_vgrad" for combined, velocity, and velocity gradient BCs
    std::unordered_map<std::string, mfem::Array<int>> ess_bdr;

    /// @brief Scaling factors for boundary conditions per attribute and spatial component
    mfem::Array2D<double> ess_bdr_scale;

    /// @brief Component-wise BC flags indicating which spatial directions have essential BCs
    /// Keys match ess_bdr: "total", "ess_vel", "ess_vgrad"
    std::unordered_map<std::string, mfem::Array2D<bool>> ess_bdr_component;

    /// @brief Current velocity gradient tensor for uniform deformation boundary conditions
    /// Stored as flattened 3x3 or 2x2 tensor depending on spatial dimension
    mfem::Vector ess_velocity_gradient;

    /// @brief MFEM coefficient function for applying Dirichlet boundary conditions
    /// Restricted to specific boundary attributes with time-dependent scaling factors
    std::unique_ptr<mfem::VectorFunctionRestrictedCoefficient> ess_bdr_func;

    /// @brief Reference point for velocity gradient boundary condition calculations
    /// Used as origin for computing position-dependent velocity in uniform deformation
    const bool vgrad_origin_flag = false;

    /// @brief Reference point for velocity gradient boundary condition calculations
    /// Used as origin for computing position-dependent velocity in uniform deformation
    mfem::Vector vgrad_origin;

    /// @brief Flag enabling monolithic deformation mode with simplified boundary conditions
    /// Used for special loading cases with constrained degrees of freedom
    const bool mono_def_flag = false;

    /// @brief Reference to simulation state containing mesh, fields, and configuration data
    std::shared_ptr<SimulationState> m_sim_state;

    /** @name Periodic boundary conditions (`[Mesh] periodicity = true`)
     *  The constraint C v = g, the nonlinear operator on [v; lambda] the Newton solver uses, the
     *  saddle-point preconditioner, and the Lagrange multipliers carried from step to step (and
     *  their value at the start of the step, restored when a time step is retried).
     */
    ///@{
    std::unique_ptr<exaconstit::periodic::PeriodicConstraints> m_periodic;
    std::shared_ptr<exaconstit::periodic::ConstrainedMechOperator> m_periodic_operator;
    std::shared_ptr<exaconstit::periodic::SaddlePointPreconditioner> m_periodic_prec;
    /// AMGF on the velocity block (`preconditioner = "AMGF"`), the subspace from C
    std::shared_ptr<exaconstit::periodic::PeriodicAMGF> m_periodic_amgf;
    /// periodic_formulation = "CONDENSED" (default): Newton's linear solver, condensing the
    /// non-mortar velocities
    std::shared_ptr<exaconstit::periodic::CondensedSaddlePointSolver> m_periodic_condensed;
    /// TRDOG: the condensed residual (the velocities that satisfy the constraint) and its linear
    /// solver (theory manual §14.9)
    std::shared_ptr<exaconstit::periodic::CondensedMechOperator> m_periodic_condensed_residual;
    std::shared_ptr<exaconstit::periodic::CondensedStepSolver> m_periodic_step_solver;
    mutable mfem::Vector m_lambda;
    mfem::Vector m_lambda_start;
    /// The multipliers before the last SolveInit() corrector (a retried boundary condition change
    /// step repeats the corrector from them)
    mutable mfem::Vector m_lambda_before_corrector;
    ///@}

    /// [Solvers.NR] periodic_warm_start: periodic runs start a boundary condition change step
    /// from the warm start (SolveInit()); off (default), they start cold and SolveInit() does
    /// nothing
    bool m_periodic_warm_start = false;

    /// SolveInit() ran for the step about to be solved (a boundary condition change step): a
    /// retry of that step repeats the corrector at the smaller dt
    mutable bool m_corrector_step = false;

    /// Build the periodic constraint and switch the Newton solver to the periodic formulation
    void SetupPeriodic();

    /// Growth of this rank's peak resident memory during SetupPeriodic() (kB; measured only
    /// when m_memory_report is on): a lower bound on what the setup allocates, 0 when an earlier
    /// phase (such as building the serial mesh on every rank) set a higher peak
    long m_periodic_setup_peak_growth_kb = 0;
    /// Print the memory report after the first converged step: Caliper is running for this run
    /// (exaconstit::memory::CaliperIsRunning(), decided once in the constructor)
    bool m_memory_report = false;
    /// ReportMemory() ran
    bool m_memory_reported = false;

    /**
     * @brief Print the memory each rank holds (min / mean / max over ranks), once, after the
     *        first converged step (when the step's matrices exist; collective)
     *
     * Only in performance-metrics runs: when ExaConstit is built with Caliper and a Caliper
     * channel is active (m_memory_report; see exaconstit::memory::CaliperIsRunning()). Otherwise
     * nothing is counted, reduced or printed.
     *
     * Lines (each per rank, in MiB unless a count): the mesh (an estimate from its entity
     * counts) and the finite element spaces; nodal fields; material state variables and the
     * other quadrature-point data (SimulationState::MemoryBytes()); the element matrices of
     * EA / FULL, the assembled matrices of FULL, the integrator's arrays and the operator's work
     * vectors (NonlinearMechOperator::MemoryBytes()); the Newton work vectors; the Krylov work
     * vectors (an estimate from the solver type and the operator size); the preconditioner
     * (the EA / PA Jacobi smoother, the BoomerAMG hierarchy, or "not counted" for hypre's other
     * smoothers, Euclid ILU and AMGF); the periodic objects when present
     * (AddPeriodicMemoryLines()); the peak resident memory, and on a GPU run the device memory
     * in use.
     *
     * Not counted: the material models' own work arrays (ExaCMech and UMAT scratch), the
     * quadrature spaces' index arrays, the post-processing data, MPI and hypre internal buffers.
     */
    void ReportMemory();

    /**
     * @brief Add the periodic objects to the memory report
     *
     * The constraint and its lists, the solver's extra matrices and vectors, the rigid-mode
     * correction, the assembled matrix the periodic solvers hold instead of K (with the deferred
     * full assembly, the default for FULL), the multipliers, and the growth of the peak resident
     * memory during the periodic setup. That growth stands for the boundary submesh, its spaces,
     * the LOR mesh and the pairing scratch, which MFEM cannot size, and is only a lower bound: a
     * high-water mark grows only above the process's earlier peak, so it reads 0 when an earlier
     * phase (the serial mesh built on every rank, for instance) set the peak. Everything but the
     * peak is sized by the rank's boundary, apart from the velocity-sized work vectors.
     *
     * Not counted: AMGF and its SuperLU_DIST factors; the trust-region pieces
     * (CondensedMechOperator, CondensedStepSolver); hypre's communication packages beyond their
     * send maps, and its device buffers. The cached transposes hypre keeps after a transposed
     * product on a GPU are counted (MatrixBytes()).
     */
    void AddPeriodicMemoryLines(exaconstit::memory::MemoryReport& report) const;

    /// Switch to the [[BCs.periodic_bcs]] entry of the current BC step, if it changed: new
    /// constraint rows, essential corner DOFs and sizes; keeps lambda of the rows that remain
    void UpdatePeriodicBCs();

    /// Face pairs and components of [[BCs.periodic_bcs]] entry `entry` (full without the table)
    exaconstit::periodic::PeriodicityMask PeriodicMaskOfEntry(int entry) const;

    /// The [[BCs.periodic_bcs]] entry active at BCManager's current step
    int PeriodicEntryOfCurrentStep() const;

    /// Index of the [[BCs.periodic_bcs]] entry the constraint was built for
    int m_periodic_entry = 0;

    /// The macroscopic velocity gradient Lbar of the current BCs (row i, column j)
    mfem::DenseMatrix MacroscopicVelocityGradient() const;

    /// The constraint right-hand side g = C (Lbar F_bar X) for the start of the current step;
    /// keeps its rate Lbar F_bar in m_periodic_F_bar_dot
    void PeriodicRightHandSide(mfem::Vector& g) const;

    /// The rate \f$\dot{\bar F} = \bar L \bar F_n\f$ of the last PeriodicRightHandSide(): the
    /// current step's (periodic diagnostics; set again by every step, so not checkpointed)
    mutable mfem::DenseMatrix m_periodic_F_bar_dot;

    /// Hand PeriodicRightHandSide() to the constrained operator (fixed for the step's Newton)
    void UpdatePeriodicRightHandSide() const;

    /**
     * @brief Restore the solver state that is not part of SimulationState (restart runs)
     *
     * @details With periodic BCs, the constraint multipliers of the last converged step are the
     * start of the next Newton solve (theory manual §14.7, carry-over) and of the warm start of
     * the next boundary condition change (§13.4), so a restarted run needs them to continue
     * bitwise. Every converged step hands them to SimulationState (through
     * SetSolverCheckpointVector(), keyed by the rank-local multiplier true DOF of each
     * constraint row) when checkpoints are written; this puts the restored values back onto
     * the constraint rows. The rows of a restart that ties the same DOFs are those of the
     * checkpoint, in the same order (same rank count, mesh and periodicity), so the keys are
     * checked and the values copied in order.
     *
     * Called by ResumeFromCheckpoint() once the boundary conditions are those of the restart
     * step. Aborts on every rank if the checkpoint has no multipliers, if its rows differ from
     * this run's, or if it has multipliers but this run has no periodic BCs. Collective.
     *
     * What else carries periodic state from one step to the next, and why it needs no
     * checkpoint:
     * - F_bar: recomputed every step from the time-start coordinates (restored);
     * - the constraint C, its mask, the pinned corners and the essential DOFs: rebuilt by the
     *   boundary condition replay of ResumeFromCheckpoint();
     * - the condensation, AMG, rigid-mode correction and the saddle-point augmentation: rebuilt
     *   from the operator in every SetOperator();
     * - the AMGF subspace factorization: refactored at every Newton iteration, with a column
     *   ordering computed afresh at each step's first factorization (PeriodicAMGF::NewStep());
     * - the trust-region radius: reset in every TrustRegionSolver::Mult().
     * State added later that does carry over must be handed to the checkpoint here too.
     */
    void RestoreSolverState();

public:
    /**
     * @brief Construct SystemDriver with simulation state and initialize all components.
     *
     * @param sim_state Reference to simulation state containing mesh, options, and field data
     *
     * Initializes the complete finite element system for ExaConstit simulations including
     * boundary condition management, linear and nonlinear solvers, and device configuration.
     * The constructor performs extensive setup to prepare the system for time-stepping.
     *
     * Initialization process:
     * 1. Configure device execution model from simulation options
     * 2. Initialize boundary condition arrays and component flags
     * 3. Set up velocity gradient and origin vectors for uniform deformation
     * 4. Create and configure the nonlinear mechanics operator
     * 5. Initialize linear solver (GMRES/CG/MINRES) with preconditioning
     * 6. Configure Newton solver with convergence criteria
     * 7. Handle special case initialization for monolithic deformation mode
     * 8. Set up boundary condition coefficient functions
     *
     * Boundary condition setup:
     * - Creates separate attribute arrays for total, velocity, and velocity gradient BCs
     * - Initializes component-wise flags for spatial direction control
     * - Configures scaling factors for time-dependent boundary conditions
     * - Sets up restricted coefficient functions for MFEM integration
     *
     * Linear solver configuration:
     * - Supports GMRES, Conjugate Gradient, and MINRES iterative solvers
     * - Configures algebraic multigrid (BoomerAMG) or Jacobi preconditioning
     * - Sets convergence tolerances and maximum iterations from options
     * - Enables device-aware execution for GPU acceleration when available
     *
     * Nonlinear solver setup:
     * - Creates Newton-Raphson solver with optional line search capability
     * - Configures convergence criteria (relative/absolute tolerances)
     * - Sets maximum iteration limits and printing levels
     * - Links linear solver for Jacobian system solution
     *
     * Special handling for monolithic deformation mode:
     * - Computes mesh bounding box for reference coordinate system
     * - Identifies constrained degrees of freedom based on geometric constraints
     * - Sets up essential DOF lists for simplified boundary condition enforcement
     *
     * @note Constructor performs significant computational work including mesh analysis
     * @note Memory allocation is device-aware and respects the configured execution model
     * @note All components are fully initialized and ready for time-stepping upon completion
     *
     * @throws std::runtime_error if critical initialization steps fail
     * @throws MFEM_VERIFY errors for invalid configuration combinations
     */
    SystemDriver(std::shared_ptr<SimulationState> sim_state);

    /**
     * @brief Get essential true degrees of freedom list from mechanics operator.
     *
     * @return Const reference to array of essential true DOF indices
     *
     * Retrieves the list of essential (constrained) true degrees of freedom from the
     * underlying nonlinear mechanics operator. These DOFs correspond to nodes where
     * Dirichlet boundary conditions are applied and represent constrained solution
     * components that are not solved for in the linear system.
     *
     * The essential true DOF list is used by:
     * - Linear solvers to identify constrained equations
     * - Post-processing routines for proper field reconstruction
     * - Boundary condition enforcement during assembly
     * - Solution vector manipulation and constraint application
     *
     * True DOFs represent the actual degrees of freedom in the parallel distributed
     * system after applying finite element space restrictions and MPI communication
     * patterns. This differs from local DOFs which are process-specific.
     *
     * @note Returns reference to internal data - do not modify
     * @note Valid only after mechanics operator initialization
     * @note Used primarily for linear solver configuration
     *
     * @ingroup ExaConstit_boundary_conditions
     */
    const mfem::Array<int>& GetEssTDofList();

    /**
     * @brief Execute Newton-Raphson solver for current time step.
     *
     * Performs the main nonlinear solve for the current time step using Newton-Raphson
     * iteration. This function orchestrates the complete solution process including
     * initial guess setup, Newton iteration, convergence checking, and solution update.
     *
     * Solution process:
     * 1. **Initial Guess Setup**: For automatic time stepping, uses previous solution
     * 2. **Newton Iteration**: Repeatedly solves linearized system until convergence
     * 3. **Convergence Check**: Verifies solution meets relative and absolute tolerances
     * 4. **Solution Update**: Updates velocity field and distributes to parallel processes
     * 5. **Boundary Condition Sync**: Updates time-dependent boundary conditions if converged
     *
     * Failed steps (every time-step type): a step whose Newton solve does not converge, or
     * whose material model throws, is retried with dt scaled down (TimeManagement): from the
     * last converged solution (RestartCycle()) with this step's boundary values put back, and,
     * on a boundary condition change step, after repeating the SolveInit() corrector at the
     * smaller dt. [Time.Auto] carries on from the smaller dt; fixed and custom steps finish the
     * user's step in sub-steps of that size (one driver iteration each) and then return to the
     * schedule. A periodic boundary condition change step that started from the warm start
     * ([Solvers.NR] periodic_warm_start = true) is first retried once at the same dt with a cold
     * start (the last converged velocity with this step's boundary values and the multipliers
     * from before the warm start); the log says which start converged.
     *
     * The function handles both standard Newton-Raphson and line search variants
     * depending on the solver type configured during initialization. Line search
     * provides better robustness for highly nonlinear problems.
     *
     * Convergence criteria:
     * - Relative tolerance: ||residual|| / ||initial_residual|| < rel_tol
     * - Absolute tolerance: ||residual|| < abs_tol
     * - Maximum iterations: Prevents infinite loops for non-convergent cases
     *
     * @note Throws MFEM_VERIFY error if Newton solver fails to converge
     * @note Updates boundary condition time if solver converges successfully
     * @note Critical function called once per time step in main simulation loop
     *
     * With periodic BCs and [Restart] write, the converged multipliers are handed to the
     * checkpoint store at the end (a copy): m_lambda must not change between here and the
     * checkpoint the driver writes after UpdateModel().
     *
     * @throws MFEM_VERIFY if Newton solver does not converge within iteration limits
     *
     * @ingroup ExaConstit_solvers
     */
    void Solve();

    /**
     * @brief Solve Newton system for first time step with boundary condition ramp-up.
     *
     * Performs a specialized solve for the first time step that addresses convergence
     * issues with large meshes by implementing a boundary condition ramp-up strategy.
     * This corrector step ensures the solver has better initial conditions for the
     * main Newton iteration.
     *
     * **Algorithm:**
     * 1. **Setup Phase**: Create residual and increment vectors
     * 2. **BC Increment Calculation**: Compute difference between current and previous BCs
     * 3. **Linear Solve**: Use mechanics operator's UpdateBCsAction for linearized correction
     * 4. **CG Solution**: Apply conjugate gradient solver to correction equation
     * 5. **Solution Update**: Apply correction and distribute to velocity field
     *
     * **Mathematical Framework:**
     * The method solves a linearized correction equation:
     * ```
     * K_uc * (x - x_prev)_c = deltaF_u
     * ```
     * where:
     * - K_uc: Unconstrained-constrained stiffness block
     * - x, x_prev: Current and previous solution vectors
     * - deltaF_u: Force increment from boundary condition changes
     *
     * **Ramp-up Strategy:**
     * - Addresses numerical difficulties with sudden BC application
     * - Provides smooth transition from previous solution state
     * - Particularly important for large deformation problems
     * - Improves convergence rates for subsequent Newton iterations
     *
     * **Periodic BCs:** the warm start of theory manual §13.4 (SolvePeriodicWarmStart()), only
     * with [Solvers.NR] periodic_warm_start = true; otherwise this function returns at once and
     * the step starts cold. A warm start that fails on any rank (a material model that throws,
     * or a tangent that is not positive definite on the rigid body modes) leaves the cold start
     * on every rank, with a warning, and the step is then solved as a cold one (collective).
     *
     * **Usage Context:**
     * Called automatically when BCManager detects boundary condition changes
     * between time steps, enabling complex loading scenarios:
     * - Multi-stage deformation processes
     * - Cyclic loading applications
     * - Time-dependent displacement prescriptions
     * - Load path modifications during simulation
     *
     * @note Function marked const but modifies solution through sim_state references
     * @note Uses mechanics operator's specialized BC update action
     * @note Critical for robust handling of time-dependent boundary conditions
     * @note The corrector depends on dt: if the step fails, Solve() retries it at a smaller dt
     *       and repeats this corrector first (from the multipliers it started from)
     *
     * @ingroup ExaConstit_solvers
     */
    void SolveInit() const;

    /**
     * @brief Update material model variables after converged time step.
     *
     * Synchronizes material model state variables and simulation data structures
     * after a successful time step completion. This function ensures all internal
     * variables, history-dependent data, and kinematic measures are properly
     * updated for the next time step.
     *
     * **Update Sequence:**
     * 1. **Model Variable Update**: Calls model->UpdateModelVars() to advance material state
     * 2. **Simulation State Update**: Updates SimulationState internal data structures
     * 3. **Model Variable Setup**: Reinitializes model variables for next step
     * 4. **Deformation Gradient**: Computes current deformation gradient from solution
     *
     * **Material Model Updates:**
     * - Advances internal state variables (plastic strains, damage, etc.)
     * - Updates stress states based on converged deformation
     * - Handles crystal plasticity orientation evolution
     * - Manages history-dependent material properties
     *
     * **Kinematic Updates:**
     * - Computes deformation gradient F from current nodal positions
     * - Updates kinematic measures for large deformation analysis
     * - Maintains consistency between geometric and material nonlinearities
     *
     * **State Management:**
     * - Swaps "beginning" and "end" step quadrature function data
     * - Prepares data structures for next time increment
     * - Ensures proper history variable management
     * - Maintains simulation restart capability
     *
     * **Critical for:**
     * - Material model accuracy and stability
     * - History-dependent constitutive behavior
     * - Multi-physics coupling consistency
     * - Simulation restart and checkpointing
     *
     * @note Must be called after each converged time step
     * @note Order of operations is critical for simulation accuracy
     * @note Handles both single and multi-material regions
     *
     * @ingroup ExaConstit_material_models
     */
    void UpdateModel();

    /**
     * @brief Update essential boundary condition data for the current time step.
     *
     * Synchronizes boundary condition data with the BCManager to reflect any changes
     * in applied boundary conditions for the current simulation step. Updates the
     * essential true degrees of freedom in the mechanics operator to ensure proper
     * constraint enforcement during the solve process.
     *
     * This function is called when boundary conditions change between time steps,
     * enabling time-dependent loading scenarios such as cyclic loading, multi-stage
     * deformation, or complex loading histories typical in materials testing.
     *
     * Updates performed:
     * - Retrieves latest BC data from BCManager
     * - Updates ess_bdr, ess_bdr_scale, and ess_bdr_component arrays
     * - Refreshes essential true DOF list in mechanics operator
     * - Ensures consistency between BC data and solver constraints
     *
     * @note Called automatically when BCManager detects BC changes for current step
     * @note Only updates data if mono_def_flag is false (normal operation mode)
     */
    void UpdateEssBdr();

    /**
     * @brief Bring the solver to the state of the checkpointed step (restart runs)
     *
     * @details Call once on a restart run, after SimulationState::RestoreFromCheckpoint() and
     * before the time loop. In order:
     * 1. Boundary conditions. The constructor set up those of step 1. In an uninterrupted run,
     *    each later update step s calls BCManager::GetUpdateStep(s), which makes s the current
     *    step, and then UpdateEssBdr() rebuilds the boundary data and essential DOFs for it.
     *    GetUpdateStep(s) has no other side effects and only changes the current step when s is
     *    an update step, so replaying it for the completed schedule steps s = 1..n leaves
     *    BCManager on the last update step <= n, and UpdateEssBdr() then rebuilds that
     *    segment. The update steps count schedule steps (completed cycles), not driver
     *    iterations: a retried fixed / custom step adds driver iterations for its sub-steps.
     *    UpdateVelocity() and SolveInit() are not repeated: the driver loop calls
     *    UpdateVelocity() before every Solve(), and the corrector SolveInit() applied at the
     *    start of the segment is already part of the restored velocity. If step n + 1 is
     *    itself an update step, the driver loop handles it as an uninterrupted run would.
     * 2. Solver state kept outside SimulationState (RestoreSolverState()), once the boundary
     *    conditions are those of the restart step.
     * Collective.
     */
    void ResumeFromCheckpoint();

    /// Periodic boundary conditions are on (`[Mesh] periodicity = true`)
    bool IsPeriodic() const {
        return m_periodic != nullptr;
    }

    /**
     * @brief The solver's part of the periodic diagnostics of the last converged step
     *
     * @param out         Constraint residual, F_bar and its rate, internal power and the first
     *                    moment of the boundary forces (see PeriodicSolverDiagnostics)
     * @param fluctuation If not null, set to the fluctuation velocity
     *                    \f$\tilde v = v - \bar L_\mathrm{eff}(x - x_0)\f$ (x_0 the anchor corner,
     *                    so \f$\tilde v\f$ is 0 at the corners), on the mesh's space
     *
     * Called by the post-processing (periodic_diagnostics on) after UpdateModel(), at output
     * steps only. Evaluates the internal forces of the converged stresses once
     * (NonlinearMechOperator::ComputeInternalForce()) and uses three velocity-sized temporaries;
     * changes no solver state. Collective; periodic runs only.
     */
    void ComputePeriodicDiagnostics(exaconstit::periodic::PeriodicSolverDiagnostics& out,
                                    mfem::ParGridFunction* fluctuation) const;

    /**
     * @brief Update velocity field with current boundary condition values.
     *
     * Applies essential boundary conditions to the velocity field and updates the
     * solution vector with the prescribed velocity values. Handles both direct
     * velocity boundary conditions and velocity gradient boundary conditions that
     * require position-dependent velocity calculations.
     *
     * The function performs different operations based on boundary condition type:
     * - Direct velocity BCs: Projects boundary function onto velocity field
     * - Velocity gradient BCs: Computes position-dependent velocities from gradients
     * - Mixed BCs: Applies appropriate method for each boundary region
     *
     * For velocity gradient boundary conditions, the velocity is computed as:
     * v(x) = ∇v · (x - x_origin) where ∇v is the prescribed velocity gradient
     * and x_origin is the reference point for the deformation.
     *
     * Algorithm:
     * 1. Check for direct velocity boundary conditions
     * 2. Apply velocity boundary functions if present
     * 3. Handle velocity gradient boundary conditions
     * 4. Update solution vector with prescribed velocities
     * 5. Ensure compatibility with essential DOF constraints
     *
     * @note Called before each solve to ensure current BC values are applied
     * @note Critical for maintaining consistency between field values and constraints
     */
    void UpdateVelocity();

    virtual ~SystemDriver() = default;
};
#endif