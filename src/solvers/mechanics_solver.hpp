
#ifndef MECHANICS_SOLVER
#define MECHANICS_SOLVER

#include "mfem.hpp"
#include "mfem/linalg/solvers.hpp"

#include <cstddef>
#include <memory>
/**
 * @brief Newton-Raphson solver for nonlinear solid mechanics problems
 *
 * @details This class implements Newton's method for solving nonlinear systems of the form F(x) = b
 * where F is a nonlinear operator. It extends MFEM's IterativeSolver to provide specialized
 * functionality for ExaConstit's solid mechanics applications.
 *
 * The solver uses the Newton-Raphson iteration:
 * x_{i+1} = x_i - [DF(x_i)]^{-1} [F(x_i) - b]
 *
 * Key features:
 * - Device-compatible implementation for CPU/GPU execution
 * - Integration with MFEM's operator and linear solver framework
 * - Any nonlinear operator with a GetGradient(): the mechanics NonlinearForm, or a block operator
 *   built on it (periodic boundary conditions)
 * - Automatic scaling factor adjustment for convergence improvement
 * - Caliper performance profiling integration
 *
 * The method GetGradient() must be implemented for the operator F.
 * The preconditioner is used (in non-iterative mode) to evaluate
 * the action of the inverse gradient of the operator.
 */
class ExaNewtonSolver : public mfem::IterativeSolver {
protected:
    /** @brief Residual vector for Newton iterations */
    mutable mfem::Vector r;

    /** @brief Correction vector for Newton iterations */
    mutable mfem::Vector c;

    /** @brief The nonlinear operator F(x) being solved: the mechanics NonlinearForm, or a block
     *  operator built on it (e.g. the periodic saddle-point operator [v; lambda]) */
    std::shared_ptr<mfem::Operator> oper_mech;

    /** @brief Pointer to the preconditioner */
    std::shared_ptr<mfem::Solver> prec_mech;

    /** @brief Whether the linear solver tolerance adapts to the Newton convergence */
    bool m_adaptive_rel_tol = false;

    /** @brief Tightest relative tolerance of the linear solves (the configured rel_tol) */
    double m_min_rel_tol = 0.0;

    /** @brief Loosest relative tolerance of the linear solves (max_rel_tol) */
    double m_max_rel_tol = 0.0;

    /**
     * @brief Forcing term eta_k of the last Newton iteration k
     *
     * @details The linear solve of Newton iteration k stops once ||J_k dx + r_k|| <= eta_k ||r_k||,
     * with J_k the tangent stiffness and r_k the residual at that iteration.
     */
    mutable double m_forcing = 0.0;

    /**
     * @brief Set the relative tolerance of the next linear solve
     *
     * @param it Current nonlinear iteration number
     * @param norm Current residual norm
     * @param norm_prev Residual norm of the previous iteration
     * @param norm_max Residual norm at which the nonlinear solve has converged
     *
     * @details Does nothing unless SetAdaptiveLinearTolerance() was called. With r_k the
     * residual of Newton iteration k (norm = ||r_k||, norm_prev = ||r_{k-1}||), the relative
     * tolerance eta_k of its linear solve is the Eisenstat-Walker forcing term (choice 2 of
     * the paper below, with gamma = 0.9 and alpha = 2):
     *   eta_0 = max_rel_tol,
     *   eta_k = gamma (||r_k|| / ||r_{k-1}||)^2 for k > 0,
     * so the linear solves are loose while Newton converges slowly and tighten as it
     * converges quadratically. Two safeguards follow:
     * - The safeguard of the same paper: eta_k is not allowed to drop below gamma eta_{k-1}^2
     *   while that is above 0.1, so that one lucky reduction of the residual does not tighten
     *   the tolerance at once.
     * - The safeguard of Kelley (book below): eta_k is not allowed to drop
     *   below 0.5 norm_max / ||r_k||, since solving more accurately than that is not needed to
     *   bring the residual below the Newton tolerance norm_max (it avoids oversolving in the
     *   last Newton iterations).
     * eta_k is then kept between the tightest (rel_tol) and loosest (max_rel_tol) tolerances.
     * Newton convergence is still decided on the true residual, so the solution meets the
     * same Newton tolerance; it differs from a run with a fixed linear tolerance within that
     * tolerance.
     *
     * S. C. Eisenstat and H. F. Walker, "Choosing the forcing terms in an inexact Newton
     * method", SIAM J. Sci. Comput. 17(1), 16-32 (1996), doi:10.1137/0917003.
     * C. T. Kelley, "Iterative Methods for Linear and Nonlinear Equations", SIAM (1995),
     * doi:10.1137/1.9781611970944.
     */
    void UpdateLinearTolerance(int it, double norm, double norm_prev, double norm_max) const;

    /**
     * @brief Restore the tightest relative tolerance of the linear solver
     *
     * @details Called at the end of a nonlinear solve, so that other uses of the linear
     * solver (such as CGSolver()) use the configured tolerance.
     */
    void RestoreLinearTolerance() const;

    /**
     * @brief Print the residual information for a single nonlinear iteration
     *
     * @param it Current nonlinear iteration number
     * @param norm Current residual norm
     * @param norm0 Initial residual norm
     *
     * @details Only prints when print_level >= 1. All nonlinear solvers use this so
     * that the per-iteration output has the same format regardless of the solver.
     */
    void PrintIterationInfo(int it, double norm, double norm0) const;

    /**
     * @brief Print the scale applied to the Newton step taken from an iteration
     *
     * @param it Nonlinear iteration number the step is being taken from
     * @param scale Fraction of the full Newton step that is being taken
     *
     * @details Only prints when print_level >= 1. Each solver provides its own
     * notion of the scale (relaxation factor for NR, line search factor for NRLS,
     * and the trust-region limited fraction of the Newton step for TRDOG), but it is
     * always printed in the same format so the output can be parsed the same way
     * regardless of the solver. A scale that is small and stays small is a sign
     * that the solver is struggling.
     */
    void PrintStepScaleInfo(int it, double scale) const;

    /**
     * @brief Print a one line summary of the nonlinear solve
     *
     * @param it Number of nonlinear iterations that were run
     * @param norm Final residual norm
     * @param norm0 Initial residual norm
     * @param did_converge Whether the nonlinear solve converged
     * @param num_rejected Number of rejected trial steps for solvers that have them
     *                     (e.g. trust-region). Not printed if negative.
     *
     * @details Only prints when print_level == 0. In this mode the per-iteration
     * output is turned off, so this provides the basic information of the number of
     * iterations, the final residual, and the final relative residual.
     */
    void PrintSummaryInfo(
        int it, double norm, double norm0, bool did_converge, int num_rejected = -1) const;

public:
    /// Bytes of the Newton work vectors (residual r and correction c) on this rank (memory
    /// report)
    std::size_t MemoryBytes() const {
        return static_cast<std::size_t>(r.Capacity() + c.Capacity()) * sizeof(double);
    }

    /**
     * @brief Default constructor
     *
     * @details Creates an ExaNewtonSolver instance for single-processor execution.
     * The operator and linear solver must be set separately using SetOperator() and SetSolver().
     */
    ExaNewtonSolver() {}

#ifdef MFEM_USE_MPI
    /**
     * @brief MPI constructor
     *
     * @param _comm MPI communicator for parallel execution
     *
     * @details Creates an ExaNewtonSolver instance for parallel execution using the specified
     * MPI communicator. This enables the solver to work with distributed finite element spaces
     * and parallel linear solvers.
     */
    ExaNewtonSolver(MPI_Comm _comm) : IterativeSolver(_comm) {}
#endif
    /**
     * @brief Set the nonlinear operator to be solved
     *
     * @param op The nonlinear operator representing F in F(x) = b
     *
     * @details Sets up the solver to work with the given operator. The operator must be square
     * (height == width) and must implement the GetGradient() method for computing Jacobians.
     * This method also initializes the internal residual and correction vectors with appropriate
     * device memory settings.
     *
     * @pre The operator must be square (height == width)
     * @post Internal vectors r and c are sized and configured for device execution
     */
    virtual void SetOperator(const mfem::Operator& op);

    /**
     * @brief Set the nonlinear operator to be solved
     *
     * @param op The nonlinear operator: Mult() evaluates the residual F(x) and GetGradient(x)
     *           returns its Jacobian. The mechanics NonlinearForm (NonlinearMechOperator), or an
     *           operator built on it such as the periodic saddle-point operator.
     *
     * @pre The operator must be square (height == width)
     * @post Both oper and oper_mech pointers are set, internal vectors are initialized
     */
    virtual void SetOperator(const std::shared_ptr<mfem::Operator> op);

    /**
     * @brief Set the linear solver for inverting the Jacobian
     *
     * @param solver Linear solver for the Newton correction equation
     *
     * @details This method is equivalent to calling SetPreconditioner(). The linear solver
     * is used to solve the linearized system [DF(x_i)] c = [F(x_i) - b] at each Newton iteration.
     * Common choices include:
     * - CGSolver for symmetric positive definite systems
     * - GMRESSolver for general nonsymmetric systems
     * - MINRESSolver for symmetric indefinite systems
     */
    virtual void SetSolver(mfem::Solver& solver) {
        prec = &solver;
    }

    /**
     * @brief Set the linear solver for inverting the Jacobian
     *
     * @param solver Linear solver for the Newton correction equation
     *
     * @details This method is equivalent to calling SetPreconditioner(). The linear solver
     * is used to solve the linearized system [DF(x_i)] c = [F(x_i) - b] at each Newton iteration.
     * Common choices include:
     * - CGSolver for symmetric positive definite systems
     * - GMRESSolver for general nonsymmetric systems
     * - MINRESSolver for symmetric indefinite systems
     */
    virtual void SetSolver(std::shared_ptr<mfem::Solver> solver) {
        prec_mech = solver;
    }

    /**
     * @brief Let the linear solver tolerance adapt to the convergence of the nonlinear solve
     *
     * @param min_rel_tol Tightest relative tolerance of the linear solves
     * @param max_rel_tol Loosest relative tolerance of the linear solves
     *
     * @details From then on, each Newton iteration sets the relative tolerance of its linear
     * solve from the Newton convergence so far (UpdateLinearTolerance()), and the tolerance is
     * set back to min_rel_tol when the nonlinear solve ends. The linear solver set with
     * SetSolver() must be an mfem::IterativeSolver. Used by ExaNewtonSolver and
     * ExaNewtonLSSolver; ExaTrustRegionSolver inherits this method but does not use it.
     */
    void SetAdaptiveLinearTolerance(double min_rel_tol, double max_rel_tol) {
        m_adaptive_rel_tol = true;
        m_min_rel_tol = min_rel_tol;
        m_max_rel_tol = max_rel_tol;
    }

    /**
     * @brief Solve the linearized Newton correction equation
     *
     * @param oper Linear operator (typically the Jacobian)
     * @param b Right-hand side vector
     * @param x Solution vector (output)
     *
     * @details This method solves the linearized Newton system using the configured linear solver.
     * It sets up the preconditioner/solver with the given operator and applies it to compute
     * the Newton correction. The method is marked with Caliper profiling for performance analysis.
     *
     * The operation performed is: x = [oper]^{-1} b
     *
     * @note This method may use different Krylov solvers (CG, GMRES, MINRES) depending on
     * the configuration provided during solver setup.
     */
    virtual void CGSolver(mfem::Operator& oper, const mfem::Vector& b, mfem::Vector& x) const;

    /**
     * @brief Solve the nonlinear system F(x) = b using Newton-Raphson method
     *
     * @param b Right-hand side vector (if b.Size() != Height(), assumes b = 0)
     * @param x Solution vector (input: initial guess, output: converged solution)
     *
     * @details Main solution method that implements the Newton-Raphson algorithm:
     *
     * 1. **Initialization**: Set up initial residual r = F(x) - b
     * 2. **Newton Iteration Loop**:
     *    - Check convergence: ||r|| <= max(rel_tol * ||r_0||, abs_tol)
     *    - Compute Jacobian: J = DF(x_i)
     *    - Solve linear system: J * c = r
     *    - Apply scaling factor: x_{i+1} = x_i - scale * c
     *    - Update residual: r = F(x_{i+1}) - b
     *    - Adjust scaling factor if convergence stalls
     * 3. **Convergence Check**: Exit when tolerance is met or max iterations reached
     *
     * **Adaptive Scaling**: The solver automatically reduces the scaling factor to 0.5
     * when the residual ratio exceeds 0.5, helping to stabilize convergence for
     * difficult nonlinear problems.
     *
     * **Adaptive Linear Tolerance**: After SetAdaptiveLinearTolerance(), the relative
     * tolerance of each linear solve follows the Newton convergence (UpdateLinearTolerance()),
     * and it is restored to the tightest value when the solve ends.
     *
     * **Performance Profiling**: Includes Caliper markers for detailed performance analysis
     * of Newton iterations and linear solver calls.
     *
     * @pre SetOperator() and SetSolver() must be called before Mult()
     * @pre The operator must implement GetGradient() for Jacobian computation
     *
     * @post final_iter contains the number of Newton iterations performed
     * @post final_norm contains the final residual norm
     * @post converged flag indicates whether the solver converged
     */
    virtual void Mult(const mfem::Vector& b, mfem::Vector& x) const;

    // We're going to comment this out for now.
    /** @brief This method can be overloaded in derived classes to implement line
        search algorithms. */
    /** The base class implementation (NewtonSolver) simply returns 1. A return
        value of 0 indicates a failure, interrupting the Newton iteration. */
    // virtual double ComputeScalingFactor(const Vector &x, const Vector &b) const
    // { return 1.0; }
};

/**
 * @brief Newton-Raphson solver with line search for enhanced convergence
 *
 * @details This class extends ExaNewtonSolver to include a line search algorithm that
 * improves convergence robustness for highly nonlinear problems. The line search method
 * uses a quadratic variation approach to find an optimal scaling factor for each Newton step.
 *
 * The line search algorithm:
 * 1. Evaluates the residual at three points: x, x - 0.5*c, x - c
 * 2. Fits a quadratic polynomial to these residual norms
 * 3. Finds the minimum of the quadratic to determine optimal step size
 * 4. Falls back to heuristic rules if the quadratic fit is invalid
 *
 * This approach is particularly useful for:
 * - Large deformation problems with geometric nonlinearities
 * - Material models with strong nonlinearities (e.g., plasticity, damage)
 * - Problems where standard Newton-Raphson exhibits oscillatory behavior
 *
 * The method GetGradient() must be implemented for the operator F.
 * The preconditioner is used (in non-iterative mode) to evaluate
 * the action of the inverse gradient of the operator.
 *
 * Reference: Based on quadratic variation line search described in
 * "Numerical Methods for Large Eigenvalue Problems" (https://doi.org/10.1007/978-3-642-01970-8_46)
 */
class ExaNewtonLSSolver : public ExaNewtonSolver {
public:
    /**
     * @brief Default constructor
     *
     * @details Creates an ExaNewtonLSSolver instance for single-processor execution.
     * Inherits all functionality from ExaNewtonSolver and adds line search capabilities.
     */
    ExaNewtonLSSolver() {}

#ifdef MFEM_USE_MPI
    /**
     * @brief MPI constructor
     *
     * @param _comm MPI communicator for parallel execution
     *
     * @details Creates an ExaNewtonLSSolver instance for parallel execution using the specified
     * MPI communicator. The line search algorithm works correctly in parallel environments.
     */
    ExaNewtonLSSolver(MPI_Comm _comm) : ExaNewtonSolver(_comm) {}
#endif
    /** @brief Use parent class SetOperator methods */
    using ExaNewtonSolver::SetOperator;

    /** @brief Use parent class SetSolver methods */
    using ExaNewtonSolver::SetSolver;

    /** @brief Use parent class CGSolver method */
    using ExaNewtonSolver::CGSolver;

    /**
     * @brief Solve the nonlinear system F(x) = b using Newton-Raphson with line search
     *
     * @param b Right-hand side vector (if b.Size() != Height(), assumes b = 0)
     * @param x Solution vector (input: initial guess, output: converged solution)
     *
     * @details Enhanced Newton-Raphson method with quadratic line search for improved robustness:
     *
     * 1. **Standard Newton Setup**: Compute residual and Jacobian as in standard Newton
     * 2. **Line Search Algorithm**:
     *    - Store current state: x_prev = x
     *    - Evaluate residual at x - c: q3 = ||F(x - c) - b||
     *    - Evaluate residual at x - 0.5*c: q2 = ||F(x - 0.5*c) - b||
     *    - Current residual: q1 = ||F(x) - b||
     *    - Fit quadratic: ε = (3*q1 - 4*q2 + q3) / (4*(q1 - 2*q2 + q3))
     *    - Apply optimal step: x = x_prev - ε*c
     * 3. **Fallback Strategy**:
     *    - If quadratic fit is invalid: ε = 1.0 (full Newton step)
     *    - If full step increases residual: ε = 0.05 (heavily damped step)
     *    - If algorithm fails completely: terminate with convergence failure
     *
     * **Adaptive Linear Tolerance**: As in ExaNewtonSolver::Mult(), after
     * SetAdaptiveLinearTolerance().
     *
     * **Line Search Benefits**:
     * - Prevents divergence in highly nonlinear problems
     * - Reduces oscillatory behavior near solution
     * - Maintains quadratic convergence when possible
     * - Provides automatic step size control
     *
     * **Performance Considerations**:
     * - Requires 2 additional function evaluations per iteration
     * - Includes Caliper profiling for line search performance analysis
     * - May increase computational cost but improves robustness
     *
     * @pre SetOperator() and SetSolver() must be called before Mult()
     * @pre The operator must implement GetGradient() for Jacobian computation
     *
     * @post final_iter contains the number of Newton iterations performed
     * @post final_norm contains the final residual norm
     * @post converged flag indicates whether the solver converged
     *
     * @note The line search algorithm prints the relaxation factor when print_level >= 0
     */
    virtual void Mult(const mfem::Vector& b, mfem::Vector& x) const;
};

#endif
