#ifndef mechanics_operator_ext_hpp
#define mechanics_operator_ext_hpp

#include "fem_operators/mechanics_integrators.hpp"

#include "mfem.hpp"

/**
 * @brief Jacobi and nodal block Jacobi preconditioner for mechanics finite element operators.
 *
 * MechOperatorJacobiSmoother is the preconditioner of the PA and EA assembly options, which form
 * no global matrix. It works in one of two modes, chosen by the last setup call:
 * - Jacobi (Setup()): M is the diagonal of the operator.
 * - Nodal block Jacobi (SetupBlocks(), preconditioner BLOCK_JACOBI): M is the block diagonal
 *   made of the 3x3 block of every node, the coupling of the node's three velocity
 *   components, which the diagonal alone leaves out.
 * Either way the preconditioner applies damping M^-1, which is cheap to set up and to apply
 * and runs on the device.
 *
 * Key features for mechanics applications:
 * - Proper essential boundary condition handling with identity scaling
 * - Damping parameter for stability control and convergence tuning
 * - Device-compatible implementation for GPU acceleration
 * - Integration with partial and element assembly operators
 *
 * Essential boundary condition treatment:
 * - Essential DOFs receive identity preconditioning (scaling factor = damping)
 * - Maintains consistency with constrained operator structure
 * - Preserves constraint satisfaction during iterative solution
 * - Prevents ill-conditioning from constraint enforcement
 *
 * Performance characteristics:
 * - Setup cost: O(ndof) diagonal inverse computation
 * - Application cost: O(ndof) scaled vector addition
 * - Memory usage: O(ndof) for diagonal storage
 * - Device execution: Full GPU compatibility for large-scale problems
 *
 * @ingroup ExaConstit_fem_operators
 */
class MechOperatorJacobiSmoother : public mfem::Solver {
public:
    /**
     * @brief Construct Jacobi smoother with diagonal vector and essential boundary conditions.
     *
     * @param d Diagonal vector (or approximation) for preconditioning scaling
     * @param ess_tdofs Array of essential true DOF indices
     * @param damping Damping parameter for stability control (default: 1.0)
     *
     * Initializes the Jacobi smoother by computing damped diagonal inverse and
     * setting up essential boundary condition handling. The damping parameter
     * provides stability control and can improve convergence for difficult problems.
     *
     * Initialization process:
     * 1. Sets up solver with system size from diagonal vector
     * 2. Allocates device-compatible vectors for diagonal inverse and residual
     * 3. Calls Setup() to compute damped diagonal inverse
     * 4. Configures essential boundary condition treatment
     *
     * Damping parameter effects:
     * - damping < 1.0: Under-relaxation for stability in difficult problems
     * - damping = 1.0: Standard Jacobi scaling (default)
     * - damping > 1.0: Over-relaxation (use with caution)
     *
     * Essential boundary condition setup:
     * - Essential DOFs receive identity scaling (dinv[i] = damping)
     * - Maintains consistency with constrained system structure
     * - Prevents numerical issues from constraint enforcement
     *
     * @note Diagonal vector ownership not transferred to smoother
     * @note Essential DOF array reference must remain valid for smoother lifetime
     * @note Damping parameter affects both regular and essential DOFs
     */
    MechOperatorJacobiSmoother(const mfem::Vector& d,
                               const mfem::Array<int>& ess_tdofs,
                               const double damping = 1.0);
    ~MechOperatorJacobiSmoother() {}

    /**
     * @brief Apply Jacobi preconditioning to input vector.
     *
     * @param x Input vector (right-hand side or residual)
     * @param y Output vector (preconditioned result)
     *
     * Applies damped Jacobi preconditioning to the input vector, providing
     * diagonal scaling with proper essential boundary condition handling.
     * The method supports both direct and iterative application modes.
     *
     * Here M^-1 is the damped inverse of the diagonal (Setup()) or of the 3x3 node blocks
     * (SetupBlocks()), see the class documentation.
     *
     * Application modes:
     * - Direct mode (iterative_mode=false): y = M^-1 x, written in one pass. Earlier contents
     *   of y are ignored, and y may be the same vector as x: each entry of y (each node's three
     *   entries, with node blocks) depends only on the same entries of x.
     * - Iterative mode (iterative_mode=true): y += M^-1 (x - A y), with the operator A of
     *   SetOperator(); suitable for stationary iterations and smoothing.
     *
     * Cost: O(ndof) in both modes, plus one product with A in iterative mode.
     *
     * Implementation features:
     * - Device-compatible vector operations for GPU execution
     * - Vectorized scaling operations for performance
     * - Proper handling of essential boundary conditions
     * - Integration with MFEM's solver framework
     *
     * Error checking:
     * - Validates input and output vector sizes
     * - Ensures dimensional consistency for safe operation
     *
     * @note Iterative mode requires valid operator pointer from SetOperator()
     * @note All vector operations performed on device when available
     * @note Essential boundary conditions handled automatically through diagonal setup
     */
    void Mult(const mfem::Vector& x, mfem::Vector& y) const;

    /**
     * @brief Set operator for iterative mode residual computation.
     *
     * @param op Reference to operator for residual computation in iterative mode
     *
     * Configures the smoother for iterative mode operation by storing a reference
     * to the linear operator. This enables residual-based smoothing operations
     * commonly used in multigrid and stationary iteration methods.
     *
     * The operator is used for:
     * - Residual computation: r = b - A*x in iterative mode
     * - Stationary iteration: x_new = x_old + dinv .* r
     * - Smoothing operations in multigrid hierarchies
     *
     * @note Operator reference must remain valid for smoother lifetime
     * @note Required for iterative_mode=true in Mult() operations
     */
    void SetOperator(const mfem::Operator& op) {
        oper = &op;
    }

    /**
     * @brief Setup diagonal inverse with damping and boundary condition handling.
     *
     * @param diag Diagonal vector for inverse computation and scaling setup
     *
     * Computes the damped diagonal inverse required for Jacobi preconditioning,
     * including proper treatment of essential boundary conditions. This method
     * can be called multiple times to update the preconditioner with new diagonal
     * information during Newton-Raphson iterations.
     *
     * The setup algorithm:
     * 1. Configures vectors for device execution
     * 2. Computes damped diagonal inverse: dinv[i] = damping / diag[i]
     * 3. Applies essential boundary condition treatment: dinv[ess_dof] = damping
     * 4. Ensures all operations are device-compatible for GPU execution
     *
     * Diagonal inverse computation:
     * - Standard DOFs: Uses damped inverse of provided diagonal entries
     * - Essential DOFs: Uses damping parameter directly for identity scaling
     * - Device execution: Vectorized operations for GPU performance
     *
     * Essential boundary condition handling:
     * - Overwrites diagonal inverse for essential DOFs with damping value
     * - Provides identity preconditioning for constrained degrees of freedom
     * - Maintains numerical stability and constraint satisfaction
     *
     * @note Can be called multiple times to update diagonal information
     * @note All operations performed on device when GPU execution enabled
     * @note Essential DOF treatment ensures stable constraint handling
     */
    void Setup(const mfem::Vector& diag);

    /**
     * @brief Switch to nodal block Jacobi: invert each node's 3x3 block of the operator.
     *
     * @param node_blocks The 3x3 block B_n of every node n, stored as three true-dof vectors
     *        one after the other (size 3 ndofs). Vector s (s = 0, 1, 2) holds, at the true dof
     *        of component c of node n, B_n(c, (c + s) mod 3); vector 0 is the diagonal. This
     *        "shifted diagonal" layout lets each vector be summed over the elements and the
     *        ranks exactly like the diagonal (NonlinearMechOperator::UpdatePreconditioner()).
     * @param by_vdim True if the true dofs are ordered by vector dimension (component c of
     *        node n at 3 n + c), false if ordered by nodes (at n + nnodes c)
     *
     * @details Mult() then applies y = damping B_n^-1 x node by node. Essential true dofs keep
     * the identity: their row and column of B_n are replaced by those of the identity before
     * the inversion. A singular block is not guarded against. Setup() switches back to the
     * diagonal. The setup is one 3x3 inverse per node and runs on the device.
     */
    void SetupBlocks(const mfem::Vector& node_blocks, const bool by_vdim);

    /// Bytes of the smoother's arrays on this rank (memory report): the diagonal or node-block
    /// inverses, the essential-DOF marker and the work vector
    std::size_t MemoryBytes() const {
        return static_cast<std::size_t>(m_block_inverses.Capacity() + dinv.Capacity() +
                                        residual.Capacity()) *
                   sizeof(double) +
               static_cast<std::size_t>(m_ess_mark.Capacity()) * sizeof(int);
    }

private:
    /** @brief Whether Mult() applies the 3x3 node block inverses (SetupBlocks()) */
    bool m_use_blocks = false;

    /**
     * @brief The damped inverses of the 3x3 node blocks (SetupBlocks()), column-major: entry
     * (c, d) of node n at 9 n + c + 3 d
     */
    mfem::Vector m_block_inverses;

    /** @brief Whether the true dofs are ordered by vector dimension (SetupBlocks()) */
    bool m_by_vdim = false;

    /**
     * @brief 1 for essential true dofs, 0 otherwise; used to put identity rows and columns in
     * the node blocks (SetupBlocks())
     */
    mfem::Array<int> m_ess_mark;

    /** @brief Total number of degrees of freedom in the system */
    const int ndofs;

    /** @brief Diagonal inverse with damping for preconditioning application */
    mfem::Vector dinv;

    /** @brief Damping parameter for stability and convergence control */
    const double damping;

    /** @brief Reference to essential true DOF indices for boundary condition handling */
    const mfem::Array<int>& ess_tdof_list;

    /** @brief Working vector for residual computation in iterative mode */
    mutable mfem::Vector residual;

    /** @brief Pointer to operator for iterative mode residual computation */
    const mfem::Operator* oper;
};

#endif /* mechanics_operator_hpp */
