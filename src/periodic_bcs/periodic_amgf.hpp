#pragma once

#include "solvers/systems_amg.hpp"

#include "mfem.hpp"

#include <memory>

#include "periodic_bcs/periodic_constraints.hpp"

/**
 * @file periodic_amgf.hpp
 * @brief AMG with filtering (AMGF) for the velocity block of the periodic saddle-point system
 *
 * AMGF ("AMG with Filtering", arXiv:2505.18576; MFEM's `FilteredSolver`) adds an exact
 * correction on a subspace to a BoomerAMG V-cycle B:
 * \f[
 *     I - M A = (I - B A)(I - P A_s^{-1} P^T A)(I - B A), \qquad A_s = P^T A P,
 * \f]
 * with A the velocity block (K_e or the augmented K_gamma) and P the Boolean injection of the
 * subspace: the velocity DOFs the periodic constraint couples (the nonzero columns of C_e, i.e. the
 * box surface). Why those: K_e alone describes a box held only at its corners, so its surface DOFs
 * are held mainly by the constraint that couples opposite faces. AMG coarsens from the local
 * stiffness graph and misses that coupling, so those DOFs are solved exactly instead (theory
 * manual §14.3). The subspace is about 6/n of the DOFs of an n^3 hex mesh (45 % at n = 10).
 *
 * A_s is factored by SuperLU_DIST once per Newton iteration (at the first application after
 * SetOperator()), with a minimum degree ordering computed at the first factorization of each time
 * step (NewStep()) and kept for the rest of the step while the pattern does not change
 * (MFEM_USE_SUPERLU). The factorization is the part whose time and memory grow fastest with the
 * mesh; GetSubspaceSize() reports the subspace.
 *
 * Full assembly only: A must be a HypreParMatrix. For CG with periodic BCs (the condensed solve,
 * periodic_condensation.hpp) AMGF is not needed: plain AMG applies to the condensed matrix.
 *
 * GPU rtmodel (option validation allows it only with SuperLU_DIST built with GPU support): the AMG
 * cycle, the products with A and P and A_s = P^T A P run in hypre on the device. SuperLU_DIST takes
 * its matrix and right-hand side on the host, so A_s is copied to the host once per Newton
 * iteration (SuperLURowLocMatrix), and every application moves P^T r to the host and A_s^{-1} P^T r
 * back (vectors of the subspace size; MFEM's SuperLUSolver::Mult and hypre's Mult handle the
 * validity flags). SuperLU_DIST then runs the Schur complement updates of the factorization on
 * the GPU; its triangular solves, which run at every application, stay on the host unless the
 * environment sets SUPERLU_ACC_SOLVE=1. MFEM must value-initialize SuperLUSolver's solve structure
 * (developers_guide.md), or SuperLU_DIST frees uninitialized device pointers at each
 * refactorization.
 */

namespace exaconstit::periodic {

#if defined(MFEM_USE_SUPERLU)

/**
 * @brief SuperLU_DIST on a HypreParMatrix (MFEM's SuperLUSolver takes a SuperLURowLocMatrix)
 *
 * Column ordering: minimum degree on A^T + A (MMD_AT_PLUS_A), because SuperLU_DIST's METIS
 * ordering needs ParMETIS. Without ParMETIS, SuperLU_DIST also gathers the matrix pattern on every
 * rank to order it, so its memory is not proportional to the rank's boundary. While the matrix
 * keeps its size and nonzeros, the ordering is kept and only the factors are recomputed, until
 * NewOrdering() asks for a fresh one.
 *
 * Why a fresh ordering per time step: SuperLU_DIST computes the column permutation on Pr A, with
 * Pr the MC64 row permutation of the current values, and keeps it under SamePattern. Reusing it
 * for a whole boundary condition segment would make every step's factors depend on the matrix of
 * the segment's first step, which a restarted run does not have; ordered per step, both runs
 * order from the same matrix and a restart continues bitwise.
 */
class SuperLUOnHypre : public mfem::Solver {
public:
    /// @param comm Communicator of the matrices to factor
    explicit SuperLUOnHypre(MPI_Comm comm) : m_comm(comm) {}

    /// Converts op (a HypreParMatrix); the factorization happens at the next Mult()
    void SetOperator(const mfem::Operator& op) override;

    /// y = A^-1 x; factors first if SetOperator() was called since the last factorization
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

    /// The next SetOperator() computes a new column ordering (also for an unchanged pattern)
    void NewOrdering() {
        m_new_ordering = true;
    }

private:
    MPI_Comm m_comm;
    /// The matrix in SuperLU_DIST's row-distributed format
    std::unique_ptr<mfem::SuperLURowLocMatrix> m_matrix;
    /// The SuperLU_DIST solver and its factors
    std::unique_ptr<mfem::SuperLUSolver> m_solver;
    /// Local nonzeros of the last matrix (pattern-reuse check)
    long long m_nnz = -1;
    /// SetOperator() was called and the next Mult() factors
    mutable bool m_factor_pending = false;
    /// NewOrdering() was called: the next SetOperator() orders afresh
    bool m_new_ordering = false;
};

#endif

/**
 * @brief AMGF on the velocity block (declared in every build; without MFEM_USE_SUPERLU the
 *        constructor aborts, and option validation refuses `preconditioner = "AMGF"` first)
 */
class PeriodicAMGF : public mfem::Solver {
public:
    /**
     * @param constraints  The periodic constraint (its C_e defines the subspace)
     * @param dim          Velocity components (AMG systems options)
     * @param by_nodes     Velocity ordering of the finite element space
     * @param print_level  BoomerAMG print level
     */
    PeriodicAMGF(PeriodicConstraints& constraints, int dim, bool by_nodes, int print_level);

    /// Rebuild the subspace after the constraint changed (PeriodicConstraints::SetMask ...)
    void UpdateConstraints();

    /// A (a HypreParMatrix); the AMG setup and the subspace factorization happen at the first Mult
    void SetOperator(const mfem::Operator& op) override;

    /// y = M x, one AMGF cycle (collective)
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

    /**
     * @brief Start of a time step: the next factorization of the subspace matrix orders afresh
     *
     * @details SystemDriver::Solve() calls this before the first attempt of every step, so the
     * factors of a step depend only on that step's matrices, as in a restarted run (see
     * SuperLUOnHypre).
     */
    void NewStep();

    /// Global number of subspace DOFs
    HYPRE_BigInt GetSubspaceSize() const {
        return m_P ? m_P->GetGlobalNumCols() : 0;
    }

private:
    PeriodicConstraints& m_constraints;
    /// Injection of the subspace (velocity true DOFs x subspace DOFs)
    std::unique_ptr<mfem::HypreParMatrix> m_P;
#if defined(MFEM_USE_SUPERLU)
    /// The AMG cycle of AMGF (keeps the velocity component map)
    SystemsBoomerAMG m_amg;
    /// AMGF itself: MFEM's FilteredSolver with m_amg as its cycle. (mfem::AMGFSolver is this
    /// with a plain HypreBoomerAMG, which cannot be replaced and loses the component map.)
    mfem::FilteredSolver m_amgf;
    SuperLUOnHypre m_subspace_solver;
#endif
};

} // namespace exaconstit::periodic
