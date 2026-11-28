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
 * SetOperator()), with a minimum degree ordering kept while the pattern does not change
 * (MFEM_USE_SUPERLU). The factorization is the part whose time and memory grow fastest with the
 * mesh (phase6_report.md has the measurements); GetSubspaceSize() reports the subspace.
 *
 * Full assembly and CPU only: A must be a HypreParMatrix, and SuperLU solves on the host. For CG
 * with periodic BCs (the condensed solve, periodic_condensation.hpp) AMGF is not needed: plain AMG
 * applies to the condensed matrix.
 */

namespace exaconstit::periodic {

#if defined(MFEM_USE_SUPERLU)

/**
 * @brief SuperLU_DIST on a HypreParMatrix (MFEM's SuperLUSolver takes a SuperLURowLocMatrix)
 *
 * Column ordering: minimum degree on A^T + A (MMD_AT_PLUS_A), because SuperLU_DIST's METIS
 * ordering needs ParMETIS. Without ParMETIS, SuperLU_DIST also gathers the matrix pattern on every
 * rank to order it (a §7.1 exception, measured in phase6_report.md). While the matrix keeps its
 * size and nonzeros, the ordering is kept and only the factors are recomputed.
 */
class SuperLUOnHypre : public mfem::Solver {
public:
    explicit SuperLUOnHypre(MPI_Comm comm) : m_comm(comm) {}

    /// Converts op (a HypreParMatrix); the factorization happens at the next Mult()
    void SetOperator(const mfem::Operator& op) override;

    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

private:
    MPI_Comm m_comm;
    std::unique_ptr<mfem::SuperLURowLocMatrix> m_matrix;
    std::unique_ptr<mfem::SuperLUSolver> m_solver;
    /// Local nonzeros of the last matrix (pattern-reuse check)
    long long m_nnz = -1;
    /// SetOperator() was called and the next Mult() factors
    mutable bool m_factor_pending = false;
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

    void Mult(const mfem::Vector& x, mfem::Vector& y) const override;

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
