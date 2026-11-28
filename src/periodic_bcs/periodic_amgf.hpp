#pragma once

#include "mfem.hpp"

#include <memory>

#include "periodic_bcs/periodic_constraints.hpp"

/**
 * @file periodic_amgf.hpp
 * @brief AMG with filtering (AMGF) for the velocity block of the periodic saddle-point system
 *
 * AMGF (MFEM's `AMGFSolver`, "AMG with Filtering", arXiv:2505.18576) adds an exact
 * correction on a small subspace to a BoomerAMG V-cycle:
 * \f[
 *     I - M A = (I - B A)(I - P S P^T A)(I - B A), \qquad S = (P^T A P)^{-1},
 * \f]
 * with B the AMG cycle, A the velocity block (K_e or the augmented K_gamma) and P the Boolean
 * injection of the subspace. Here the subspace is the velocity DOFs the periodic constraint
 * couples (the nonzero columns of C_e): the box surface, where the stiffness alone is soft and AMG
 * does not see the constraint (theory manual §14.3). Its share of the DOFs falls like 1/n for an
 * n^3 mesh. P^T A P is factored by
 * SuperLU_DIST at every SetOperator() (once per Newton iteration), with a minimum degree ordering
 * (MFEM_USE_SUPERLU; SuperLU_DIST's METIS ordering would need ParMETIS).
 *
 * Full assembly only (A must be a HypreParMatrix). The factorization is the one part whose time
 * and memory grow faster than the surface; the subspace size is reported by GetSubspaceSize().
 */

namespace exaconstit::periodic {

#if defined(MFEM_USE_SUPERLU)

/// SuperLU_DIST on a HypreParMatrix (MFEM's SuperLUSolver takes a SuperLURowLocMatrix)
class SuperLUOnHypre : public mfem::Solver {
public:
    explicit SuperLUOnHypre(MPI_Comm comm) : m_comm(comm) {}

    /// Converts op (a HypreParMatrix) and factors it
    void SetOperator(const mfem::Operator& op) override;

    void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
        m_solver->Mult(x, y);
    }

private:
    MPI_Comm m_comm;
    std::unique_ptr<mfem::SuperLURowLocMatrix> m_matrix;
    std::unique_ptr<mfem::SuperLUSolver> m_solver;
};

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
    mfem::AMGFSolver m_amgf;
    SuperLUOnHypre m_subspace_solver;
    /// Injection of the subspace (velocity true DOFs x subspace DOFs)
    std::unique_ptr<mfem::HypreParMatrix> m_P;
};

#endif

} // namespace exaconstit::periodic
