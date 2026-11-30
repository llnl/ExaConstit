#include "periodic_bcs/periodic_amgf.hpp"

#include "utilities/mechanics_log.hpp"

#include "periodic_bcs/hypre_matrix_utils.hpp"

namespace exaconstit::periodic {

#if defined(MFEM_USE_SUPERLU)

void SuperLUOnHypre::SetOperator(const mfem::Operator& op) {
    CALI_CXX_MARK_SCOPE("periodic_amgf_subspace_setup");
    const auto* A = dynamic_cast<const mfem::HypreParMatrix*>(&op);
    MFEM_VERIFY(A != nullptr, "SuperLUOnHypre: the subspace matrix must be a HypreParMatrix");
    // Same sparsity as the last matrix (same size, same nonzeros on every rank) and no new ordering
    // asked for (NewOrdering(), once per time step)? Then SuperLU keeps its column ordering
    // (minimum degree on the gathered pattern, the serial part) and refactors. The count is enough:
    // within one constraint the matrix is P^T K_gamma P on a fixed mesh, whose pattern changes only
    // if an entry vanishes or appears, and that changes the count on some rank. (Equal counts with
    // a moved entry would need a drop and a new entry in one update.)
    hypre_ParCSRMatrix* h = *const_cast<mfem::HypreParMatrix*>(A);
    const long long nnz = hypre_CSRMatrixNumNonzeros(hypre_ParCSRMatrixDiag(h)) +
                          hypre_CSRMatrixNumNonzeros(hypre_ParCSRMatrixOffd(h));
    int changed = !m_solver || m_new_ordering || op.Height() != height || nnz != m_nnz;
    m_new_ordering = false;
    MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_MAX, m_comm);
    m_nnz = nnz;
    height = op.Height();
    width = op.Width();
    auto matrix = std::make_unique<mfem::SuperLURowLocMatrix>(op);
    if (changed) {
        // The old solver's destructor still reads its matrix: free the solver first
        m_solver.reset();
        m_solver = std::make_unique<mfem::SuperLUSolver>(m_comm);
        m_solver->SetPrintStatistics(false);
        // Minimum degree on A^T + A: SuperLU_DIST offers its METIS ordering only when built with
        // ParMETIS, which this stack does without (and COLAMD only with HAVE_COLAMD)
        m_solver->SetColumnPermutation(mfem::superlu::MMD_AT_PLUS_A);
    } else {
        m_solver->SetFact(mfem::superlu::SamePattern);
    }
    // The solver frees its old factors here, still through the old matrix: replace it afterwards
    m_solver->SetOperator(*matrix);
    m_matrix = std::move(matrix);
    m_factor_pending = true;
}

void SuperLUOnHypre::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    MFEM_ASSERT(m_solver, "SuperLUOnHypre: SetOperator() was not called");
    if (m_factor_pending) {
        // SuperLU factors at the first solve after SetOperator()
        CALI_CXX_MARK_SCOPE("periodic_amgf_subspace_factor");
        m_factor_pending = false;
        m_solver->Mult(x, y);
        return;
    }
    CALI_CXX_MARK_SCOPE("periodic_amgf_subspace_solve");
    m_solver->Mult(x, y);
}

PeriodicAMGF::PeriodicAMGF(PeriodicConstraints& constraints,
                           int dim,
                           bool by_nodes,
                           int print_level)
    : m_constraints(constraints), m_amg(dim, by_nodes),
      m_subspace_solver(constraints.GetJacobianBlock().GetComm()) {
    // (the subspace needs C_e with its final essential columns: SystemDriver calls
    // UpdateConstraints() again after the essential DOFs are set)
    // FilteredSolver gives the AMG its operator lazily (at the first Mult), which resets hypre's
    // component map; SystemsBoomerAMG re-applies it there (solvers/systems_amg.hpp)
    m_amg.SetPrintLevel(print_level);
    m_amgf.SetSolver(m_amg);
    m_amgf.SetFilteredSubspaceSolver(m_subspace_solver);
    UpdateConstraints();
}

void PeriodicAMGF::UpdateConstraints() {
    CALI_CXX_MARK_SCOPE("periodic_amgf_subspace");
    mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
    // Velocity DOFs with a nonzero column in C_e: |C_e|^T 1 > 0 (owned columns, summed over the
    // ranks that hold rows referencing them)
    mfem::HypreParMatrix C_abs(C);
    ForEachRowEntry(C_abs, [] MFEM_HOST_DEVICE(int, double& v) {
        v = v < 0.0 ? -v : v;
    });
    mfem::Vector ones(C.Height()), column_sum(C.Width());
    ones.UseDevice(true);
    column_sum.UseDevice(true);
    ones = 1.0;
    C_abs.MultTranspose(ones, column_sum);
    const double* sum_h = column_sum.HostRead();
    mfem::Array<int> selected;
    for (int j = 0; j < C.Width(); j++) {
        if (sum_h[j] > 0.0) {
            selected.Append(j);
        }
    }
    std::unique_ptr<mfem::HypreParMatrix> S = RowSelection(
        C.GetComm(), selected, C.ColPart()[0], C.GetGlobalNumCols(), C.ColPart());
    m_P.reset(S->Transpose());
    m_amgf.SetFilteredSubspaceTransferOperator(*m_P);
}

void PeriodicAMGF::SetOperator(const mfem::Operator& op) {
    MFEM_VERIFY(dynamic_cast<const mfem::HypreParMatrix*>(&op) != nullptr,
                "AMGF needs full assembly (the velocity block must be a HypreParMatrix)");
    height = op.Height();
    width = op.Width();
    m_amgf.SetOperator(op);
}

void PeriodicAMGF::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_amgf_Mult");
    m_amgf.Mult(x, y);
}

void PeriodicAMGF::NewStep() {
    m_subspace_solver.NewOrdering();
}

#else

PeriodicAMGF::PeriodicAMGF(PeriodicConstraints& constraints, int, bool, int)
    : m_constraints(constraints) {
    MFEM_ABORT("The AMGF preconditioner needs MFEM built with SuperLU_DIST (MFEM_USE_SUPERLU)");
}

void PeriodicAMGF::UpdateConstraints() {}

void PeriodicAMGF::SetOperator(const mfem::Operator&) {}

void PeriodicAMGF::Mult(const mfem::Vector&, mfem::Vector&) const {}

void PeriodicAMGF::NewStep() {}

#endif

} // namespace exaconstit::periodic
