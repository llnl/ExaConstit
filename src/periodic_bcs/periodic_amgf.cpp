#include "periodic_bcs/periodic_amgf.hpp"

#include "utilities/mechanics_log.hpp"

namespace exaconstit::periodic {

#if defined(MFEM_USE_SUPERLU)

void SuperLUOnHypre::SetOperator(const mfem::Operator& op) {
    CALI_CXX_MARK_SCOPE("periodic_amgf_subspace_factor");
    height = op.Height();
    width = op.Width();
    // A new solver each time: the subspace matrix changes values every Newton iteration and its
    // size when the constraint changes
    m_matrix = std::make_unique<mfem::SuperLURowLocMatrix>(op);
    m_solver = std::make_unique<mfem::SuperLUSolver>(m_comm);
    m_solver->SetPrintStatistics(false);
    // Minimum degree on A^T + A: SuperLU_DIST offers its METIS ordering only when built with
    // ParMETIS, which this stack does without (and COLAMD only with HAVE_COLAMD)
    m_solver->SetColumnPermutation(mfem::superlu::MMD_AT_PLUS_A);
    m_solver->SetOperator(*m_matrix);
}

PeriodicAMGF::PeriodicAMGF(PeriodicConstraints& constraints,
                           int dim,
                           bool by_nodes,
                           int print_level)
    : m_constraints(constraints), m_subspace_solver(constraints.GetJacobianBlock().GetComm()) {
    m_amgf.GetAMG().SetSystemsOptions(dim, by_nodes);
    m_amgf.GetAMG().SetPrintLevel(print_level);
    m_amgf.SetFilteredSubspaceSolver(m_subspace_solver);
    UpdateConstraints();
}

void PeriodicAMGF::UpdateConstraints() {
    CALI_CXX_MARK_SCOPE("periodic_amgf_subspace");
    mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
    // Velocity DOFs with a nonzero column in C_e: |C_e|^T 1 > 0 (owned columns, summed over the
    // ranks that hold rows referencing them)
    mfem::HypreParMatrix C_abs(C);
    C_abs.HypreReadWrite();
    hypre_ParCSRMatrix* h = C_abs;
    for (hypre_CSRMatrix* block : {hypre_ParCSRMatrixDiag(h), hypre_ParCSRMatrixOffd(h)}) {
        const int nnz = hypre_CSRMatrixNumNonzeros(block);
        double* data = hypre_CSRMatrixData(block);
        mfem::hypre_forall(nnz, [=] MFEM_HOST_DEVICE(int k) {
            data[k] = data[k] < 0.0 ? -data[k] : data[k];
        });
    }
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

#endif

} // namespace exaconstit::periodic
