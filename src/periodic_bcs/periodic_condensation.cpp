#include "periodic_bcs/periodic_condensation.hpp"

#include "fem_operators/mechanics_operator_ext.hpp"
#include "utilities/mechanics_log.hpp"

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"
#include "periodic_bcs/hypre_matrix_utils.hpp"

namespace exaconstit::periodic {

namespace {

/**
 * Entries of N = I + D_S^{-1} C_S below this magnitude are dropped. N is dimensionless (a ratio of
 * dual-basis integrals), so the cut does not depend on the length unit. The dropped entries are
 * round-off: the dual basis makes D diagonal on the kept nodes only up to round-off, and those
 * same-level entries would otherwise keep N from being nilpotent. Dropping them changes C_e Z = 0
 * by at most this much, relatively.
 */
constexpr double NILPOTENT_TOLERANCE = 1.0e-12;

/// The hierarchy face -> edge -> corner gives N^2 = 0; allow one more level before calling it a bug
constexpr int MAX_SERIES_LENGTH = 3;

} // namespace

CondensedSaddlePointSolver::CondensedSaddlePointSolver(
    PeriodicConstraints& constraints,
    std::shared_ptr<mfem::IterativeSolver> krylov,
    std::shared_ptr<mfem::Solver> prec,
    NodeBlocks node_blocks,
    bool by_vdim)
    : mfem::IterativeSolver(constraints.GetJacobianBlock().GetComm()), m_constraints(constraints),
      m_krylov(std::move(krylov)), m_prec(std::move(prec)), m_node_blocks(std::move(node_blocks)),
      m_by_vdim(by_vdim), m_A_operator(*this) {
    MFEM_VERIFY(m_krylov, "CondensedSaddlePointSolver needs a Krylov solver");
    m_condensed_blocks.UseDevice(true);
    for (mfem::Vector* v : {&m_slave_mask,
                            &m_slave_diag,
                            &m_diag_K,
                            &m_r_v,
                            &m_r_lambda,
                            &m_d_v,
                            &m_d_lambda,
                            &m_d_p,
                            &m_work,
                            &m_rhs,
                            &m_w}) {
        v->UseDevice(true);
    }
    UpdateConstraints();
}

void CondensedSaddlePointSolver::UpdateConstraints() {
    CALI_CXX_MARK_SCOPE("periodic_condensation_setup");
    mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
    MPI_Comm comm = C.GetComm();
    const int num_rows = C.Height(), num_v = C.Width();
    height = width = num_v + num_rows;

    // E_S^T: row r -> its slave DOF
    {
        const mfem::Array<HYPRE_BigInt>& slaves = m_constraints.GetRowSlaveTrueDofs();
        MFEM_VERIFY(slaves.Size() == num_rows, "CondensedSaddlePointSolver: slave map size");
        mfem::Array<int> I(num_rows + 1);
        mfem::Array<HYPRE_BigInt> J(num_rows);
        mfem::Vector ones(num_rows);
        for (int r = 0; r < num_rows; r++) {
            I[r] = r;
            J[r] = slaves[r];
            ones(r) = 1.0;
        }
        I[num_rows] = num_rows;
        HYPRE_BigInt row_part[2] = {C.RowPart()[0], C.RowPart()[1]};
        HYPRE_BigInt col_part[2] = {C.ColPart()[0], C.ColPart()[1]};
        m_slave_selection = std::make_unique<mfem::HypreParMatrix>(comm,
                                                                   num_rows,
                                                                   C.GetGlobalNumRows(),
                                                                   C.GetGlobalNumCols(),
                                                                   I.GetData(),
                                                                   J.GetData(),
                                                                   ones.HostRead(),
                                                                   row_part,
                                                                   col_part);
    }
    std::unique_ptr<mfem::HypreParMatrix> E_S(m_slave_selection->Transpose());

    // Slave mask; every slave distinct (mask <= 1) and none essential
    {
        mfem::Vector ones(num_rows);
        ones.UseDevice(true);
        ones = 1.0;
        m_slave_mask.SetSize(num_v);
        E_S->Mult(ones, m_slave_mask);
        const double* mask_h = m_slave_mask.HostRead();
        int bad = 0;
        for (int j = 0; j < num_v; j++) {
            bad += mask_h[j] > 1.5;
        }
        // Host pointer: the essential list is also read on the device (Jacobi smoothers)
        const mfem::Array<int>& ess = m_constraints.GetEssentialTrueDofs();
        const int* ess_h = ess.HostRead();
        for (int k = 0; k < ess.Size(); k++) {
            bad += mask_h[ess_h[k]] > 0.5;
        }
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, comm);
        MFEM_VERIFY(bad == 0,
                    "Periodic condensation: "
                        << bad
                        << " constraint rows share their slave DOF or have an essential one; "
                           "the hierarchy of theory manual §12 should rule this out");
    }

    // C_S = C_e E_S (square, rows x rows) and its diagonal: -D_S
    std::unique_ptr<mfem::HypreParMatrix> C_S(mfem::ParMult(&C, E_S.get(), true));
    mfem::Vector d(num_rows);
    {
        C_S->HostRead();
        hypre_ParCSRMatrix* h = *C_S;
        const hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag(h);
        const HYPRE_Int* I = hypre_CSRMatrixI(diag);
        const HYPRE_Int* J = hypre_CSRMatrixJ(diag);
        const double* data = hypre_CSRMatrixData(diag);
        int bad = 0;
        for (int r = 0; r < num_rows; r++) {
            d(r) = 0.0;
            for (HYPRE_Int k = I[r]; k < I[r + 1]; k++) {
                if (J[k] == r) {
                    d(r) = -data[k];
                }
            }
            bad += !(d(r) > 0.0);
        }
        MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_SUM, comm);
        MFEM_VERIFY(bad == 0,
                    "Periodic condensation: " << bad
                                              << " constraint rows without a positive diagonal "
                                                 "D_ii on their slave DOF");
    }

    // N = I + D_S^{-1} C_S (C_S = -D_S (I - N)), nilpotent once the round-off is dropped
    mfem::Vector ones(num_rows);
    ones = 1.0;
    std::unique_ptr<mfem::HypreParMatrix> I_lambda = DiagonalMatrix(
        comm, ones, C.RowPart(), C.GetGlobalNumRows());
    C_S->InvScaleRows(d);
    std::unique_ptr<mfem::HypreParMatrix> N;
    {
        std::unique_ptr<mfem::HypreParMatrix> N_full(mfem::Add(1.0, *I_lambda, 1.0, *C_S));
        C_S.reset();
        N = DropEntriesBelow(*N_full, NILPOTENT_TOLERANCE);
    }

    // (I - N)^{-1} = I + N + N^2 + ... (finite)
    std::unique_ptr<mfem::HypreParMatrix> series(mfem::Add(1.0, *I_lambda, 1.0, *N));
    std::unique_ptr<mfem::HypreParMatrix> power(mfem::ParMult(N.get(), N.get(), true));
    m_series_length = 1;
    while (power->FNorm() > 0.0) {
        m_series_length++;
        MFEM_VERIFY(m_series_length <= MAX_SERIES_LENGTH,
                    "Periodic condensation: the slave block of the constraint is not nilpotent "
                    "after "
                        << MAX_SERIES_LENGTH << " levels (theory manual §14.7)");
        series.reset(mfem::Add(1.0, *series, 1.0, *power));
        power.reset(mfem::ParMult(N.get(), power.get(), true));
    }
    if (N->FNorm() == 0.0) {
        m_series_length = 0;
    }

    // Q^T = C_S^{-T} E_S^T = -D_S^{-1} series^T E_S^T, Q = (Q^T)^T
    {
        std::unique_ptr<mfem::HypreParMatrix> series_T(series->Transpose());
        m_Qt.reset(mfem::ParMult(series_T.get(), m_slave_selection.get(), true));
    }
    m_Qt->InvScaleRows(d);
    *m_Qt *= -1.0;
    m_Q.reset(m_Qt->Transpose());

    // Z = I - Q C_e and its transpose
    {
        std::unique_ptr<mfem::HypreParMatrix> QC(mfem::ParMult(m_Q.get(), &C, true));
        mfem::Vector ones_v(num_v);
        ones_v = 1.0;
        std::unique_ptr<mfem::HypreParMatrix> I_v = DiagonalMatrix(
            comm, ones_v, C.ColPart(), C.GetGlobalNumCols());
        m_Z.reset(mfem::Add(1.0, *I_v, -1.0, *QC));
    }
    m_Zt.reset(m_Z->Transpose());
    if (!m_prec) {
        // W_0 = Z^T o Z^T; block Jacobi also W_s = Z^T o (P_s Z^T P_s^T) for s = 1, 2
        m_W[0] = HadamardProduct(*m_Zt, *m_Zt);
        for (int shift : {1, 2}) {
            m_W[shift].reset();
            if (!m_node_blocks) {
                continue;
            }
            std::unique_ptr<mfem::HypreParMatrix> P = ComponentShiftMatrix(
                comm, C.ColPart(), C.GetGlobalNumCols(), m_by_vdim, shift);
            std::unique_ptr<mfem::HypreParMatrix> Pt(P->Transpose());
            std::unique_ptr<mfem::HypreParMatrix> PZt(mfem::ParMult(P.get(), m_Zt.get(), true));
            std::unique_ptr<mfem::HypreParMatrix> shifted(mfem::ParMult(PZt.get(), Pt.get(), true));
            m_W[shift] = HadamardProduct(*m_Zt, *shifted);
        }
    }
    m_A_full.reset();
    m_K = nullptr;
    for (mfem::Vector* v :
         {&m_slave_diag, &m_diag_K, &m_r_v, &m_d_v, &m_d_p, &m_work, &m_rhs, &m_w}) {
        v->SetSize(num_v);
    }
    for (mfem::Vector* v : {&m_r_lambda, &m_d_lambda}) {
        v->SetSize(num_rows);
    }
    if (!m_prec) {
        // EA / PA: ExaConstit's Jacobi smoother on the condensed diagonal (set in SetOperator)
        m_diag_K = 1.0;
        m_jacobi = std::make_shared<MechOperatorJacobiSmoother>(
            m_diag_K, m_constraints.GetEssentialTrueDofs());
    }
}

void CondensedSaddlePointSolver::SetOperator(const mfem::Operator& op) {
    CALI_CXX_MARK_SCOPE("periodic_condensation_operator");
    const auto* jacobian = dynamic_cast<const SaddlePointJacobian*>(&op);
    MFEM_VERIFY(jacobian != nullptr,
                "CondensedSaddlePointSolver needs the SaddlePointJacobian of "
                "ConstrainedMechOperator");
    MFEM_VERIFY(jacobian->Height() == height, "CondensedSaddlePointSolver: size mismatch");
    m_K = &jacobian->GetVelocityBlock();

    // Pi_S Delta = diag(K_e) on the slave DOFs
    m_K->AssembleDiagonal(m_diag_K);
    {
        const auto mask = m_slave_mask.Read();
        const auto dK = m_diag_K.Read();
        auto s = m_slave_diag.Write();
        mfem::forall(m_slave_diag.Size(), [=] MFEM_HOST_DEVICE(int j) {
            s[j] = mask[j] * dK[j];
        });
    }

    const auto* K_hypre = dynamic_cast<const mfem::HypreParMatrix*>(m_K);
    if (m_prec) {
        MFEM_VERIFY(K_hypre != nullptr,
                    "CondensedSaddlePointSolver: a hypre preconditioner needs full assembly");
        // Z^T K_e Z + E_S diag(E_S^T Delta) E_S^T; the slave diagonal is surface-sized
        m_A_full.reset(); // at most one condensed matrix alive (it is the size of K_e)
        std::unique_ptr<mfem::HypreParMatrix> ZtKZ(mfem::RAP(K_hypre, m_Z.get()));
        mfem::Vector slave_values(m_slave_selection->Height());
        slave_values.UseDevice(true);
        m_slave_selection->Mult(m_diag_K, slave_values);
        mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
        std::unique_ptr<mfem::HypreParMatrix> D_lambda = DiagonalMatrix(
            C.GetComm(), slave_values, C.RowPart(), C.GetGlobalNumRows());
        std::unique_ptr<mfem::HypreParMatrix> slave_block(
            mfem::RAP(D_lambda.get(), m_slave_selection.get()));
        m_A_full.reset(mfem::Add(1.0, *ZtKZ, 1.0, *slave_block));
        m_krylov->SetPreconditioner(*m_prec);
        m_krylov->SetOperator(*m_A_full);
    } else {
        if (m_node_blocks) {
            // Block Jacobi: shifted diagonal s of the condensed node blocks = W_s (that of K_e),
            // plus Pi_S Delta on the diagonal (s = 0)
            const mfem::Vector& blocks = m_node_blocks();
            const int n = m_diag_K.Size();
            MFEM_VERIFY(blocks.Size() == 3 * n, "CondensedSaddlePointSolver: node block size");
            m_condensed_blocks.SetSize(3 * n);
            mfem::Vector t(n), t_condensed(n);
            t.UseDevice(true);
            t_condensed.UseDevice(true);
            for (int shift = 0; shift < 3; shift++) {
                CopyFromBlock(blocks, shift * n, t);
                m_W[shift]->Mult(t, t_condensed);
                if (shift == 0) {
                    t_condensed += m_slave_diag;
                }
                CopyIntoBlock(m_condensed_blocks, shift * n, t_condensed);
            }
            m_jacobi->SetupBlocks(m_condensed_blocks, m_by_vdim);
        } else {
            // diag(Z^T K Z) ~ (Z o Z)^T diag(K) (exact unless two slaves of one column share an
            // element), plus Pi_S Delta
            mfem::Vector condensed_diag(m_diag_K.Size());
            condensed_diag.UseDevice(true);
            m_W[0]->Mult(m_diag_K, condensed_diag);
            condensed_diag += m_slave_diag;
            m_jacobi->Setup(condensed_diag);
        }
        m_A_operator.SetTangent(*m_K);
        m_krylov->SetPreconditioner(*m_jacobi);
        m_krylov->SetOperator(m_A_operator);
    }
}

void CondensedSaddlePointSolver::CondensedTangent::Mult(const mfem::Vector& x,
                                                        mfem::Vector& y) const {
    // y = Z^T K Z x + Pi_S Delta x
    m_owner.m_Z->Mult(x, m_Zx);
    m_K->Mult(m_Zx, m_KZx);
    m_owner.m_Zt->Mult(m_KZx, y);
    const auto s = m_owner.m_slave_diag.Read();
    const auto X = x.Read();
    auto Y = y.ReadWrite();
    mfem::forall(y.Size(), [=] MFEM_HOST_DEVICE(int j) {
        Y[j] += s[j] * X[j];
    });
}

void CondensedSaddlePointSolver::Mult(const mfem::Vector& r, mfem::Vector& d) const {
    CALI_CXX_MARK_SCOPE("periodic_condensation_solve");
    MFEM_VERIFY(m_K != nullptr, "CondensedSaddlePointSolver: SetOperator() was not called");
    const int num_v = m_r_v.Size();
    CopyFromBlock(r, 0, m_r_v);
    CopyFromBlock(r, num_v, m_r_lambda);

    // d_p = Q r_lambda: satisfies the constraint rows
    m_Q->Mult(m_r_lambda, m_d_p);
    // rhs = Z^T (r_v - K d_p)
    m_K->Mult(m_d_p, m_work);
    m_work.Neg();
    m_work += m_r_v;
    m_Zt->Mult(m_work, m_rhs);

    // Condensed SPD solve, with this solver's (Newton-adapted) tolerances
    m_krylov->SetRelTol(rel_tol);
    m_krylov->SetAbsTol(abs_tol);
    m_krylov->SetMaxIter(max_iter);
    m_w = 0.0;
    m_krylov->Mult(m_rhs, m_w);
    final_iter = m_krylov->GetNumIterations();
    converged = m_krylov->GetConverged();
    final_norm = m_krylov->GetFinalNorm();

    // d_v = d_p + Z w
    m_Z->Mult(m_w, m_d_v);
    m_d_v += m_d_p;
    // d_lambda = Q^T (r_v - K d_v)
    m_K->Mult(m_d_v, m_work);
    m_work.Neg();
    m_work += m_r_v;
    m_Qt->Mult(m_work, m_d_lambda);

    d.SetSize(height);
    d.UseDevice(true);
    CopyIntoBlock(d, 0, m_d_v);
    CopyIntoBlock(d, num_v, m_d_lambda);
}

} // namespace exaconstit::periodic
