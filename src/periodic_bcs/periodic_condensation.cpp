#include "periodic_bcs/periodic_condensation.hpp"

#include "fem_operators/mechanics_operator_ext.hpp"
#include "utilities/mechanics_log.hpp"

#include "mfem/general/reducers.hpp"

#include <limits>

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"
#include "periodic_bcs/hypre_matrix_utils.hpp"
#include "periodic_bcs/rigid_mode_correction.hpp"

namespace exaconstit::periodic {

namespace {

/**
 * Entries of L = I + D_nm^{-1} C_nm below this magnitude are dropped. L is dimensionless (a ratio
 * of dual-basis integrals), so the cut does not depend on the length unit. The dropped entries are
 * round-off: the dual basis makes D diagonal on the kept nodes only up to round-off, and those
 * same-level entries would otherwise keep L from being nilpotent. Dropping them changes C_e Z = 0
 * by at most this much, relatively.
 */
constexpr double NILPOTENT_TOLERANCE = 1.0e-12;

/// The hierarchy face -> edge -> corner gives L^2 = 0; allow one more level before calling it a bug
constexpr int MAX_SERIES_LENGTH = 3;

// Kernels of the private members below live here: nvcc does not allow an extended __host__
// __device__ lambda in a private member function or in a member of a private nested class.

/// y += w x entry-wise
void AddMultipliedEntries(const mfem::Vector& w, const mfem::Vector& x, mfem::Vector& y) {
    const auto W = w.Read();
    const auto X = x.Read();
    auto Y = y.ReadWrite();
    mfem::forall(y.Size(), [=] MFEM_HOST_DEVICE(int i) {
        Y[i] += W[i] * X[i];
    });
}

/// y = (1 - mask) x entry-wise, the kept entries of x (mask empty: no non-mortar DOF, y = x)
void KeepUnmasked(const mfem::Vector& mask, const mfem::Vector& x, mfem::Vector& y) {
    const bool has_mask = mask.Size() > 0;
    const auto X = x.Read();
    const auto M = has_mask ? mask.Read() : nullptr;
    auto Y = y.Write();
    mfem::forall(x.Size(), [=] MFEM_HOST_DEVICE(int i) {
        Y[i] = has_mask ? (1.0 - M[i]) * X[i] : X[i];
    });
}

/**
 * out = keep (t + out) + (diagonal ? mask t : 0) entry-wise (CondensedDiagonal()). Shift 0
 * (diagonal) uses keep = 1 - mask; the shifts 1, 2 their keep_shifted. An empty mask (no
 * non-mortar DOF on this rank) means mask = 0 and keep = 1, and keep_shifted is then empty too.
 */
void CombineCondensedDiagonal(const mfem::Vector& keep_shifted,
                              const mfem::Vector& mask,
                              bool diagonal,
                              const mfem::Vector& t,
                              mfem::Vector& out) {
    const bool has_mask = mask.Size() > 0;
    const auto T = t.Read();
    const auto K = (has_mask && !diagonal) ? keep_shifted.Read() : nullptr;
    const auto M = has_mask ? mask.Read() : nullptr;
    auto O = out.ReadWrite();
    mfem::forall(t.Size(), [=] MFEM_HOST_DEVICE(int i) {
        const double m = has_mask ? M[i] : 0.0;
        const double keep = !has_mask ? 1.0 : (diagonal ? 1.0 - m : K[i]);
        O[i] = keep * (T[i] + O[i]) + (diagonal ? m * T[i] : 0.0);
    });
}

/// Adds delta[i] to the diagonal entry of every row i of A's diag block with mask[i] != 0, in
/// hypre's memory and execution space. Returns the number of such rows on this rank that store no
/// diagonal entry (left unchanged). One reduction kernel; the row search ends at the diagonal,
/// which hypre's square products keep first.
int AddToDiagonalEntries(mfem::HypreParMatrix& A,
                         const mfem::Vector& mask,
                         const mfem::Vector& delta,
                         mfem::Array<int>& work) {
    A.HypreReadWrite();
    hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag(static_cast<hypre_ParCSRMatrix*>(A));
    const HYPRE_Int* row_start = hypre_CSRMatrixI(diag);
    const HYPRE_Int* col = hypre_CSRMatrixJ(diag);
    double* data = hypre_CSRMatrixData(diag);
    const bool on_device = mfem::HypreUsingGPU();
    const auto M = mask.Read(on_device);
    const auto D = delta.Read(on_device);
    int missing = 0;
    mfem::reduce(
        A.Height(),
        missing,
        [=] MFEM_HOST_DEVICE(int i, int& count) {
            if (M[i] == 0.0) {
                return;
            }
            for (HYPRE_Int k = row_start[i]; k < row_start[i + 1]; k++) {
                if (col[k] == i) {
                    data[k] += D[i];
                    return;
                }
            }
            count += 1;
        },
        mfem::SumReducer<int>{},
        on_device,
        work);
    return missing;
}

/// delta[i] on every row i of A's diag block with mask[i] != 0 that stores no diagonal entry, 0 on
/// every other row (in hypre's memory and execution space)
void MissingDiagonalEntries(mfem::HypreParMatrix& A,
                            const mfem::Vector& mask,
                            const mfem::Vector& delta,
                            mfem::Vector& out) {
    A.HypreRead();
    const hypre_CSRMatrix* diag = hypre_ParCSRMatrixDiag(static_cast<hypre_ParCSRMatrix*>(A));
    const HYPRE_Int* row_start = hypre_CSRMatrixI(diag);
    const HYPRE_Int* col = hypre_CSRMatrixJ(diag);
    const bool on_device = mfem::HypreUsingGPU();
    const auto M = mask.Read(on_device);
    const auto D = delta.Read(on_device);
    auto O = out.Write(on_device);
    mfem::hypre_forall(A.Height(), [=] MFEM_HOST_DEVICE(int i) {
        bool found = false;
        for (HYPRE_Int k = row_start[i]; k < row_start[i + 1] && !found; k++) {
            found = col[k] == i;
        }
        O[i] = (M[i] == 0.0 || found) ? 0.0 : D[i];
    });
}

} // namespace

CondensedSaddlePointSolver::CondensedSaddlePointSolver(
    PeriodicConstraints& constraints,
    std::shared_ptr<mfem::IterativeSolver> krylov,
    std::shared_ptr<mfem::Solver> prec,
    NodeBlocks node_blocks)
    : mfem::IterativeSolver(constraints.GetJacobianBlock().GetComm()), m_constraints(constraints),
      m_krylov(std::move(krylov)), m_prec(std::move(prec)), m_node_blocks(std::move(node_blocks)),
      m_by_vdim(constraints.VelocityByVDim()), m_A_operator(*this) {
    MFEM_VERIFY(m_krylov, "CondensedSaddlePointSolver needs a Krylov solver");
    m_condensed_blocks.UseDevice(true);
    for (mfem::Vector* v : {&m_nonmortar_mask,
                            &m_nonmortar_diag,
                            &m_r_v,
                            &m_r_lambda,
                            &m_d_lambda,
                            &m_d_p,
                            &m_work,
                            &m_rhs,
                            &m_w,
                            &m_work_lambda,
                            &m_work_lambda2}) {
        v->UseDevice(true);
    }
    for (mfem::Vector& v : m_keep_mask) {
        v.UseDevice(true);
    }
}

void CondensedSaddlePointSolver::UpdateConstraints() {
    // Rebuilt by the next SetOperator() (or Setup()): the driver changes the essential DOFs and the
    // mask together, and the constructor runs before the essential DOFs are final
    m_built = false;
    m_K = nullptr;
    m_A_full.reset();
}

void CondensedSaddlePointSolver::Setup() {
    if (m_built) {
        return;
    }
    CALI_CXX_MARK_SCOPE("periodic_condensation_setup");
    mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
    MPI_Comm comm = C.GetComm();
    const int num_rows = C.Height(), num_v = C.Width();
    height = width = num_v + num_rows;

    // E_nm^T: row r -> its non-mortar DOF
    {
        const mfem::Array<HYPRE_BigInt>& nonmortar_tdofs = m_constraints.GetRowNonmortarTrueDofs();
        MFEM_VERIFY(nonmortar_tdofs.Size() == num_rows,
                    "CondensedSaddlePointSolver: non-mortar map size");
        mfem::Array<int> I(num_rows + 1);
        mfem::Array<HYPRE_BigInt> J(num_rows);
        mfem::Vector ones(num_rows);
        for (int r = 0; r < num_rows; r++) {
            I[r] = r;
            J[r] = nonmortar_tdofs[r];
            ones(r) = 1.0;
        }
        I[num_rows] = num_rows;
        HYPRE_BigInt row_part[2] = {C.RowPart()[0], C.RowPart()[1]};
        HYPRE_BigInt col_part[2] = {C.ColPart()[0], C.ColPart()[1]};
        m_nonmortar_selection = std::make_unique<mfem::HypreParMatrix>(comm,
                                                                       num_rows,
                                                                       C.GetGlobalNumRows(),
                                                                       C.GetGlobalNumCols(),
                                                                       I.GetData(),
                                                                       J.GetData(),
                                                                       ones.HostRead(),
                                                                       row_part,
                                                                       col_part);
    }
    std::unique_ptr<mfem::HypreParMatrix> E_nm(m_nonmortar_selection->Transpose());

    // Non-mortar mask; every non-mortar distinct (mask <= 1) and none essential
    {
        mfem::Vector ones(num_rows);
        ones.UseDevice(true);
        ones = 1.0;
        m_nonmortar_mask.SetSize(num_v);
        E_nm->Mult(ones, m_nonmortar_mask);
        const double* mask_h = m_nonmortar_mask.HostRead();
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
                        << " constraint rows share their non-mortar DOF or have an essential one; "
                           "the hierarchy of theory manual §12 should rule this out");
        // A rank without non-mortar DOFs (e.g. one without periodic boundary) keeps no mask: the
        // kernels below then read mask = 0 and keep = 1 without a velocity-sized vector
        bool any = false;
        for (int j = 0; j < num_v && !any; j++) {
            any = mask_h[j] != 0.0;
        }
        if (!any) {
            m_nonmortar_mask.Destroy();
            m_nonmortar_mask.UseDevice(true);
        }
    }

    // C_nm = C_e E_nm (square, rows x rows) and its diagonal: -D_nm
    std::unique_ptr<mfem::HypreParMatrix> C_nm(mfem::ParMult(&C, E_nm.get(), true));
    mfem::Vector d(num_rows);
    {
        // Host view of C_nm (setup only; see hypre_matrix_utils.hpp)
        C_nm->HostRead();
        hypre_ParCSRMatrix* h = *C_nm;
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
                                                 "D_ii on their non-mortar DOF");
    }

    // L = I + D_nm^{-1} C_nm (C_nm = -D_nm (I - L)), nilpotent once the round-off is dropped
    mfem::Vector ones(num_rows);
    ones = 1.0;
    std::unique_ptr<mfem::HypreParMatrix> I_lambda = DiagonalMatrix(
        comm, ones, C.RowPart(), C.GetGlobalNumRows());
    C_nm->InvScaleRows(d);
    std::unique_ptr<mfem::HypreParMatrix> L;
    {
        std::unique_ptr<mfem::HypreParMatrix> L_full(mfem::Add(1.0, *I_lambda, 1.0, *C_nm));
        C_nm.reset();
        L = DropEntriesBelow(*L_full, NILPOTENT_TOLERANCE);
    }

    // (I - L)^{-1} = I + L + L^2 + ... (finite)
    std::unique_ptr<mfem::HypreParMatrix> series(mfem::Add(1.0, *I_lambda, 1.0, *L));
    std::unique_ptr<mfem::HypreParMatrix> power(mfem::ParMult(L.get(), L.get(), true));
    m_series_length = 1;
    while (power->FNorm() > 0.0) {
        m_series_length++;
        MFEM_VERIFY(
            m_series_length <= MAX_SERIES_LENGTH,
            "Periodic condensation: the non-mortar block of the constraint is not nilpotent "
            "after "
                << MAX_SERIES_LENGTH << " levels (theory manual §14.7)");
        series.reset(mfem::Add(1.0, *series, 1.0, *power));
        power.reset(mfem::ParMult(L.get(), power.get(), true));
    }
    if (L->FNorm() == 0.0) {
        m_series_length = 0;
    }

    // C_nm^{-1} = -series D_nm^{-1}: built as its transpose -D_nm^{-1} series^T (a row scaling)
    m_Cnm_inv_T.reset(series->Transpose());
    m_Cnm_inv_T->InvScaleRows(d);
    *m_Cnm_inv_T *= -1.0;
    m_Cnm_inv.reset(m_Cnm_inv_T->Transpose());
    const bool has_nonmortar = m_nonmortar_mask.Size() > 0;
    // EA / PA block Jacobi: keep_mask[s - 1](n, c) = 1 if (n, c) and (n, c + s) are both kept (not
    // non-mortar DOFs), s = 1, 2. Not stored for s = 0 (keep = 1 - mask), nor without block
    // Jacobi or non-mortar DOFs on this rank (keep = 1).
    for (int shift = 1; shift < 3; shift++) {
        mfem::Vector& keep_shifted = m_keep_mask[shift - 1];
        keep_shifted.Destroy();
        keep_shifted.UseDevice(true);
        if (m_prec || !m_node_blocks || !has_nonmortar) {
            continue;
        }
        keep_shifted.SetSize(num_v);
        const auto mask = m_nonmortar_mask.Read();
        auto keep = keep_shifted.Write();
        const bool by_vdim = m_by_vdim;
        mfem::forall(num_v, [=] MFEM_HOST_DEVICE(int i) {
            const int j = ShiftedComponentIndex(i, num_v, by_vdim, shift);
            keep[i] = (1.0 - mask[i]) * (1.0 - mask[j]);
        });
    }
    // Pi_R: the identity on the kept DOFs, with no entry (not even a zero) on the non-mortar DOFs
    std::unique_ptr<mfem::HypreParMatrix> Pi_R;
    {
        mfem::Vector keep(num_v), ones(num_v);
        keep.UseDevice(true);
        ones.UseDevice(true);
        ones = 1.0;
        KeepUnmasked(m_nonmortar_mask, ones, keep);
        std::unique_ptr<mfem::HypreParMatrix> with_zeros = DiagonalMatrix(
            comm, keep, C.ColPart(), C.GetGlobalNumCols());
        Pi_R = DropEntriesBelow(*with_zeros, std::numeric_limits<double>::min());
    }
    // Y = C_nm^{-1} C_R, C_R = C_e Pi_R (the kept columns): one row per constraint. Then
    // Z = Pi_R - E_nm Y exactly (the non-mortar columns of C_nm^{-1} C_e are the identity), with no
    // stored entry in a non-mortar row or column, so Z^T K Z has none either.
    {
        std::unique_ptr<mfem::HypreParMatrix> CPi(mfem::ParMult(&C, Pi_R.get(), true));
        std::unique_ptr<mfem::HypreParMatrix> C_R = DropEntriesBelow(
            *CPi, std::numeric_limits<double>::min());
        m_Y.reset(mfem::ParMult(m_Cnm_inv.get(), C_R.get(), true));
    }
    // Kept only for full assembly (the Z of each RAP), where it is small next to K_e
    m_Pi_R = m_prec ? std::move(Pi_R) : nullptr;

    // EA / PA: the Jacobi weights V_s = Y o (R_s Y P_s^T) (theory manual §14.7), all with one row
    // per constraint. P_s permutes component c to c + s within a node (n x n, setup only); R_s =
    // E_nm^T P_s E_nm pairs the row of non-mortar (m, c) with the row of non-mortar (m, c + s), if
    // any.
    for (auto& V : m_V) {
        V.reset();
    }
    if (!m_prec) {
        m_V[0] = HadamardProduct(*m_Y, *m_Y);
        for (int shift : {1, 2}) {
            if (!m_node_blocks) {
                continue;
            }
            std::unique_ptr<mfem::HypreParMatrix> P = ComponentShiftMatrix(
                comm, C.ColPart(), C.GetGlobalNumCols(), m_by_vdim, shift);
            std::unique_ptr<mfem::HypreParMatrix> Pt(P->Transpose());
            std::unique_ptr<mfem::HypreParMatrix> SP(
                mfem::ParMult(m_nonmortar_selection.get(), P.get(), true));
            std::unique_ptr<mfem::HypreParMatrix> R(mfem::ParMult(SP.get(), E_nm.get(), true));
            std::unique_ptr<mfem::HypreParMatrix> RY(mfem::ParMult(R.get(), m_Y.get(), true));
            std::unique_ptr<mfem::HypreParMatrix> RYPt(mfem::ParMult(RY.get(), Pt.get(), true));
            m_V[shift] = HadamardProduct(*m_Y, *RYPt);
        }
    }
    // EA / PA: Pi_nm Delta, applied with the condensed matrix (SetOperator()), on ranks with
    // non-mortar DOFs only. Full assembly adds it to the matrix and keeps no copy.
    m_nonmortar_diag.Destroy();
    m_nonmortar_diag.UseDevice(true);
    if (!m_prec && has_nonmortar) {
        m_nonmortar_diag.SetSize(num_v);
    }
    // The work vectors of Mult() are sized there, at its first call (SolveCondensed() and the
    // Apply*() methods do not use them)
    for (mfem::Vector* v : {&m_r_v, &m_d_p, &m_work, &m_rhs, &m_w, &m_r_lambda, &m_d_lambda}) {
        v->Destroy();
        v->UseDevice(true);
    }
    for (mfem::Vector* v : {&m_work_lambda, &m_work_lambda2}) {
        v->SetSize(num_rows);
    }
    if (!m_prec) {
        // EA / PA: ExaConstit's Jacobi smoother on the condensed diagonal (set in SetOperator)
        mfem::Vector ones(num_v);
        ones.UseDevice(true);
        ones = 1.0;
        m_jacobi = std::make_shared<MechOperatorJacobiSmoother>(
            ones, m_constraints.GetEssentialTrueDofs());
    }
    {
        // Rigid body modes on the DOFs the condensed solve changes: not the non-mortar DOFs
        // (w is zero there) and not the essential ones (§14.8)
        mfem::Vector select(num_v), ones(num_v);
        select.UseDevice(true);
        ones.UseDevice(true);
        ones = 1.0;
        KeepUnmasked(m_nonmortar_mask, ones, select);
        select.SetSubVector(m_constraints.GetEssentialTrueDofs(), 0.0);
        m_rigid = RigidModeCorrection::ForConstraints(m_constraints, select);
    }
    m_built = true;
}

void CondensedSaddlePointSolver::ApplyQ(const mfem::Vector& y, mfem::Vector& x) const {
    MFEM_ASSERT(m_built, "CondensedSaddlePointSolver: call Setup() first");
    m_Cnm_inv->Mult(y, m_work_lambda);
    m_nonmortar_selection->MultTranspose(m_work_lambda, x);
}

void CondensedSaddlePointSolver::ApplyQt(const mfem::Vector& x, mfem::Vector& y) const {
    MFEM_ASSERT(m_built, "CondensedSaddlePointSolver: call Setup() first");
    m_nonmortar_selection->Mult(x, m_work_lambda);
    m_Cnm_inv->MultTranspose(m_work_lambda, y);
}

void CondensedSaddlePointSolver::ApplyZ(const mfem::Vector& x, mfem::Vector& y) const {
    MFEM_ASSERT(m_built, "CondensedSaddlePointSolver: call Setup() first");
    CALI_CXX_MARK_SCOPE("periodic_condensation_Z");
    // y = Pi_R x - E_nm (Y x)
    m_Y->Mult(x, m_work_lambda2);
    KeepEntries(x, y);
    m_nonmortar_selection->MultTranspose(-1.0, m_work_lambda2, 1.0, y);
}

void CondensedSaddlePointSolver::ApplyZt(const mfem::Vector& x, mfem::Vector& y) const {
    MFEM_ASSERT(m_built, "CondensedSaddlePointSolver: call Setup() first");
    CALI_CXX_MARK_SCOPE("periodic_condensation_Zt");
    // y = Pi_R x - Y^T (E_nm^T x)
    m_nonmortar_selection->Mult(x, m_work_lambda2);
    KeepEntries(x, y);
    m_Y->MultTranspose(-1.0, m_work_lambda2, 1.0, y);
}

void CondensedSaddlePointSolver::AddNonmortarDiagonal(const mfem::Vector& nonmortar_diag) {
    // Pi_nm Delta on the non-mortar rows of the condensed matrix, in place on the diagonal entries
    // when every such row stores one, without moving the matrix out of hypre's memory space.
    // hypre's host product stores a diagonal entry in every row of a square product; its device
    // product does not store one in the rows it leaves empty, which are the non-mortar rows of Z^T
    // K_e Z, so on a GPU the sum below runs at every Newton step.
    // A rank without non-mortar DOFs (no mask) adds nothing, but joins the reduction.
    mfem::HypreParMatrix& A = *m_A_full;
    const bool has_nonmortar = m_nonmortar_mask.Size() > 0;
    int missing = has_nonmortar
                      ? AddToDiagonalEntries(A, m_nonmortar_mask, nonmortar_diag, m_count_work)
                      : 0;
    MPI_Allreduce(MPI_IN_PLACE, &missing, 1, MPI_INT, MPI_SUM, A.GetComm());
    if (missing == 0) {
        return;
    }
    // Some non-mortar row had no diagonal entry: add the diagonal matrix of the missing ones (0 on
    // every other row, as before: the rows that did have one already hold Delta) into a new matrix
    mfem::Vector missing_delta(A.Height());
    missing_delta.UseDevice(true);
    if (has_nonmortar) {
        MissingDiagonalEntries(A, m_nonmortar_mask, nonmortar_diag, missing_delta);
    } else {
        missing_delta = 0.0;
    }
    std::unique_ptr<mfem::HypreParMatrix> D = DiagonalMatrix(
        A.GetComm(), missing_delta, A.RowPart(), A.GetGlobalNumRows());
    // Without hypre's sum workspace: on a GPU that is the largest transient of the step
    m_A_full.reset(mfem::AddLowMemory(1.0, A, 1.0, *D));
}

void CondensedSaddlePointSolver::KeepEntries(const mfem::Vector& x, mfem::Vector& y) const {
    y.SetSize(x.Size());
    KeepUnmasked(m_nonmortar_mask, x, y);
}

void CondensedSaddlePointSolver::CondensedDiagonal(int shift,
                                                   const mfem::Vector& t,
                                                   mfem::Vector& t_condensed) const {
    // Kept (n, c), (n, c + s): t + V_s^T (E_nm^T t); a non-mortar on the diagonal: Delta (= t, s =
    // 0); a non-mortar off the diagonal: 0
    m_nonmortar_selection->Mult(t, m_work_lambda2);
    m_V[shift]->MultTranspose(m_work_lambda2, t_condensed);
    CombineCondensedDiagonal(
        m_keep_mask[shift > 0 ? shift - 1 : 0], m_nonmortar_mask, shift == 0, t, t_condensed);
}

void CondensedSaddlePointSolver::SetOperator(const mfem::Operator& op) {
    CALI_CXX_MARK_SCOPE("periodic_condensation_operator");
    const auto* jacobian = dynamic_cast<const SaddlePointJacobian*>(&op);
    MFEM_VERIFY(jacobian != nullptr,
                "CondensedSaddlePointSolver needs the SaddlePointJacobian of "
                "ConstrainedMechOperator");
    Setup();
    MFEM_VERIFY(jacobian->Height() == height, "CondensedSaddlePointSolver: size mismatch");
    m_K = &jacobian->GetVelocityBlock();

    // diag(K_e) (setup only: the Jacobi diagonal of EA / PA, and Pi_nm Delta = diag(K_e) on the
    // non-mortar DOFs, stored for EA / PA on ranks with non-mortar DOFs, a temporary otherwise)
    const int num_v = m_K->Height();
    mfem::Vector diag_K(num_v), nonmortar_diag_full;
    diag_K.UseDevice(true);
    nonmortar_diag_full.UseDevice(true);
    m_K->AssembleDiagonal(diag_K);
    if (m_nonmortar_mask.Size() > 0) {
        mfem::Vector& s_vec = m_prec ? nonmortar_diag_full : m_nonmortar_diag;
        s_vec.SetSize(num_v);
        const auto mask = m_nonmortar_mask.Read();
        const auto dK = diag_K.Read();
        auto s = s_vec.Write();
        mfem::forall(num_v, [=] MFEM_HOST_DEVICE(int j) {
            s[j] = mask[j] * dK[j];
        });
    }

    const auto* K_hypre = dynamic_cast<const mfem::HypreParMatrix*>(m_K);
    if (m_prec) {
        // Z^T K_e Z + Pi_nm Delta. Z = Pi_R - E_nm Y exists only for the product: the solve applies
        // it in factored form. The old condensed matrix is released first, so at most one is alive
        // (the Krylov solver and the preconditioner get the new one below).
        m_A_full.reset();
        std::unique_ptr<mfem::HypreParMatrix> Z;
        {
            std::unique_ptr<mfem::HypreParMatrix> E_nm(m_nonmortar_selection->Transpose());
            std::unique_ptr<mfem::HypreParMatrix> EY(mfem::ParMult(E_nm.get(), m_Y.get(), true));
            // hypre stores a (zero) diagonal in every row of a square product; in E_nm Y those are
            // non-mortar columns, which the RAP would turn into whole rows and columns of zeros
            std::unique_ptr<mfem::HypreParMatrix> Z_zeros(mfem::Add(1.0, *m_Pi_R, -1.0, *EY));
            EY.reset();
            Z = DropEntriesBelow(*Z_zeros, std::numeric_limits<double>::min());
        }
        if (m_deferred.assemble_rap) {
            // From the local gradient directly, (P Z)^T A_l (P Z): K = P^T A_l P is never formed.
            // Z is the identity on the essential DOFs and has no other entry in their rows or
            // columns, so eliminating them afterwards gives Z^T K_e Z.
            std::unique_ptr<mfem::HypreParMatrix> PZ(
                mfem::ParMult(m_deferred.prolongation, Z.get(), true));
            Z.reset();
            m_A_full = m_deferred.assemble_rap(*PZ);
            PZ.reset();
            delete m_A_full->EliminateRowsCols(m_constraints.GetEssentialTrueDofs());
        } else {
            MFEM_VERIFY(K_hypre != nullptr,
                        "CondensedSaddlePointSolver: a hypre preconditioner needs full assembly");
            m_A_full.reset(mfem::RAP(K_hypre, Z.get()));
        }
        AddNonmortarDiagonal(nonmortar_diag_full);
        // The rigid body modes around the user's preconditioner (§14.8); the Krylov solver's
        // SetOperator() passes the condensed matrix on to both
        m_rigid->SetPreconditioner(*m_prec);
        m_krylov->SetPreconditioner(*m_rigid);
        m_krylov->SetOperator(*m_A_full);
    } else {
        if (m_node_blocks) {
            // Block Jacobi: shifted diagonal s of the condensed node blocks from that of K_e
            // (CondensedDiagonal)
            const mfem::Vector& blocks = m_node_blocks();
            const int n = num_v;
            MFEM_VERIFY(blocks.Size() == 3 * n, "CondensedSaddlePointSolver: node block size");
            m_condensed_blocks.SetSize(3 * n);
            mfem::Vector t(n), t_condensed(n);
            t.UseDevice(true);
            t_condensed.UseDevice(true);
            for (int shift = 0; shift < 3; shift++) {
                CopyFromBlock(blocks, shift * n, t);
                CondensedDiagonal(shift, t, t_condensed);
                CopyIntoBlock(m_condensed_blocks, shift * n, t_condensed);
            }
            m_jacobi->SetupBlocks(m_condensed_blocks, m_by_vdim);
        } else {
            // diag(Z^T K Z) ~ (Z o Z)^T diag(K) (exact unless two non-mortar DOFs of one column
            // share an element), plus Pi_nm Delta
            m_condensed_blocks.SetSize(num_v);
            CondensedDiagonal(0, diag_K, m_condensed_blocks);
            m_jacobi->Setup(m_condensed_blocks);
        }
        m_A_operator.SetTangent(*m_K);
        m_rigid->SetPreconditioner(*m_jacobi);
        m_krylov->SetPreconditioner(*m_rigid);
        m_krylov->SetOperator(m_A_operator);
    }
}

void CondensedSaddlePointSolver::CondensedTangent::Mult(const mfem::Vector& x,
                                                        mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_condensed_tangent_Mult");
    // y = Z^T K Z x + Pi_nm Delta x
    m_owner.ApplyZ(x, m_Zx);
    m_K->Mult(m_Zx, m_KZx);
    m_owner.ApplyZt(m_KZx, y);
    if (m_owner.m_nonmortar_diag.Size() > 0) {
        AddMultipliedEntries(m_owner.m_nonmortar_diag, x, y);
    }
}

void CondensedSaddlePointSolver::Mult(const mfem::Vector& r, mfem::Vector& d) const {
    CALI_CXX_MARK_SCOPE("periodic_condensation_solve");
    MFEM_VERIFY(m_built && m_K != nullptr,
                "CondensedSaddlePointSolver: SetOperator() was not called since the last "
                "UpdateConstraints()");
    // The work vectors are sized at the first call (see Setup())
    const int num_v = m_K->Height();
    const int num_rows = height - num_v;
    for (mfem::Vector* v : {&m_r_v, &m_d_p, &m_work, &m_rhs, &m_w}) {
        v->SetSize(num_v);
    }
    for (mfem::Vector* v : {&m_r_lambda, &m_d_lambda}) {
        v->SetSize(num_rows);
    }
    CopyFromBlock(r, 0, m_r_v);
    CopyFromBlock(r, num_v, m_r_lambda);

    // d_p = Q r_lambda: satisfies the constraint rows
    ApplyQ(m_r_lambda, m_d_p);
    // rhs = Z^T (r_v - K d_p)
    m_K->Mult(m_d_p, m_work);
    m_work.Neg();
    m_work += m_r_v;
    ApplyZt(m_work, m_rhs);

    // Condensed SPD solve, with this solver's (Newton-adapted) tolerances
    SolveCondensed(m_rhs, m_w);

    // d_v = d_p + Z w (in m_work)
    mfem::Vector& d_v = m_work;
    ApplyZ(m_w, d_v);
    d_v += m_d_p;
    // d_lambda = Q^T (r_v - K d_v) (r_v - K d_v in m_rhs, free after the solve)
    m_K->Mult(d_v, m_rhs);
    m_rhs.Neg();
    m_rhs += m_r_v;
    ApplyQt(m_rhs, m_d_lambda);

    d.SetSize(height);
    d.UseDevice(true);
    CopyIntoBlock(d, 0, d_v);
    CopyIntoBlock(d, num_v, m_d_lambda);
}

void CondensedSaddlePointSolver::SolveCondensed(const mfem::Vector& rhs, mfem::Vector& w) const {
    MFEM_VERIFY(m_built && m_K != nullptr,
                "CondensedSaddlePointSolver: SetOperator() was not called since the last "
                "UpdateConstraints()");
    m_krylov->SetRelTol(rel_tol);
    m_krylov->SetAbsTol(abs_tol);
    m_krylov->SetMaxIter(max_iter);
    w.SetSize(rhs.Size());
    w.UseDevice(true);
    w = 0.0;
    m_krylov->Mult(rhs, w);
    final_iter = m_krylov->GetNumIterations();
    converged = m_krylov->GetConverged();
    final_norm = m_krylov->GetFinalNorm();
}

std::size_t CondensedSaddlePointSolver::MemoryBytes() const {
    std::size_t bytes = MatrixBytes(m_Cnm_inv.get()) + MatrixBytes(m_Cnm_inv_T.get()) +
                        MatrixBytes(m_Y.get()) + MatrixBytes(m_Pi_R.get()) +
                        MatrixBytes(m_nonmortar_selection.get()) + VectorBytes(m_condensed_blocks) +
                        VectorBytes(m_nonmortar_mask) + VectorBytes(m_nonmortar_diag) +
                        m_count_work.MemoryUsage() + m_A_operator.MemoryBytes();
    for (const auto& V : m_V) {
        bytes += MatrixBytes(V.get());
    }
    for (const mfem::Vector& mask : m_keep_mask) {
        bytes += VectorBytes(mask);
    }
    for (const mfem::Vector* w : {&m_r_v,
                                  &m_r_lambda,
                                  &m_d_lambda,
                                  &m_d_p,
                                  &m_work,
                                  &m_rhs,
                                  &m_w,
                                  &m_work_lambda,
                                  &m_work_lambda2}) {
        bytes += VectorBytes(*w);
    }
    return bytes;
}

std::size_t CondensedSaddlePointSolver::CondensedMatrixBytes() const {
    return MatrixBytes(m_A_full.get());
}

} // namespace exaconstit::periodic
