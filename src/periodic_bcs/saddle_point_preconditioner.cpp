#include "periodic_bcs/saddle_point_preconditioner.hpp"

#include "utilities/mechanics_log.hpp"

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"

namespace exaconstit::periodic {

namespace {

/// Applies f(row, value&) to every stored entry of a hypre matrix (diag and offd parts), on
/// hypre's memory: `mfem::hypre_forall` runs where hypre keeps its data (the host for a CPU hypre,
/// even in a GPU build of MFEM), and any vector f reads must be read on that side too
/// (`Read(mfem::HypreUsingGPU())`)
template <typename RowFunc>
void ForEachRowEntry(mfem::HypreParMatrix& A, RowFunc f) {
    A.HypreReadWrite();
    hypre_ParCSRMatrix* h = A;
    for (hypre_CSRMatrix* block : {hypre_ParCSRMatrixDiag(h), hypre_ParCSRMatrixOffd(h)}) {
        if (hypre_CSRMatrixNumNonzeros(block) == 0) {
            continue;
        }
        const HYPRE_Int* row_start = hypre_CSRMatrixI(block);
        double* data = hypre_CSRMatrixData(block);
        mfem::hypre_forall(hypre_CSRMatrixNumRows(block), [=] MFEM_HOST_DEVICE(int i) {
            for (HYPRE_Int k = row_start[i]; k < row_start[i + 1]; k++) {
                f(i, data[k]);
            }
        });
    }
}

} // namespace

SaddlePointPreconditioner::SaddlePointPreconditioner(PeriodicConstraints& constraints,
                                                     std::shared_ptr<mfem::Solver> tangent_prec,
                                                     bool upper_triangular,
                                                     double gamma)
    : m_constraints(constraints), m_tangent_prec(std::move(tangent_prec)),
      m_upper_triangular(upper_triangular), m_gamma(gamma) {
    MFEM_VERIFY(gamma >= 0.0, "SaddlePointPreconditioner: gamma must be >= 0");
    UpdateConstraints();
}

void SaddlePointPreconditioner::UpdateConstraints() {
    mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
    m_num_v = C.Width();
    height = width = C.Width() + C.Height();
    m_C_squared = std::make_unique<mfem::HypreParMatrix>(C);
    ForEachRowEntry(*m_C_squared, [] MFEM_HOST_DEVICE(int, double& v) {
        v *= v;
    });
    m_C_transpose.reset(C.Transpose());
    m_K_gamma.reset();
    for (mfem::Vector* v : {&m_diag_K, &m_work_v, &m_work_v_out}) {
        v->SetSize(m_num_v);
        v->UseDevice(true);
    }
    for (mfem::Vector* v : {&m_inv_schur_diag, &m_work_lambda}) {
        v->SetSize(C.Height());
        v->UseDevice(true);
    }
}

void SaddlePointPreconditioner::SetOperator(const mfem::Operator& op) {
    CALI_CXX_MARK_SCOPE("periodic_saddle_prec_setup");
    const auto* jacobian = dynamic_cast<const SaddlePointJacobian*>(&op);
    MFEM_VERIFY(
        jacobian != nullptr,
        "SaddlePointPreconditioner needs the SaddlePointJacobian of ConstrainedMechOperator");
    const mfem::Operator& K = jacobian->GetVelocityBlock();

    // S_ii = sum_j C_ij^2 / K_jj
    K.AssembleDiagonal(m_diag_K);
    {
        auto d = m_diag_K.ReadWrite();
        mfem::forall(m_num_v, [=] MFEM_HOST_DEVICE(int j) {
            d[j] = (d[j] > 0.0) ? 1.0 / d[j] : 0.0;
        });
    }
    m_C_squared->Mult(m_diag_K, m_inv_schur_diag);
    {
        auto s = m_inv_schur_diag.ReadWrite();
        mfem::forall(m_inv_schur_diag.Size(), [=] MFEM_HOST_DEVICE(int i) {
            s[i] = (s[i] > 0.0) ? 1.0 / s[i] : 0.0;
        });
    }

    // K_gamma = K_e + gamma C_e^T S^-1 C_e, for full assembly
    const auto* K_hypre = dynamic_cast<const mfem::HypreParMatrix*>(&K);
    m_active_gamma = (K_hypre != nullptr) ? m_gamma : 0.0;
    if (m_active_gamma > 0.0) {
        mfem::HypreParMatrix C_scaled(m_constraints.GetJacobianBlock());
        const auto inv_s = m_inv_schur_diag.Read(mfem::HypreUsingGPU());
        ForEachRowEntry(C_scaled, [=] MFEM_HOST_DEVICE(int i, double& v) {
            v *= inv_s[i];
        });
        std::unique_ptr<mfem::HypreParMatrix> CtSC(
            mfem::ParMult(m_C_transpose.get(), &C_scaled, true));
        m_K_gamma.reset(); // at most one K_gamma alive (it is the size of K_e)
        m_K_gamma.reset(mfem::Add(1.0, *K_hypre, m_active_gamma, *CtSC));
        m_tangent_prec->SetOperator(*m_K_gamma);
    } else {
        m_K_gamma.reset();
        m_tangent_prec->SetOperator(K);
    }
}

void SaddlePointPreconditioner::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    const int num_lambda = m_inv_schur_diag.Size();
    const int offset = m_num_v;
    const double gamma = m_active_gamma;
    // Multiplier block: w = S^-1 x_lambda and y_lambda = scale * w
    // MINRES: gamma S^-1 (Golub, Greif and Varah); (1 + gamma) S^-1 was tried and was worse for
    // Chebyshev, ILU and Jacobi at the default gamma (phase 5 review response)
    const double scale = m_upper_triangular ? -(1.0 + gamma) : (gamma > 0.0 ? gamma : 1.0);
    {
        const auto X = x.Read();
        const auto inv_s = m_inv_schur_diag.Read();
        auto W = m_work_lambda.Write();
        mfem::forall(num_lambda, [=] MFEM_HOST_DEVICE(int i) {
            W[i] = inv_s[i] * X[offset + i];
        });
    }
    // Velocity block: M^-1 x_v (block diagonal) or M^-1 (x_v + (1 + 2 gamma) C^T S^-1 x_lambda)
    CopyFromBlock(x, 0, m_work_v);
    if (m_upper_triangular) {
        m_constraints.GetJacobianBlock().MultTranspose(
            1.0 + 2.0 * gamma, m_work_lambda, 1.0, m_work_v);
    }
    m_work_v_out = 0.0;
    m_tangent_prec->Mult(m_work_v, m_work_v_out);

    CopyIntoBlock(y, 0, m_work_v_out);
    {
        const auto W = m_work_lambda.Read();
        auto Y = y.ReadWrite();
        mfem::forall(num_lambda, [=] MFEM_HOST_DEVICE(int i) {
            Y[offset + i] = scale * W[i];
        });
    }
}

} // namespace exaconstit::periodic
