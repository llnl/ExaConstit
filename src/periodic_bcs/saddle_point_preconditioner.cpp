#include "periodic_bcs/saddle_point_preconditioner.hpp"

#include "utilities/mechanics_log.hpp"

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/constrained_mech_operator.hpp"
#include "periodic_bcs/hypre_matrix_utils.hpp"
#include "periodic_bcs/rigid_mode_correction.hpp"

namespace exaconstit::periodic {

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
    for (mfem::Vector* v : {&m_work_v, &m_work_v_out}) {
        v->SetSize(m_num_v);
        v->UseDevice(true);
    }
    for (mfem::Vector* v : {&m_inv_schur_diag, &m_work_lambda}) {
        v->SetSize(C.Height());
        v->UseDevice(true);
    }
    // Rigid body modes on the non-essential velocity DOFs around the velocity-block preconditioner
    // (theory manual §14.8). Translations satisfy the homogeneous constraint, so the augmentation
    // leaves them near-null; rotations satisfy it only in the components the mask leaves free
    // (§12.3), and carry energy in the others, where the correction treats them like any other
    // coarse direction. Built at the next SetOperator(): the driver sets the essential DOFs
    // (velocity_bcs) after construction.
    m_rigid.reset();
}

void SaddlePointPreconditioner::SetOperator(const mfem::Operator& op) {
    CALI_CXX_MARK_SCOPE("periodic_saddle_prec_setup");
    if (!m_rigid) {
        mfem::Vector select(m_num_v);
        select.UseDevice(true);
        select = 1.0;
        select.SetSubVector(m_constraints.GetEssentialTrueDofs(), 0.0);
        m_rigid = RigidModeCorrection::ForConstraints(m_constraints, select);
        m_rigid->SetPreconditioner(*m_tangent_prec);
    }
    const auto* jacobian = dynamic_cast<const SaddlePointJacobian*>(&op);
    MFEM_VERIFY(
        jacobian != nullptr,
        "SaddlePointPreconditioner needs the SaddlePointJacobian of ConstrainedMechOperator");
    const mfem::Operator& K = jacobian->GetVelocityBlock();

    // S_ii = sum_j C_ij^2 / K_jj (1 / diag(K_e) in the work vector m_work_v, free here)
    mfem::Vector& inv_diag_K = m_work_v;
    K.AssembleDiagonal(inv_diag_K);
    {
        auto d = inv_diag_K.ReadWrite();
        mfem::forall(m_num_v, [=] MFEM_HOST_DEVICE(int j) {
            d[j] = (d[j] > 0.0) ? 1.0 / d[j] : 0.0;
        });
    }
    m_C_squared->Mult(inv_diag_K, m_inv_schur_diag);
    {
        auto s = m_inv_schur_diag.ReadWrite();
        mfem::forall(m_inv_schur_diag.Size(), [=] MFEM_HOST_DEVICE(int i) {
            s[i] = (s[i] > 0.0) ? 1.0 / s[i] : 0.0;
        });
    }

    // K_gamma = K_e + gamma C_e^T S^-1 C_e, for full assembly. With the deferred (local) gradient,
    // K_e is assembled here only to be summed and freed: one velocity-sized matrix persists.
    m_K_gamma.reset(); // at most one K_gamma alive (it is the size of K_e)
    const auto* K_hypre = dynamic_cast<const mfem::HypreParMatrix*>(&K);
    std::unique_ptr<mfem::HypreParMatrix> K_assembled;
    if (m_deferred.assemble_rap) {
        K_assembled = m_deferred.assemble_rap(*m_deferred.prolongation);
        delete K_assembled->EliminateRowsCols(m_constraints.GetEssentialTrueDofs());
        K_hypre = K_assembled.get();
    }
    m_active_gamma = (K_hypre != nullptr) ? m_gamma : 0.0;
    if (m_active_gamma > 0.0) {
        std::unique_ptr<mfem::HypreParMatrix> CtSC;
        {
            mfem::HypreParMatrix C_scaled(m_constraints.GetJacobianBlock());
            const auto inv_s = m_inv_schur_diag.Read(mfem::HypreUsingGPU());
            ForEachRowEntry(C_scaled, [=] MFEM_HOST_DEVICE(int i, double& v) {
                v *= inv_s[i];
            });
            CtSC.reset(mfem::ParMult(m_C_transpose.get(), &C_scaled, true));
        }
        // Without hypre's sum workspace: on a GPU that is the largest transient of the step
        m_K_gamma.reset(mfem::AddLowMemory(1.0, *K_hypre, m_active_gamma, *CtSC));
        CtSC.reset();
        K_assembled.reset();
        m_rigid->SetOperator(*m_K_gamma);
    } else if (K_assembled) {
        m_K_gamma = std::move(K_assembled);
        m_rigid->SetOperator(*m_K_gamma);
    } else {
        m_rigid->SetOperator(K);
    }
}

void SaddlePointPreconditioner::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_saddle_prec_Mult");
    const int num_lambda = m_inv_schur_diag.Size();
    const int offset = m_num_v;
    const double gamma = m_active_gamma;
    // Multiplier block: w = S^-1 x_lambda and y_lambda = scale * w
    // MINRES: gamma S^-1 (Golub, Greif and Varah); (1 + gamma) S^-1 was tried and was worse for
    // Chebyshev, ILU and Jacobi at the default gamma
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
    // B starts from zero (RigidModeCorrection::SetPreconditioner())
    m_rigid->Mult(m_work_v, m_work_v_out);

    CopyIntoBlock(y, 0, m_work_v_out);
    {
        const auto W = m_work_lambda.Read();
        auto Y = y.ReadWrite();
        mfem::forall(num_lambda, [=] MFEM_HOST_DEVICE(int i) {
            Y[offset + i] = scale * W[i];
        });
    }
}

std::size_t SaddlePointPreconditioner::MemoryBytes() const {
    return MatrixBytes(m_C_squared.get()) + MatrixBytes(m_C_transpose.get()) +
           VectorBytes(m_inv_schur_diag) + VectorBytes(m_work_v) + VectorBytes(m_work_v_out) +
           VectorBytes(m_work_lambda);
}

} // namespace exaconstit::periodic
