#include "periodic_bcs/condensed_mech_operator.hpp"

#include "utilities/mechanics_log.hpp"

#include "periodic_bcs/block_vector_utils.hpp"

namespace exaconstit::periodic {

CondensedMechOperator::CondensedMechOperator(ConstrainedMechOperator& full,
                                             CondensedSaddlePointSolver& condensed)
    : m_full(full), m_condensed(condensed), m_jacobian(*this) {
    UpdateSizes();
}

void CondensedMechOperator::UpdateSizes() {
    const mfem::Array<int>& offsets = m_full.GetBlockOffsets();
    height = width = offsets[1];
    m_x_full.SetSize(offsets[2]);
    m_r_full.SetSize(offsets[2]);
    for (mfem::Vector* v : {&m_v_base, &m_v, &m_zw, &m_f, &m_w_last}) {
        v->SetSize(height);
    }
    for (mfem::Vector* v : {&m_x_full, &m_r_full, &m_v_base, &m_v, &m_zw, &m_f, &m_w_last}) {
        v->UseDevice(true);
    }
    m_x_full = 0.0;
    m_have_f = false;
}

void CondensedMechOperator::SetBase(const mfem::Vector& x) {
    CALI_CXX_MARK_SCOPE("periodic_condensed_SetBase");
    m_condensed.Setup();
    m_have_f = false;
    CopyFromBlock(x, 0, m_v_base);
    // v_p = v - Q (C v - g): C_e Q = I and Q has no essential entries, so C v_p = g exactly
    mfem::Vector r_lambda;
    m_full.ConstraintResidual(m_v_base, r_lambda);
    m_condensed.ApplyQ(r_lambda, m_zw);
    m_v_base -= m_zw;
}

void CondensedMechOperator::Velocity(const mfem::Vector& w, mfem::Vector& v) const {
    m_condensed.ApplyZ(w, m_zw);
    v = m_v_base;
    v += m_zw;
}

void CondensedMechOperator::Mult(const mfem::Vector& w, mfem::Vector& R) const {
    CALI_CXX_MARK_SCOPE("periodic_condensed_Mult");
    Velocity(w, m_v);
    // [F(v) + C_e^T 0; C v - g] (the multipliers are zero here: they drop out of Z^T r_v)
    CopyIntoBlock(m_x_full, 0, m_v);
    m_full.Mult(m_x_full, m_r_full);
    CopyFromBlock(m_r_full, 0, m_f);
    R.SetSize(height);
    R.UseDevice(true);
    m_condensed.ApplyZt(m_f, R);
    m_w_last = w;
    m_have_f = true;
}

mfem::Operator& CondensedMechOperator::GetGradient(const mfem::Vector& w) const {
    Velocity(w, m_v);
    CopyIntoBlock(m_x_full, 0, m_v);
    m_jacobian.Set(m_full.GetGradient(m_x_full), height);
    return m_jacobian;
}

void CondensedMechOperator::Recover(const mfem::Vector& w, mfem::Vector& x) const {
    CALI_CXX_MARK_SCOPE("periodic_condensed_Recover");
    // F(v) at w: from the last Mult() if that was at w (the usual exit of the trust-region
    // solver), else evaluated (an exit after a rejected trial step)
    bool same_w = m_have_f;
    if (same_w) {
        mfem::Vector diff(w);
        diff -= m_w_last;
        double local = diff.Normlinf(), global = 0.0;
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MAX, m_condensed.GetComm());
        same_w = global == 0.0;
    }
    if (!same_w) {
        mfem::Vector R;
        Mult(w, R);
    }
    Velocity(w, m_v);
    CopyIntoBlock(x, 0, m_v);
    // lambda* = -Q^T F(v): zeroes the non-mortar rows of F + C_e^T lambda
    const int num_v = m_full.GetBlockOffsets()[1];
    mfem::Vector lambda(m_full.GetBlockOffsets()[2] - num_v);
    lambda.UseDevice(true);
    m_condensed.ApplyQt(m_f, lambda);
    lambda.Neg();
    CopyIntoBlock(x, num_v, lambda);
}

void CondensedMechOperator::Jacobian::Set(const mfem::Operator& saddle_jacobian, int size) {
    m_saddle = dynamic_cast<const SaddlePointJacobian*>(&saddle_jacobian);
    MFEM_VERIFY(m_saddle != nullptr, "CondensedMechOperator::Jacobian needs a SaddlePointJacobian");
    height = width = size;
    for (mfem::Vector* v : {&m_zx, &m_kzx}) {
        v->SetSize(size);
        v->UseDevice(true);
    }
}

void CondensedMechOperator::Jacobian::Apply(const mfem::Vector& x,
                                            mfem::Vector& y,
                                            bool transpose) const {
    CALI_CXX_MARK_SCOPE("periodic_condensed_jacobian_Apply");
    MFEM_VERIFY(m_saddle != nullptr,
                "CondensedMechOperator::Jacobian: no saddle-point Jacobian set");
    const mfem::Operator& K = m_saddle->GetVelocityBlock();
    m_owner.m_condensed.ApplyZ(x, m_zx);
    if (transpose) {
        K.MultTranspose(m_zx, m_kzx);
    } else {
        K.Mult(m_zx, m_kzx);
    }
    y.SetSize(height);
    y.UseDevice(true);
    m_owner.m_condensed.ApplyZt(m_kzx, y);
}

void CondensedMechOperator::Jacobian::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    Apply(x, y, false);
}

void CondensedMechOperator::Jacobian::MultTranspose(const mfem::Vector& x, mfem::Vector& y) const {
    Apply(x, y, true);
}

CondensedStepSolver::CondensedStepSolver(CondensedSaddlePointSolver& condensed)
    : mfem::IterativeSolver(condensed.GetComm()), m_condensed(condensed) {}

void CondensedStepSolver::SetOperator(const mfem::Operator& op) {
    if (const auto* jacobian = dynamic_cast<const CondensedMechOperator::Jacobian*>(&op)) {
        m_condensed.SetOperator(jacobian->SaddleJacobian());
        m_saddle = false;
    } else {
        // The saddle-point Jacobian itself (the boundary-condition update and warm-start solves
        // of the driver, on [v; lambda]): the condensed solver's own full solve
        MFEM_VERIFY(dynamic_cast<const SaddlePointJacobian*>(&op) != nullptr,
                    "CondensedStepSolver needs the Jacobian of CondensedMechOperator or the "
                    "SaddlePointJacobian of ConstrainedMechOperator");
        m_condensed.SetOperator(op);
        m_saddle = true;
    }
    height = width = op.Height();
}

void CondensedStepSolver::Mult(const mfem::Vector& R, mfem::Vector& dw) const {
    m_condensed.SetRelTol(rel_tol);
    m_condensed.SetAbsTol(abs_tol);
    m_condensed.SetMaxIter(max_iter);
    if (m_saddle) {
        m_condensed.Mult(R, dw);
    } else {
        m_condensed.SolveCondensed(R, dw);
    }
    final_iter = m_condensed.GetNumIterations();
    converged = m_condensed.GetConverged();
    final_norm = m_condensed.GetFinalNorm();
}

} // namespace exaconstit::periodic
