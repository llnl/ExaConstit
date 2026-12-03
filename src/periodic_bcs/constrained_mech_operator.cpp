#include "periodic_bcs/constrained_mech_operator.hpp"

#include "utilities/mechanics_log.hpp"

#include "periodic_bcs/block_vector_utils.hpp"
#include "periodic_bcs/hypre_matrix_utils.hpp"

namespace exaconstit::periodic {

SaddlePointJacobian::SaddlePointJacobian(PeriodicConstraints& constraints)
    : m_constraints(constraints) {
    UpdateSizes();
}

void SaddlePointJacobian::SetVelocityBlock(const mfem::Operator& K) {
    MFEM_VERIFY(K.Height() == m_num_v && K.Width() == m_num_v,
                "SaddlePointJacobian: velocity block of the wrong size");
    m_K = &K;
}

void SaddlePointJacobian::UpdateSizes() {
    const mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
    m_num_v = C.Width();
    height = width = C.Width() + C.Height();
    // Sized at the first Mult() (the condensed solver never applies this operator)
    for (mfem::Vector* w : {&m_v, &m_r_v, &m_lambda, &m_r_lambda}) {
        w->Destroy();
        w->UseDevice(true);
    }
}

void SaddlePointJacobian::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_saddle_jacobian_Mult");
    MFEM_VERIFY(m_K != nullptr, "SaddlePointJacobian: no velocity block set");
    const mfem::HypreParMatrix& C = m_constraints.GetJacobianBlock();
    for (mfem::Vector* w : {&m_v, &m_r_v}) {
        w->SetSize(m_num_v);
    }
    for (mfem::Vector* w : {&m_lambda, &m_r_lambda}) {
        w->SetSize(height - m_num_v);
    }
    CopyFromBlock(x, 0, m_v);
    CopyFromBlock(x, m_num_v, m_lambda);
    m_K->Mult(m_v, m_r_v);
    {
        CALI_CXX_MARK_SCOPE("periodic_constraint_apply");
        C.MultTranspose(1.0, m_lambda, 1.0, m_r_v);
        C.Mult(m_v, m_r_lambda);
    }
    CopyIntoBlock(y, 0, m_r_v);
    CopyIntoBlock(y, m_num_v, m_r_lambda);
}

ConstrainedMechOperator::ConstrainedMechOperator(mfem::Operator& mech,
                                                 PeriodicConstraints& constraints)
    : m_mech(mech), m_constraints(constraints) {
    UpdateSizes();
}

void ConstrainedMechOperator::UpdateSizes() {
    const int num_v = m_mech.Height();
    const int num_lambda = m_constraints.NumRows();
    m_offsets.SetSize(3);
    m_offsets[0] = 0;
    m_offsets[1] = num_v;
    m_offsets[2] = num_v + num_lambda;
    height = width = m_offsets[2];
    m_g.SetSize(num_lambda);
    m_g.UseDevice(true);
    m_g = 0.0;
    for (mfem::Vector* w : {&m_v, &m_r_v}) {
        w->SetSize(num_v);
        w->UseDevice(true);
    }
    for (mfem::Vector* w : {&m_lambda, &m_r_lambda}) {
        w->SetSize(num_lambda);
        w->UseDevice(true);
    }
    if (!m_jacobian) {
        m_jacobian = std::make_unique<SaddlePointJacobian>(m_constraints);
    }
    m_jacobian->UpdateSizes();
}

void ConstrainedMechOperator::SetConstraintRightHandSide(const mfem::Vector& g) {
    MFEM_VERIFY(g.Size() == m_g.Size(), "Constraint right-hand side of the wrong size");
    m_g = g;
}

void ConstrainedMechOperator::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("periodic_constrained_Mult");
    const int num_v = m_offsets[1];
    // The blocks are copied into work vectors instead of viewed (MakeRef): MFEM's alias handling
    // differs between the host, device and debug-device memory managers, and copies of two
    // vectors are cheap next to the mechanics operator.
    CopyFromBlock(x, 0, m_v);
    CopyFromBlock(x, num_v, m_lambda);

    // F_int(v), essential rows zeroed by the mechanics operator, plus the reactions C_e^T lambda
    m_mech.Mult(m_v, m_r_v);

    m_constraints.GetJacobianBlock().MultTranspose(1.0, m_lambda, 1.0, m_r_v);
    // C v - g with all columns
    m_constraints.Mult(m_v, m_r_lambda);
    m_r_lambda -= m_g;
    CopyIntoBlock(y, 0, m_r_v);
    CopyIntoBlock(y, num_v, m_r_lambda);
}

void ConstrainedMechOperator::ConstraintResidual(const mfem::Vector& v, mfem::Vector& r) const {
    r.SetSize(m_offsets[2] - m_offsets[1]);
    r.UseDevice(true);
    m_constraints.Mult(v, r);
    r -= m_g;
}

mfem::Operator& ConstrainedMechOperator::GetGradient(const mfem::Vector& x) const {
    CopyFromBlock(x, 0, m_v);
    m_jacobian->SetVelocityBlock(m_mech.GetGradient(m_v));
    return *m_jacobian;
}

std::size_t SaddlePointJacobian::MemoryBytes() const {
    return VectorBytes(m_v) + VectorBytes(m_lambda) + VectorBytes(m_r_v) + VectorBytes(m_r_lambda);
}

std::size_t ConstrainedMechOperator::MemoryBytes() const {
    return VectorBytes(m_g) + VectorBytes(m_v) + VectorBytes(m_lambda) + VectorBytes(m_r_v) +
           VectorBytes(m_r_lambda) + (m_jacobian ? m_jacobian->MemoryBytes() : 0);
}

} // namespace exaconstit::periodic
