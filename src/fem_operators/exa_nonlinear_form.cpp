#include "fem_operators/exa_nonlinear_form.hpp"

#include "utilities/mechanics_log.hpp"

namespace {
// The kernels of LocalGradient live outside the class: nvcc does not allow an extended
// __host__ __device__ lambda in a member of a private nested class.

/// v[dofs[i]] = value for every listed DOF
void SetEntries(const mfem::Array<int>& dofs, double value, mfem::Vector& v) {
    const auto I = dofs.Read();
    auto V = v.ReadWrite();
    mfem::forall(dofs.Size(), [=] MFEM_HOST_DEVICE(int i) {
        V[I[i]] = value;
    });
}

/// y[dofs[i]] = x[dofs[i]] for every listed DOF
void CopyEntries(const mfem::Array<int>& dofs, const mfem::Vector& x, mfem::Vector& y) {
    const auto I = dofs.Read();
    const auto X = x.Read();
    auto Y = y.ReadWrite();
    mfem::forall(dofs.Size(), [=] MFEM_HOST_DEVICE(int i) {
        Y[I[i]] = X[I[i]];
    });
}
} // namespace

mfem::Operator& ExaParNonlinearForm::GetGradient(const mfem::Vector& x) const {
    auto* fa = dynamic_cast<mfem::FANonlinearFormExtension*>(ext);
    if (!m_deferred || fa == nullptr) {
        return mfem::ParNonlinearForm::GetGradient(x);
    }
    CALI_CXX_MARK_SCOPE("exa_nlf_local_gradient");
    // The parallel gradient of an earlier non-deferred call is not needed any more
    pGrad.Clear();
    const mfem::SparseMatrix& A_l = fa->GetGradientMatrix(Prolongate(x));
    if (!m_local_gradient) {
        m_local_gradient = std::make_unique<LocalGradient>(*this);
    }
    m_local_gradient->SetMatrix(A_l);
    return *m_local_gradient;
}

std::unique_ptr<mfem::HypreParMatrix>
ExaParNonlinearForm::AssembleRAP(const mfem::HypreParMatrix& T) const {
    CALI_CXX_MARK_SCOPE("exa_nlf_assemble_rap");
    auto* fa = dynamic_cast<mfem::FANonlinearFormExtension*>(ext);
    MFEM_VERIFY(m_deferred && fa != nullptr && m_local_gradient,
                "ExaParNonlinearForm::AssembleRAP needs full assembly, deferred parallel assembly "
                "and a GetGradient() call first");
    mfem::ParFiniteElementSpace* pfes = ParFESpace();
    // The local gradient as a block-diagonal parallel matrix (wraps A_l, no copy), as in
    // mfem::ParNonlinearForm::GetGradient()
    mfem::SparseMatrix& A_l = const_cast<mfem::SparseMatrix&>(m_local_gradient->GetMatrix());
    mfem::HypreParMatrix dA(pfes->GetComm(), pfes->GlobalVSize(), pfes->GetDofOffsets(), &A_l);
    return std::unique_ptr<mfem::HypreParMatrix>(
        mfem::RAP(&dA, const_cast<mfem::HypreParMatrix*>(&T)));
}

void ExaParNonlinearForm::LocalGradient::SetMatrix(const mfem::SparseMatrix& A_l) {
    m_A_l = &A_l;
    const mfem::Operator* P = m_form.ParFESpace()->GetProlongationMatrix();
    height = width = P->Width();
    m_x_e.SetSize(width);
    m_x_l.SetSize(P->Height());
    m_y_l.SetSize(P->Height());
    for (mfem::Vector* v : {&m_x_e, &m_x_l, &m_y_l}) {
        v->UseDevice(true);
    }
}

void ExaParNonlinearForm::LocalGradient::Apply(const mfem::Vector& x,
                                               mfem::Vector& y,
                                               bool transpose) const {
    const mfem::Operator* P = m_form.ParFESpace()->GetProlongationMatrix();
    const mfem::Array<int>& ess = m_form.GetEssentialTrueDofs();
    // x_e = x with the essential entries zeroed
    m_x_e = x;
    SetEntries(ess, 0.0, m_x_e);
    P->Mult(m_x_e, m_x_l);
    if (transpose) {
        m_A_l->MultTranspose(m_x_l, m_y_l);
    } else {
        m_A_l->Mult(m_x_l, m_y_l);
    }
    P->MultTranspose(m_y_l, y);
    // y = x on the essential DOFs (identity rows)
    CopyEntries(ess, x, y);
}

void ExaParNonlinearForm::LocalGradient::Mult(const mfem::Vector& x, mfem::Vector& y) const {
    Apply(x, y, false);
}

void ExaParNonlinearForm::LocalGradient::MultTranspose(const mfem::Vector& x,
                                                       mfem::Vector& y) const {
    Apply(x, y, true);
}

void ExaParNonlinearForm::LocalGradient::AssembleDiagonal(mfem::Vector& diag) const {
    const mfem::Operator* P = m_form.ParFESpace()->GetProlongationMatrix();
    m_A_l->GetDiag(m_y_l);
    diag.SetSize(width);
    P->MultTranspose(m_y_l, diag);
    SetEntries(m_form.GetEssentialTrueDofs(), 1.0, diag);
}
