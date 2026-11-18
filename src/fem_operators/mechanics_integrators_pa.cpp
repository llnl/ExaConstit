// ExaNLFIntegrator and ICExaNLFIntegrator: partial assembly (PA) of the residual, the
// tangent stiffness action (and its transpose) and its diagonal.

#include "fem_operators/mechanics_integrators.hpp"
#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "fem_operators/mechanics_integrators_tensor.hpp"
#include "utilities/assembly_ops.hpp"
#include "utilities/mechanics_kernels.hpp"
#include "utilities/mechanics_log.hpp"
#include "utilities/unified_logger.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

#include "RAJA/RAJA.hpp"

#include <algorithm>
#include <iostream> // cerr
#include <math.h>   // log

// This performs the assembly step of our RHS side of our system:
// f_ik =
void ExaNLFIntegrator::AssemblePA(const mfem::FiniteElementSpace& fes) {
    CALI_CXX_MARK_SCOPE("enlfi_assemblePA");
    // The residual is assembled at the start of every Newton iteration, so the Jacobians are
    // copied from the (possibly moved) mesh every time
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, true);
    auto W = ir->GetWeights().Read();

    // return a pointer to beginning step stress. This is used for output visualization
    auto stress_end = m_sim_state->GetQuadratureFunction("cauchy_stress_end");

    const int dim = 3;

    if (dmat.Size() != (dim * dim * nqpts * nelems)) {
        dmat.SetSize(dim * dim * nqpts * nelems, mfem::Device::GetMemoryType());
        dmat.UseDevice(true);
    }

    const int DIM2 = 2;
    const int DIM3 = 3;
    const int DIM4 = 4;
    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};

    RAJA::Layout<DIM4> layout_jacob = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                 perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J(jacobian.Read(),
                                                                        layout_jacob);

    RAJA::Layout<DIM3> layout_stress = RAJA::make_permuted_layout({{2 * dim, nqpts, nelems}},
                                                                  perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> S(stress_end->ReadWrite(),
                                                                        layout_stress);

    RAJA::View<double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> D(dmat.ReadWrite(), layout_jacob);

    const int nqpts_ = nqpts;
    const int dim_ = dim;
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        double adj[dim_ * dim_];
        // So, we're going to say this view is constant however we're going to mutate the values
        // only in that one scoped section for the quadrature points. adj is actually in row
        // major memory order but if we set this to col. major than this view will act as the
        // transpose of adj A which is what we want.
        RAJA::View<const double, RAJA::Layout<DIM2>> A(&adj[0], dim_, dim_);
        // RAJA::View<const double, RAJA::Layout<DIM2, RAJA::Index_type, 0> > A(&adj[0],
        // layout_adj);
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            // adj(J) at this quadrature point
            exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);

            D(0, 0, j_qpts, i_elems) = S(0, j_qpts, i_elems) * A(0, 0) +
                                       S(5, j_qpts, i_elems) * A(0, 1) +
                                       S(4, j_qpts, i_elems) * A(0, 2);
            D(1, 0, j_qpts, i_elems) = S(0, j_qpts, i_elems) * A(1, 0) +
                                       S(5, j_qpts, i_elems) * A(1, 1) +
                                       S(4, j_qpts, i_elems) * A(1, 2);
            D(2, 0, j_qpts, i_elems) = S(0, j_qpts, i_elems) * A(2, 0) +
                                       S(5, j_qpts, i_elems) * A(2, 1) +
                                       S(4, j_qpts, i_elems) * A(2, 2);

            D(0, 1, j_qpts, i_elems) = S(5, j_qpts, i_elems) * A(0, 0) +
                                       S(1, j_qpts, i_elems) * A(0, 1) +
                                       S(3, j_qpts, i_elems) * A(0, 2);
            D(1, 1, j_qpts, i_elems) = S(5, j_qpts, i_elems) * A(1, 0) +
                                       S(1, j_qpts, i_elems) * A(1, 1) +
                                       S(3, j_qpts, i_elems) * A(1, 2);
            D(2, 1, j_qpts, i_elems) = S(5, j_qpts, i_elems) * A(2, 0) +
                                       S(1, j_qpts, i_elems) * A(2, 1) +
                                       S(3, j_qpts, i_elems) * A(2, 2);

            D(0, 2, j_qpts, i_elems) = S(4, j_qpts, i_elems) * A(0, 0) +
                                       S(3, j_qpts, i_elems) * A(0, 1) +
                                       S(2, j_qpts, i_elems) * A(0, 2);
            D(1, 2, j_qpts, i_elems) = S(4, j_qpts, i_elems) * A(1, 0) +
                                       S(3, j_qpts, i_elems) * A(1, 1) +
                                       S(2, j_qpts, i_elems) * A(1, 2);
            D(2, 2, j_qpts, i_elems) = S(4, j_qpts, i_elems) * A(2, 0) +
                                       S(3, j_qpts, i_elems) * A(2, 1) +
                                       S(2, j_qpts, i_elems) * A(2, 2);
        } // End of doing J_{ij}\sigma_{jk} / nqpts loop
    }); // End of elements
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            for (int i = 0; i < dim_; i++) {
                for (int j = 0; j < dim_; j++) {
                    D(j, i, j_qpts, i_elems) *= W[j_qpts];
                }
            }
        }
    });
}

// The gradient PA stores nothing of its own: the kernels read the 6x6 tangent from the
// tangent_stiffness quadrature function and the Jacobians set up by SetupGeometry, and apply
// B^T C B one quadrature point at a time (see ApplyTangentPA below).
void ExaNLFIntegrator::AssembleGradPA(const mfem::Vector& /* x */,
                                      const mfem::FiniteElementSpace& fes) {
    this->AssembleGradPA(fes);
}

void ExaNLFIntegrator::AssembleGradPA(const mfem::FiniteElementSpace& fes) {
    CALI_CXX_MARK_SCOPE("enlfi_assemblePAG");
    // AssemblePA, which comes first in a Newton iteration, has copied the Jacobians from the
    // mesh already; they are only copied here if they are not set up yet
    SetupGeometry(fes, false);
}

// Here we're applying the following action operation using the assembled "D" 2nd order
// tensor found above:
// y_{ik} = \nabla_{ij}\phi^T_{\epsilon} D_{jk}
void ExaNLFIntegrator::AddMultPA(const mfem::Vector& /*x*/, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amPAV");
    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;
    const int DIM3 = 3;
    const int DIM4 = 4;

    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};
    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    // Swapped over to row order since it makes sense in later applications...
    // Should make C row order as well for PA operations
    RAJA::Layout<DIM4> layout_tensor = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                  perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> D(dmat.Read(), layout_tensor);
    // Our field variables that are inputs and outputs
    RAJA::Layout<DIM3> layout_field = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Y(y.ReadWrite(), layout_field);
    // Transpose of the local gradient variable
    RAJA::Layout<DIM3> layout_grads = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Gt(grad.Read(), layout_grads);

    const int nqpts_ = nqpts;
    const int dim_ = dim;
    const int nnodes_ = nnodes;
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            for (int k = 0; k < dim_; k++) {
                for (int j = 0; j < dim_; j++) {
                    for (int i = 0; i < nnodes_; i++) {
                        Y(i, k, i_elems) += Gt(i, j, j_qpts) * D(j, k, j_qpts, i_elems);
                    }
                }
            } // End of the final action of Y_{ik} += Gt_{ij} T_{jk}
        } // End of nQpts
    }); // End of nelems
}

namespace {

// -----------------------------------------------------------------------------
// ApplyTangentPA
//
// y += K x (or K^T x) for the tangent stiffness
//   K_e = sum_q w_q det(J_q) B_q^T C_q B_q
// of every element, without forming K_e: one element per thread, the five quadrature point
// steps of mechanics_integrators_kernels.hpp at each point.
//
// With nbar (the element-averaged shape gradients of the B-bar ICExaNLFIntegrator), B̄
// replaces B on both sides (Hughes 1980):
// - trial side: the velocity gradient's trace is replaced by the element average
//   tr_bar = sum_a,k dNbar_a/dx_k x_e(a, k) (BBarCorrectVelocityGradient);
// - test side: B̄^T S = B^T dev(S) + Nbar tr(S) / 3, the deviatoric stress through the
//   point's gradients and the pressure through the averaged ones.
//
// Layouts: see mechanics_integrators_kernels.hpp; nbar is (nnodes, 3, nelems).
// -----------------------------------------------------------------------------
void ApplyTangentPA(const int nqpts,
                    const int nelems,
                    const int nnodes,
                    const double* dshape,
                    const double* jacobian,
                    const double* tangent,
                    const double* weights,
                    const double* nbar,
                    const bool transpose,
                    const double* x,
                    double* y) {
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        const double* x_e = x + 3 * nnodes * i_elems;
        double* y_e = y + 3 * nnodes * i_elems;
        const double* nbar_e = nbar ? nbar + 3 * nnodes * i_elems : nullptr;
        const double tr_bar = nbar_e ? exaconstit::kernel::BBarTrace(nnodes, nbar_e, x_e) : 0.0;
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const int qpt = j_qpts + nqpts * i_elems;
            const double* dshape_q = dshape + 3 * nnodes * j_qpts;

            double adj[9];
            const double detJ = exaconstit::kernel::Adjugate3D(jacobian + 9 * qpt, adj);

            double grad_ref[3][3], vgrad[3][3], stress[3][3], stress_ref[3][3];
            exaconstit::kernel::ReferenceGradient(nnodes, dshape_q, x_e, grad_ref);
            exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
            if (nbar_e) {
                // vgrad is det(J) L, so the average trace is scaled the same way
                exaconstit::kernel::BBarCorrectVelocityGradient(detJ * tr_bar, &vgrad[0][0]);
            }
            exaconstit::kernel::VoigtTangentAction(
                tangent + 36 * qpt, vgrad, weights[j_qpts] / detJ, transpose, stress);
            const double pressure = nbar_e ? exaconstit::kernel::DeviatoricStress(stress) : 0.0;
            exaconstit::kernel::ReferenceStress(adj, stress, stress_ref);
            exaconstit::kernel::AddReferenceGradientTranspose(nnodes, dshape_q, stress_ref, y_e);
            if (nbar_e) {
                // stress is w C : Lbar, so p already holds w: the pressure term det(J) Nbar p
                for (int i = 0; i < 3 * nnodes; i++) {
                    y_e[i] += detJ * pressure * nbar_e[i];
                }
            }
        }
    });
}

// -----------------------------------------------------------------------------
// ApplyTangent
//
// y += K x (or K^T x), with or without B-bar (nbar as in ApplyTangentPA): the sum factorization
// kernel ApplyTangentPAHex (mechanics_integrators_tensor.cpp) for hexahedra of order 1 and 2,
// ApplyTangentPA otherwise. el is the typical element of the space, ir the rule of the
// tangent quadrature function.
// -----------------------------------------------------------------------------
void ApplyTangent(const mfem::FiniteElement& el,
                  const mfem::IntegrationRule& ir,
                  const int nelems,
                  const int nnodes,
                  const double* dshape,
                  const double* jacobian,
                  const double* tangent,
                  const double* nbar,
                  const bool transpose,
                  const double* x,
                  double* y) {
    if (exaconstit::kernel::ApplyTangentPAHex(
            el, ir, nelems, jacobian, tangent, nbar, transpose, x, y)) {
        return;
    }
    ApplyTangentPA(ir.GetNPoints(),
                   nelems,
                   nnodes,
                   dshape,
                   jacobian,
                   tangent,
                   ir.GetWeights().Read(),
                   nbar,
                   transpose,
                   x,
                   y);
}

} // namespace

// y += K x, see ApplyTangent. SetupGeometry (from AssembleGradPA) has checked that the
// problem is 3D.
void ExaNLFIntegrator::AddMultGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amPAG");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    MFEM_ASSERT(m_typical_fe != nullptr && ir.GetNPoints() == nqpts,
                "AssembleGradPA must come first");
    ApplyTangent(*m_typical_fe,
                 ir,
                 nelems,
                 nnodes,
                 grad.Read(),
                 jacobian.Read(),
                 tangent->Read(),
                 nullptr,
                 false,
                 x.Read(),
                 y.ReadWrite());
}

// y += K^T x, see ApplyTangent. The transpose is needed by the trust-region dogleg solver,
// whose Cauchy point uses the merit function gradient K^T r.
void ExaNLFIntegrator::AddMultTransposeGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amTGPA");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    MFEM_ASSERT(m_typical_fe != nullptr && ir.GetNPoints() == nqpts,
                "AssembleGradPA must come first");
    ApplyTangent(*m_typical_fe,
                 ir,
                 nelems,
                 nnodes,
                 grad.Read(),
                 jacobian.Read(),
                 tangent->Read(),
                 nullptr,
                 true,
                 x.Read(),
                 y.ReadWrite());
}

namespace {

// -----------------------------------------------------------------------------
// AssembleTangentDiagonal
//
// diag += the diagonal of K_e = sum_q w_q det(J_q) B^T C B of every element (B̄ in place of B
// when nbar is given, as in ApplyTangentPA): one thread per element node a, which builds the
// diagonal block K_e(a, a) with the same TestNodeTangent / AddTangentBlock steps as
// AssembleTangentEAChunks (mechanics_integrators_ea.cpp). Layouts: see
// mechanics_integrators_kernels.hpp; diag is an E-vector.
// -----------------------------------------------------------------------------
void AssembleTangentDiagonal(const int nqpts,
                             const int nelems,
                             const int nnodes,
                             const double* dshape,
                             const double* jacobian,
                             const double* tangent,
                             const double* weights,
                             const double* nbar,
                             double* diag) {
    mfem::forall(nelems * nnodes, [=] MFEM_HOST_DEVICE(int idx) {
        const int a = idx % nnodes;
        const int i_elems = idx / nnodes;
        const double* nbar_e = nbar ? nbar + 3 * nnodes * i_elems : nullptr;
        double block[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const int qpt = j_qpts + nqpts * i_elems;
            const double* dshape_q = dshape + 3 * nnodes * j_qpts;
            double adj[9];
            const double detJ = exaconstit::kernel::Adjugate3D(jacobian + 9 * qpt, adj);
            double grad_a[3], shift_a[3];
            exaconstit::kernel::ScaledShapeGradient(nnodes, a, dshape_q, adj, grad_a);
            exaconstit::kernel::BBarShift(nnodes, a, nbar_e, detJ, grad_a, shift_a);
            double node_tangent[3][6];
            exaconstit::kernel::TestNodeTangent(
                tangent + 36 * qpt, grad_a, shift_a, weights[j_qpts] / detJ, node_tangent);
            exaconstit::kernel::AddTangentBlock(node_tangent, grad_a, shift_a, block);
        }
        for (int c = 0; c < 3; c++) {
            diag[a + nnodes * (c + 3 * i_elems)] += block[c][c];
        }
    });
}

} // namespace

// This assembles the diagonal of our LHS which can be used as a preconditioner, see
// AssembleTangentDiagonal. SetupGeometry (from AssembleGradPA) has checked that the problem is
// 3D.
void ExaNLFIntegrator::AssembleGradDiagonalPA(mfem::Vector& diag) const {
    CALI_CXX_MARK_SCOPE("enlfi_AssembleGradDiagonalPA");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    AssembleTangentDiagonal(nqpts,
                            nelems,
                            nnodes,
                            grad.Read(),
                            jacobian.Read(),
                            tangent->Read(),
                            ir.GetWeights().Read(),
                            nullptr,
                            diag.ReadWrite());
}

// -----------------------------------------------------------------------------
// ICExaNLFIntegrator::AssembleGradPA
//
// Sets up geometric data and ensures element-averaged derivatives are ready. As for the
// base class, nothing else is stored: AddMultGradPA / AddMultTransposeGradPA apply the
// B-bar action with the 6x6 tangent on the fly (the kernels of ApplyTangent with the averaged
// derivatives N̄).
// -----------------------------------------------------------------------------
void ICExaNLFIntegrator::AssembleGradPA(const mfem::Vector& /* x */,
                                        const mfem::FiniteElementSpace& fes) {
    this->AssembleGradPA(fes);
}

void ICExaNLFIntegrator::AssembleGradPA(const mfem::FiniteElementSpace& fes) {
    CALI_CXX_MARK_SCOPE("icenlfi_assembleGradPA");

    // Shape function derivatives and Jacobians (set up by AssemblePA already, normally)
    SetupGeometry(fes, false);

    // Element-averaged derivatives N̄(a, k, elem) are computed by AssemblePA().
    // If they have not been computed yet, force a call now so the gradient PA
    // kernels can use them. The AssemblePA path is idempotent and safe to call
    // even if it has been called previously (it re-zeroes and recomputes).
    if (elem_deriv_shapes.Size() != (nnodes * space_dims * nelems)) {
        this->AssemblePA(fes);
    }
}

// This assembles the diagonal of our LHS which can be used as a preconditioner: the B-bar
// diagonal of AssembleTangentDiagonal.
void ICExaNLFIntegrator::AssembleGradDiagonalPA(mfem::Vector& diag) const {
    CALI_CXX_MARK_SCOPE("icenlfi_AssembleGradDiagonalPA");
    MFEM_ASSERT(elem_deriv_shapes.Size() == nnodes * space_dims * nelems,
                "AssembleGradPA (or AssemblePA) must come first");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    AssembleTangentDiagonal(nqpts,
                            nelems,
                            nnodes,
                            grad.Read(),
                            jacobian.Read(),
                            tangent->Read(),
                            ir.GetWeights().Read(),
                            elem_deriv_shapes.Read(),
                            diag.ReadWrite());
}

// This performs the assembly step of our RHS side of our system:
// f_ik =
void ICExaNLFIntegrator::AssemblePA(const mfem::FiniteElementSpace& fes) {
    CALI_CXX_MARK_SCOPE("icenlfi_assemblePA");
    // The residual is assembled at the start of every Newton iteration, so the Jacobians are
    // copied from the (possibly moved) mesh every time
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, true);
    auto W = ir->GetWeights().Read();

    const int dim = 3;

    if (elem_deriv_shapes.Size() != (nnodes * dim * nelems)) {
        elem_deriv_shapes.SetSize(nnodes * space_dims * nelems, mfem::Device::GetMemoryType());
        elem_deriv_shapes.UseDevice();
    }

    // Element-averaged shape gradients with the shared B-bar implementation
    // (utilities/mechanics_kernels.hpp), the same code the material models use.
    exaconstit::kernel::ElementAveragedShapeGradients(
        nqpts, nelems, nnodes, jacobian.Read(), grad.Read(), W, elem_deriv_shapes.Write());
}

// y += K̄ x with K̄ = sum_q w_q det(J_q) B̄^T C B̄, the B-bar tangent stiffness: the PA kernels
// of ApplyTangent with the element-averaged derivatives N̄ (computed by AssemblePA).
void ICExaNLFIntegrator::AddMultGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("icenlfi_amGPA");
    MFEM_ASSERT(m_typical_fe != nullptr && elem_deriv_shapes.Size() == nnodes * space_dims * nelems,
                "AssembleGradPA (or AssemblePA) must come first");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    ApplyTangent(*m_typical_fe,
                 ir,
                 nelems,
                 nnodes,
                 grad.Read(),
                 jacobian.Read(),
                 tangent->Read(),
                 elem_deriv_shapes.Read(),
                 false,
                 x.Read(),
                 y.ReadWrite());
}

// y += K̄^T x: (B̄^T C B̄)^T = B̄^T C^T B̄, so only the tangent is transposed. Needed, as for
// the base class, by the trust-region dogleg solver.
void ICExaNLFIntegrator::AddMultTransposeGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("icenlfi_amTGPA");
    MFEM_ASSERT(m_typical_fe != nullptr && elem_deriv_shapes.Size() == nnodes * space_dims * nelems,
                "AssembleGradPA (or AssemblePA) must come first");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    ApplyTangent(*m_typical_fe,
                 ir,
                 nelems,
                 nnodes,
                 grad.Read(),
                 jacobian.Read(),
                 tangent->Read(),
                 elem_deriv_shapes.Read(),
                 true,
                 x.Read(),
                 y.ReadWrite());
}

// Here we're applying the following action operation using the assembled "D" 2nd order
// tensor found above:
// y_{ik} = \nabla_{ij}\phi^T_{\epsilon} D_{jk}
void ICExaNLFIntegrator::AddMultPA(const mfem::Vector& /*x*/, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("icenlfi_amPAV");

    // return a pointer to beginning step stress. This is used for output visualization
    auto stress_end = m_sim_state->GetQuadratureFunction("cauchy_stress_end");

    const mfem::IntegrationRule& ir =
        m_sim_state->GetQuadratureFunction("tangent_stiffness")->GetSpaceShared()->GetIntRule(0);
    auto W = ir.GetWeights().Read();

    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;
    const int DIM2 = 2;
    const int DIM3 = 3;
    const int DIM4 = 4;

    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};
    std::array<RAJA::idx_t, DIM2> perm2{{1, 0}};

    RAJA::Layout<DIM4> layout_jacob = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                 perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J(jacobian.Read(),
                                                                        layout_jacob);

    RAJA::Layout<DIM3> layout_stress = RAJA::make_permuted_layout({{2 * dim, nqpts, nelems}},
                                                                  perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> S(stress_end->ReadWrite(),
                                                                        layout_stress);

    // Our field variables that are inputs and outputs
    RAJA::Layout<DIM3> layout_field = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Y(y.ReadWrite(), layout_field);
    // Transpose of the local gradient variable
    RAJA::Layout<DIM3> layout_grads = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Gt(grad.Read(), layout_grads);

    RAJA::Layout<DIM3> layout_egrads = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> elem_deriv_shapes_view(
        elem_deriv_shapes.Read(), layout_egrads);

    RAJA::Layout<DIM2> layout_adj = RAJA::make_permuted_layout({{dim, dim}}, perm2);

    const double i3 = 1.0 / 3.0;
    const int nqpts_ = nqpts;
    const int dim_ = dim;
    const int nnodes_ = nnodes;

    // This loop we'll want to parallelize the rest are all serial for now.
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        double adj[dim_ * dim_];
        double c_detJ;
        double idetJ;
        // So, we're going to say this view is constant however we're going to mutate the values
        // only in that one scoped section for the quadrature points.
        RAJA::View<const double, RAJA::Layout<DIM2, RAJA::Index_type, 0>> A(&adj[0], layout_adj);
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            // adj(J) and det(J) at this quadrature point
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);
            idetJ = 1.0 / detJ;
            c_detJ = detJ * W[j_qpts];
            for (int knds = 0; knds < nnodes_; knds++) {
                const double bx = idetJ *
                                  (Gt(knds, 0, j_qpts) * A(0, 0) + Gt(knds, 1, j_qpts) * A(0, 1) +
                                   Gt(knds, 2, j_qpts) * A(0, 2));

                const double by = idetJ *
                                  (Gt(knds, 0, j_qpts) * A(1, 0) + Gt(knds, 1, j_qpts) * A(1, 1) +
                                   Gt(knds, 2, j_qpts) * A(1, 2));

                const double bz = idetJ *
                                  (Gt(knds, 0, j_qpts) * A(2, 0) + Gt(knds, 1, j_qpts) * A(2, 1) +
                                   Gt(knds, 2, j_qpts) * A(2, 2));

                const double b4 = i3 * (elem_deriv_shapes_view(knds, 0, i_elems) - bx);
                const double b5 = b4 + bx;
                const double b6 = i3 * (elem_deriv_shapes_view(knds, 1, i_elems) - by);
                const double b7 = b6 + by;
                const double b8 = i3 * (elem_deriv_shapes_view(knds, 2, i_elems) - bz);
                const double b9 = b8 + bz;

                Y(knds, 0, i_elems) += c_detJ *
                                       (b4 * S(1, j_qpts, i_elems) + b4 * S(2, j_qpts, i_elems) +
                                        b5 * S(0, j_qpts, i_elems) + by * S(5, j_qpts, i_elems) +
                                        bz * S(4, j_qpts, i_elems));

                Y(knds, 1, i_elems) += c_detJ *
                                       (b6 * S(0, j_qpts, i_elems) + b6 * S(2, j_qpts, i_elems) +
                                        b7 * S(1, j_qpts, i_elems) + bx * S(5, j_qpts, i_elems) +
                                        bz * S(3, j_qpts, i_elems));

                Y(knds, 2, i_elems) += c_detJ *
                                       (b8 * S(0, j_qpts, i_elems) + b8 * S(1, j_qpts, i_elems) +
                                        b9 * S(2, j_qpts, i_elems) + bx * S(4, j_qpts, i_elems) +
                                        by * S(3, j_qpts, i_elems));
            } // End of nnodes
        } // End of nQpts
    }); // End of nelems
}
