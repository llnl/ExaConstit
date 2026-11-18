// ExaNLFIntegrator and ICExaNLFIntegrator: partial assembly (PA) of the residual, the
// tangent stiffness action (and its transpose) and its diagonal.

#include "fem_operators/mechanics_integrators.hpp"
#include "fem_operators/mechanics_integrators_kernels.hpp"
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
// y += K x (or K^T x) for the standard (non-B-bar) tangent stiffness
//   K_e = sum_q w_q det(J_q) B_q^T C_q B_q
// of every element, without forming K_e: one element per thread, the five quadrature point
// steps of mechanics_integrators_kernels.hpp at each point.
//
// nqpts, nelems, nnodes: sizes; dshape: reference shape derivatives (nnodes, 3, nqpts);
// jacobian: (3, 3, nqpts, nelems); tangent: (6, 6, nqpts, nelems); weights: nqpts values;
// x, y: E-vectors (nnodes, 3, nelems). All first index fastest.
// -----------------------------------------------------------------------------
void ApplyTangentPA(const int nqpts,
                    const int nelems,
                    const int nnodes,
                    const double* dshape,
                    const double* jacobian,
                    const double* tangent,
                    const double* weights,
                    const bool transpose,
                    const double* x,
                    double* y) {
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        const double* x_e = x + 3 * nnodes * i_elems;
        double* y_e = y + 3 * nnodes * i_elems;
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const int qpt = j_qpts + nqpts * i_elems;
            const double* dshape_q = dshape + 3 * nnodes * j_qpts;

            double adj[9];
            const double detJ = exaconstit::kernel::Adjugate3D(jacobian + 9 * qpt, adj);

            double grad_ref[3][3], vgrad[3][3], stress[3][3], stress_ref[3][3];
            exaconstit::kernel::ReferenceGradient(nnodes, dshape_q, x_e, grad_ref);
            exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
            exaconstit::kernel::VoigtTangentAction(
                tangent + 36 * qpt, vgrad, weights[j_qpts] / detJ, transpose, stress);
            exaconstit::kernel::ReferenceStress(adj, stress, stress_ref);
            exaconstit::kernel::AddReferenceGradientTranspose(nnodes, dshape_q, stress_ref, y_e);
        }
    });
}

} // namespace

// y += K x, see ApplyTangentPA. SetupGeometry (from AssembleGradPA) has checked that the
// problem is 3D.
void ExaNLFIntegrator::AddMultGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amPAG");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    ApplyTangentPA(nqpts,
                   nelems,
                   nnodes,
                   grad.Read(),
                   jacobian.Read(),
                   tangent->Read(),
                   ir.GetWeights().Read(),
                   false,
                   x.Read(),
                   y.ReadWrite());
}

// y += K^T x, see ApplyTangentPA. The transpose is needed by the trust-region dogleg solver,
// whose Cauchy point uses the merit function gradient K^T r.
void ExaNLFIntegrator::AddMultTransposeGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amTGPA");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    ApplyTangentPA(nqpts,
                   nelems,
                   nnodes,
                   grad.Read(),
                   jacobian.Read(),
                   tangent->Read(),
                   ir.GetWeights().Read(),
                   true,
                   x.Read(),
                   y.ReadWrite());
}

// This assembles the diagonal of our LHS which can be used as a preconditioner
void ExaNLFIntegrator::AssembleGradDiagonalPA(mfem::Vector& diag) const {
    CALI_CXX_MARK_SCOPE("enlfi_AssembleGradDiagonalPA");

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

    // bunch of helper RAJA views to make dealing with data easier down below in our kernel.

    RAJA::Layout<DIM4> layout_tensor = RAJA::make_permuted_layout(
        {{2 * dim, 2 * dim, nqpts, nelems}}, perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> K(
        m_sim_state->GetQuadratureFunction("tangent_stiffness")->Read(), layout_tensor);

    // Our field variables that are inputs and outputs
    RAJA::Layout<DIM3> layout_field = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Y(diag.ReadWrite(), layout_field);

    RAJA::Layout<DIM4> layout_jacob = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                 perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J(jacobian.Read(),
                                                                        layout_jacob);

    RAJA::Layout<DIM2> layout_adj = RAJA::make_permuted_layout({{dim, dim}}, perm2);

    RAJA::Layout<DIM3> layout_grads = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Gt(grad.Read(), layout_grads);

    const int nqpts_ = nqpts;
    const int dim_ = dim;
    const int nnodes_ = nnodes;
    // This loop we'll want to parallelize the rest are all serial for now.
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        double adj[dim_ * dim_];
        double c_detJ;
        // So, we're going to say this view is constant however we're going to mutate the values
        // only in that one scoped section for the quadrature points.
        RAJA::View<const double, RAJA::Layout<DIM2, RAJA::Index_type, 0>> A(&adj[0], layout_adj);
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            // adj(J) and det(J) at this quadrature point
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);
            c_detJ = 1.0 / detJ * W[j_qpts];
            for (int knodes = 0; knodes < nnodes_; knodes++) {
                const double bx = Gt(knodes, 0, j_qpts) * A(0, 0) +
                                  Gt(knodes, 1, j_qpts) * A(0, 1) + Gt(knodes, 2, j_qpts) * A(0, 2);

                const double by = Gt(knodes, 0, j_qpts) * A(1, 0) +
                                  Gt(knodes, 1, j_qpts) * A(1, 1) + Gt(knodes, 2, j_qpts) * A(1, 2);

                const double bz = Gt(knodes, 0, j_qpts) * A(2, 0) +
                                  Gt(knodes, 1, j_qpts) * A(2, 1) + Gt(knodes, 2, j_qpts) * A(2, 2);

                Y(knodes, 0, i_elems) +=
                    c_detJ * (bx * (bx * K(0, 0, j_qpts, i_elems) + by * K(0, 5, j_qpts, i_elems) +
                                    bz * K(0, 4, j_qpts, i_elems)) +
                              by * (bx * K(5, 0, j_qpts, i_elems) + by * K(5, 5, j_qpts, i_elems) +
                                    bz * K(5, 4, j_qpts, i_elems)) +
                              bz * (bx * K(4, 0, j_qpts, i_elems) + by * K(4, 5, j_qpts, i_elems) +
                                    bz * K(4, 4, j_qpts, i_elems)));

                Y(knodes, 1, i_elems) +=
                    c_detJ * (bx * (bx * K(5, 5, j_qpts, i_elems) + by * K(5, 1, j_qpts, i_elems) +
                                    bz * K(5, 3, j_qpts, i_elems)) +
                              by * (bx * K(1, 5, j_qpts, i_elems) + by * K(1, 1, j_qpts, i_elems) +
                                    bz * K(1, 3, j_qpts, i_elems)) +
                              bz * (bx * K(3, 5, j_qpts, i_elems) + by * K(3, 1, j_qpts, i_elems) +
                                    bz * K(3, 3, j_qpts, i_elems)));

                Y(knodes, 2, i_elems) +=
                    c_detJ * (bx * (bx * K(4, 4, j_qpts, i_elems) + by * K(4, 3, j_qpts, i_elems) +
                                    bz * K(4, 2, j_qpts, i_elems)) +
                              by * (bx * K(3, 4, j_qpts, i_elems) + by * K(3, 3, j_qpts, i_elems) +
                                    bz * K(3, 2, j_qpts, i_elems)) +
                              bz * (bx * K(2, 4, j_qpts, i_elems) + by * K(2, 3, j_qpts, i_elems) +
                                    bz * K(2, 2, j_qpts, i_elems)));
            }
        }
    });
}

// -----------------------------------------------------------------------------
// ICExaNLFIntegrator::AssembleGradPA
//
// Sets up geometric data and ensures element-averaged derivatives are ready.
// As for the base class, no D tensor is pre-assembled: the volumetric correction
// couples element-constant data (volume-averaged derivatives N̄) with
// per-quadrature-point data (C, adj(J)), and AddMultGradPA /
// AddMultTransposeGradPA apply the B-bar action on the fly in physical space.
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

    // The B-bar gradient PA kernels read the material tangent as a full 3x3x3x3 tensor per
    // quadrature point, while the "tangent_stiffness" QF stores 6x6 Voigt matrices.
    // Expand it into pa_mat with TransformMatGradTo4D.
    const int ntensor = space_dims * space_dims * space_dims * space_dims * nqpts * nelems;
    if (pa_mat.Size() != ntensor) {
        pa_mat.SetSize(ntensor, mfem::Device::GetMemoryType());
        pa_mat.UseDevice(true);
    }
    TransformMatGradTo4D(m_sim_state->GetQuadratureFunction("tangent_stiffness"), pa_mat);
}

// This assembles the diagonal of our LHS which can be used as a preconditioner
void ICExaNLFIntegrator::AssembleGradDiagonalPA(mfem::Vector& diag) const {
    CALI_CXX_MARK_SCOPE("icenlfi_AssembleGradDiagonalPA");

    const mfem::IntegrationRule& ir =
        m_sim_state->GetQuadratureFunction("tangent_stiffness")->GetSpaceShared()->GetIntRule(0);
    auto W = ir.GetWeights().Read();

    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;

    const int DIM2 = 2;
    const int DIM3 = 3;
    const int DIM4 = 4;

    // bunch of helper RAJA views to make dealing with data easier down below in our kernel.

    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};
    std::array<RAJA::idx_t, DIM2> perm2{{1, 0}};

    // bunch of helper RAJA views to make dealing with data easier down below in our kernel.

    RAJA::Layout<DIM4> layout_tensor = RAJA::make_permuted_layout(
        {{2 * dim, 2 * dim, nqpts, nelems}}, perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> K(
        m_sim_state->GetQuadratureFunction("tangent_stiffness")->Read(), layout_tensor);

    // Our field variables that are inputs and outputs
    RAJA::Layout<DIM3> layout_field = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Y(diag.ReadWrite(), layout_field);

    RAJA::Layout<DIM4> layout_jacob = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}},
                                                                 perm4);
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J(jacobian.Read(),
                                                                        layout_jacob);

    RAJA::Layout<DIM2> layout_adj = RAJA::make_permuted_layout({{dim, dim}}, perm2);

    RAJA::Layout<DIM3> layout_grads = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Gt(grad.Read(), layout_grads);

    RAJA::Layout<DIM3> layout_egrads = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> elem_deriv_shapes_view(
        elem_deriv_shapes.Read(), layout_egrads);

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

                const double k11w = c_detJ *
                                    (b4 * K(1, 1, j_qpts, i_elems) + b4 * K(1, 2, j_qpts, i_elems) +
                                     b5 * K(1, 0, j_qpts, i_elems) + by * K(1, 5, j_qpts, i_elems) +
                                     bz * K(1, 4, j_qpts, i_elems) + b4 * K(2, 1, j_qpts, i_elems) +
                                     b4 * K(2, 2, j_qpts, i_elems) + b5 * K(2, 0, j_qpts, i_elems) +
                                     by * K(2, 5, j_qpts, i_elems) + bz * K(2, 4, j_qpts, i_elems));

                const double k11x = c_detJ *
                                    (b4 * K(0, 1, j_qpts, i_elems) + b4 * K(0, 2, j_qpts, i_elems) +
                                     b5 * K(0, 0, j_qpts, i_elems) + by * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 4, j_qpts, i_elems));

                const double k11y = c_detJ *
                                    (b4 * K(5, 1, j_qpts, i_elems) + b4 * K(5, 2, j_qpts, i_elems) +
                                     b5 * K(5, 0, j_qpts, i_elems) + by * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 4, j_qpts, i_elems));

                const double k11z = c_detJ *
                                    (b4 * K(4, 1, j_qpts, i_elems) + b4 * K(4, 2, j_qpts, i_elems) +
                                     b5 * K(4, 0, j_qpts, i_elems) + by * K(4, 5, j_qpts, i_elems) +
                                     bz * K(4, 4, j_qpts, i_elems));

                const double k22w = c_detJ *
                                    (b6 * K(0, 0, j_qpts, i_elems) + b6 * K(0, 2, j_qpts, i_elems) +
                                     b7 * K(0, 1, j_qpts, i_elems) + bx * K(0, 5, j_qpts, i_elems) +
                                     bz * K(0, 3, j_qpts, i_elems) + b6 * K(2, 0, j_qpts, i_elems) +
                                     b6 * K(2, 2, j_qpts, i_elems) + b7 * K(2, 1, j_qpts, i_elems) +
                                     bx * K(2, 5, j_qpts, i_elems) + bz * K(2, 3, j_qpts, i_elems));

                const double k22x = c_detJ *
                                    (b6 * K(1, 0, j_qpts, i_elems) + b6 * K(1, 2, j_qpts, i_elems) +
                                     b7 * K(1, 1, j_qpts, i_elems) + bx * K(1, 5, j_qpts, i_elems) +
                                     bz * K(1, 3, j_qpts, i_elems));

                const double k22y = c_detJ *
                                    (b6 * K(5, 0, j_qpts, i_elems) + b6 * K(5, 2, j_qpts, i_elems) +
                                     b7 * K(5, 1, j_qpts, i_elems) + bx * K(5, 5, j_qpts, i_elems) +
                                     bz * K(5, 3, j_qpts, i_elems));

                const double k22z = c_detJ *
                                    (b6 * K(3, 0, j_qpts, i_elems) + b6 * K(3, 2, j_qpts, i_elems) +
                                     b7 * K(3, 1, j_qpts, i_elems) + bx * K(3, 5, j_qpts, i_elems) +
                                     bz * K(3, 3, j_qpts, i_elems));

                const double k33w = c_detJ *
                                    (b8 * K(0, 0, j_qpts, i_elems) + b8 * K(0, 1, j_qpts, i_elems) +
                                     b9 * K(0, 2, j_qpts, i_elems) + bx * K(0, 4, j_qpts, i_elems) +
                                     by * K(0, 3, j_qpts, i_elems) + b8 * K(1, 0, j_qpts, i_elems) +
                                     b8 * K(1, 1, j_qpts, i_elems) + b9 * K(1, 2, j_qpts, i_elems) +
                                     bx * K(1, 4, j_qpts, i_elems) + by * K(1, 3, j_qpts, i_elems));

                const double k33x = c_detJ *
                                    (b8 * K(2, 0, j_qpts, i_elems) + b8 * K(2, 1, j_qpts, i_elems) +
                                     b9 * K(2, 2, j_qpts, i_elems) + bx * K(2, 4, j_qpts, i_elems) +
                                     by * K(2, 3, j_qpts, i_elems));

                const double k33y = c_detJ *
                                    (b8 * K(4, 0, j_qpts, i_elems) + b8 * K(4, 1, j_qpts, i_elems) +
                                     b9 * K(4, 2, j_qpts, i_elems) + bx * K(4, 4, j_qpts, i_elems) +
                                     by * K(4, 3, j_qpts, i_elems));

                const double k33z = c_detJ *
                                    (b8 * K(3, 0, j_qpts, i_elems) + b8 * K(3, 1, j_qpts, i_elems) +
                                     b9 * K(3, 2, j_qpts, i_elems) + bx * K(3, 4, j_qpts, i_elems) +
                                     by * K(3, 3, j_qpts, i_elems));

                Y(knds, 0, i_elems) += b4 * k11w + b5 * k11x + by * k11y + bz * k11z;
                Y(knds, 1, i_elems) += b6 * k22w + b7 * k22x + bx * k22y + bz * k22z;
                Y(knds, 2, i_elems) += b8 * k33w + b9 * k33x + bx * k33y + by * k33z;
            }
        }
    });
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

// -----------------------------------------------------------------------------
// ICExaNLFIntegrator::AddMultGradPA
//
// Native B-bar tangent stiffness PA action: y += K̄ * x where
//   K̄ = ∫ B̄^T C B̄ dΩ
// and B̄ is the B-bar strain-displacement matrix from Hughes (1980).
//
// Because B̄ couples element-constant volume-averaged data with per-qpt data,
// we work in physical space and access C directly from the simulation state's
// tangent stiffness quadrature function.
//
// Algorithm per element, per quadrature point (q):
//   1. Hoist tr_bar (element-constant) outside the qpt loop:
//        tr_bar = sum_{a,k} N̄(a,k) * V(a,k)
//      This is the volume-averaged trace of the velocity gradient that B̄
//      uses in place of the per-qpt trace.
//
//   2. Compute the adjugate matrix and Jacobian determinant from the cached
//      Jacobian. Adjugate is used to transform reference derivatives Gt to
//      physical derivatives:
//        dN(a,j) = (1/detJ) * sum_k Gt(a,k,q) * adj(j,k)
//      (Adjugate uses inverse-transpose convention; same as in the standard
//      ExaNLFIntegrator AssembleGradPA kernel.)
//
//   3. Compute physical velocity gradient:
//        L(i,j) = sum_a dN(a,j) * V(a,i)
//
//   4. Compute B-bar trace correction:
//        Δtr = (tr_bar - tr(L)) / 3
//      and modified velocity gradient:
//        L̄(i,j) = L(i,j) + δ_ij * Δtr
//      which replaces the volumetric trace of L with tr_bar (Hughes' B-bar).
//
//   5. Apply material tangent (forward direction):
//        σ'(j,k) = sum_{l,m} C(j,k,l,m) * L̄(l,m)
//      C is fetched on the fly from the tangent_stiffness quadrature function.
//
//   6. Compute pressure (volumetric) part of σ':
//        p' = (1/3) * tr(σ')
//
//   7. Accumulate into Y with B-bar test side. The test side replaces the
//      pressure contribution to nodal forces using the volume-averaged
//      derivatives N̄ in place of the per-qpt dN:
//        Y(a,k) += [sum_j dN(a,j) σ'(j,k) + (N̄(a,k) - dN(a,k)) p'] * w * detJ
//      The first term is the standard B^T σ' force, the second redirects the
//      pressure piece through N̄.
//
// Verification properties:
//   - For symmetric C, the result must equal the forward action of any
//     symmetric formulation (B̄^T C B̄ is symmetric).
//   - For a uniform-Jacobian mesh where tr_bar agrees with the per-qpt
//     trace, Δtr → 0 at every qpt and the result must match the standard
//     (non-B-bar) result.
// -----------------------------------------------------------------------------
void ICExaNLFIntegrator::AddMultGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("icenlfi_amGPA");
    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;
    const int DIM3 = 3;
    const int DIM4 = 4;
    const int DIM6 = 6;

    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};
    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM6> perm6{{5, 4, 3, 2, 1, 0}};

    // Input / output E-vectors
    RAJA::Layout<DIM3> layout_field = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> X(x.Read(), layout_field);
    RAJA::View<double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Y(y.ReadWrite(), layout_field);

    // Reference shape function derivatives Gt(node, dim, qpt)
    RAJA::Layout<DIM3> layout_grads = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Gt(grad.Read(), layout_grads);

    // Element-averaged derivatives N̄(node, dim, elem)
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Nbar(elem_deriv_shapes.Read(),
                                                                           layout_field);

    // Mesh Jacobians J(dim, dim, qpt, elem)
    RAJA::Layout<DIM4> layout_jac = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}}, perm4);
    // Use the reordered `jacobian` (filled in AssemblePA): geom->J itself is stored
    // quadrature-point-fastest, (nqpts, dim, dim, nelems), not in this layout.
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J_data(jacobian.Read(),
                                                                             layout_jac);

    // Quadrature function holding the 6x6 material tangent (used for its integration rule)
    auto tangent_qf = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    RAJA::Layout<DIM6> layout_C = RAJA::make_permuted_layout({{dim, dim, dim, dim, nqpts, nelems}},
                                                             perm6);
    // 3x3x3x3 tangent built from the 6x6 "tangent_stiffness" QF in AssembleGradPA
    RAJA::View<const double, RAJA::Layout<DIM6, RAJA::Index_type, 0>> C(pa_mat.Read(), layout_C);

    // Integration weights from the tangent stiffness QF integration rule
    const mfem::IntegrationRule& ir = tangent_qf->GetSpaceShared()->GetIntRule(0);
    auto W = ir.GetWeights().Read();

    const int nqpts_ = nqpts;
    const int dim_ = dim;
    const int nnodes_ = nnodes;

    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int e) {
        // Step 1: Hoist tr_bar outside the qpt loop (element-constant)
        double tr_bar = 0.0;
        for (int a = 0; a < nnodes_; a++) {
            for (int k = 0; k < dim_; k++) {
                tr_bar += Nbar(a, k, e) * X(a, k, e);
            }
        }

        for (int q = 0; q < nqpts_; q++) {
            // Step 2: Compute adjugate and Jacobian determinant
            // J_data(r, c) = J_rc = dx_r / dxi_c
            const double J11 = J_data(0, 0, q, e), J12 = J_data(0, 1, q, e),
                         J13 = J_data(0, 2, q, e);
            const double J21 = J_data(1, 0, q, e), J22 = J_data(1, 1, q, e),
                         J23 = J_data(1, 2, q, e);
            const double J31 = J_data(2, 0, q, e), J32 = J_data(2, 1, q, e),
                         J33 = J_data(2, 2, q, e);

            double adj[9];
            adj[0] = (J22 * J33) - (J23 * J32); // 0,0
            adj[1] = (J23 * J31) - (J21 * J33); // 0,1
            adj[2] = (J21 * J32) - (J22 * J31); // 0,2
            adj[3] = (J13 * J32) - (J12 * J33); // 1,0
            adj[4] = (J11 * J33) - (J13 * J31); // 1,1
            adj[5] = (J12 * J31) - (J11 * J32); // 1,2
            adj[6] = (J12 * J23) - (J13 * J22); // 2,0
            adj[7] = (J13 * J21) - (J11 * J23); // 2,1
            adj[8] = (J11 * J22) - (J12 * J21); // 2,2

            const double detJ = J11 * adj[0] + J21 * adj[3] + J31 * adj[6];
            const double idetJ = 1.0 / detJ;
            const double w_detJ = W[q] * detJ;

            // Step 3: Physical velocity gradient L(i,j) = sum_a dN(a,j) * V(a,i)
            // We compute dN(a, :) on-the-fly from Gt and adj.
            double L[3][3] = {{0.0}};
            for (int a = 0; a < nnodes_; a++) {
                double dNa[3];
                for (int j = 0; j < dim_; j++) {
                    dNa[j] = idetJ * (Gt(a, 0, q) * adj[j * 3 + 0] + Gt(a, 1, q) * adj[j * 3 + 1] +
                                      Gt(a, 2, q) * adj[j * 3 + 2]);
                }
                for (int i = 0; i < dim_; i++) {
                    for (int j = 0; j < dim_; j++) {
                        L[i][j] += dNa[j] * X(a, i, e);
                    }
                }
            }

            // Step 4: B-bar trace correction
            const double tr_std = L[0][0] + L[1][1] + L[2][2];
            const double dtr = (tr_bar - tr_std) / 3.0;

            double Lbar[3][3];
            for (int i = 0; i < dim_; i++) {
                for (int j = 0; j < dim_; j++) {
                    Lbar[i][j] = L[i][j];
                }
            }
            Lbar[0][0] += dtr;
            Lbar[1][1] += dtr;
            Lbar[2][2] += dtr;

            // Step 5: Apply material tangent — forward contraction
            //   σ'(j, k) = sum_{l,m} C(j, k, l, m) * L̄(l, m)
            double sigma[3][3] = {{0.0}};
            for (int j = 0; j < dim_; j++) {
                for (int k = 0; k < dim_; k++) {
                    for (int l = 0; l < dim_; l++) {
                        for (int m = 0; m < dim_; m++) {
                            sigma[j][k] += C(j, k, l, m, q, e) * Lbar[l][m];
                        }
                    }
                }
            }

            // Step 6: Pressure (volumetric) part of σ'
            const double p = (sigma[0][0] + sigma[1][1] + sigma[2][2]) / 3.0;

            // Step 7: Accumulate forces with B-bar test side
            //   Y(a, k) += [sum_j dN(a,j) σ'(j,k) + (N̄(a,k) - dN(a,k)) p] * w * detJ
            for (int a = 0; a < nnodes_; a++) {
                double dNa[3];
                for (int j = 0; j < dim_; j++) {
                    dNa[j] = idetJ * (Gt(a, 0, q) * adj[j * 3 + 0] + Gt(a, 1, q) * adj[j * 3 + 1] +
                                      Gt(a, 2, q) * adj[j * 3 + 2]);
                }
                for (int k = 0; k < dim_; k++) {
                    double f_std = 0.0;
                    for (int j = 0; j < dim_; j++) {
                        f_std += dNa[j] * sigma[j][k];
                    }
                    double f_bbar = (Nbar(a, k, e) - dNa[k]) * p;
                    Y(a, k, e) += (f_std + f_bbar) * w_detJ;
                }
            }
        } // End of qpts
    }); // End of nelems
}

// -----------------------------------------------------------------------------
// ICExaNLFIntegrator::AddMultTransposeGradPA
//
// Native transposed B-bar tangent stiffness PA action: y += K̄^T * x.
//
// This is structurally IDENTICAL to AddMultGradPA except for one line: the
// material tangent contraction uses C(l,m,j,k) instead of C(j,k,l,m). The
// B-bar geometry (N̄, dN, trace correction, pressure redirection) is the
// same on both sides of K̄ = B̄^T C B̄ because:
//   (B̄^T C B̄)^T = B̄^T C^T B̄
// — only the middle factor C transposes; the outer B̄^T and B̄ remain in
// place.
//
// For symmetric C, this kernel produces results identical to AddMultGradPA
// (a useful verification check). For non-symmetric C (crystal plasticity
// with non-associated flow or non-symmetric Schmid coupling) it produces
// genuinely different results, as required for correct trust-region
// Cauchy point computation.
// -----------------------------------------------------------------------------
void ICExaNLFIntegrator::AddMultTransposeGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("icenlfi_amTGPA");
    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;
    const int DIM3 = 3;
    const int DIM4 = 4;
    const int DIM6 = 6;

    std::array<RAJA::idx_t, DIM3> perm3{{2, 1, 0}};
    std::array<RAJA::idx_t, DIM4> perm4{{3, 2, 1, 0}};
    std::array<RAJA::idx_t, DIM6> perm6{{5, 4, 3, 2, 1, 0}};

    RAJA::Layout<DIM3> layout_field = RAJA::make_permuted_layout({{nnodes, dim, nelems}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> X(x.Read(), layout_field);
    RAJA::View<double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Y(y.ReadWrite(), layout_field);

    RAJA::Layout<DIM3> layout_grads = RAJA::make_permuted_layout({{nnodes, dim, nqpts}}, perm3);
    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Gt(grad.Read(), layout_grads);

    RAJA::View<const double, RAJA::Layout<DIM3, RAJA::Index_type, 0>> Nbar(elem_deriv_shapes.Read(),
                                                                           layout_field);

    RAJA::Layout<DIM4> layout_jac = RAJA::make_permuted_layout({{dim, dim, nqpts, nelems}}, perm4);
    // Use the reordered `jacobian` (filled in AssemblePA): geom->J itself is stored
    // quadrature-point-fastest, (nqpts, dim, dim, nelems), not in this layout.
    RAJA::View<const double, RAJA::Layout<DIM4, RAJA::Index_type, 0>> J_data(jacobian.Read(),
                                                                             layout_jac);

    auto tangent_qf = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    RAJA::Layout<DIM6> layout_C = RAJA::make_permuted_layout({{dim, dim, dim, dim, nqpts, nelems}},
                                                             perm6);
    // 3x3x3x3 tangent built from the 6x6 "tangent_stiffness" QF in AssembleGradPA
    RAJA::View<const double, RAJA::Layout<DIM6, RAJA::Index_type, 0>> C(pa_mat.Read(), layout_C);

    const mfem::IntegrationRule& ir = tangent_qf->GetSpaceShared()->GetIntRule(0);
    auto W = ir.GetWeights().Read();

    const int nqpts_ = nqpts;
    const int dim_ = dim;
    const int nnodes_ = nnodes;

    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int e) {
        // Step 1: Hoist tr_bar (element-constant)
        double tr_bar = 0.0;
        for (int a = 0; a < nnodes_; a++) {
            for (int k = 0; k < dim_; k++) {
                tr_bar += Nbar(a, k, e) * X(a, k, e);
            }
        }

        for (int q = 0; q < nqpts_; q++) {
            // Step 2: Adjugate and Jacobian determinant
            // J_data(r, c) = J_rc = dx_r / dxi_c
            const double J11 = J_data(0, 0, q, e), J12 = J_data(0, 1, q, e),
                         J13 = J_data(0, 2, q, e);
            const double J21 = J_data(1, 0, q, e), J22 = J_data(1, 1, q, e),
                         J23 = J_data(1, 2, q, e);
            const double J31 = J_data(2, 0, q, e), J32 = J_data(2, 1, q, e),
                         J33 = J_data(2, 2, q, e);

            double adj[9];
            adj[0] = (J22 * J33) - (J23 * J32);
            adj[1] = (J23 * J31) - (J21 * J33);
            adj[2] = (J21 * J32) - (J22 * J31);
            adj[3] = (J13 * J32) - (J12 * J33);
            adj[4] = (J11 * J33) - (J13 * J31);
            adj[5] = (J12 * J31) - (J11 * J32);
            adj[6] = (J12 * J23) - (J13 * J22);
            adj[7] = (J13 * J21) - (J11 * J23);
            adj[8] = (J11 * J22) - (J12 * J21);

            const double detJ = J11 * adj[0] + J21 * adj[3] + J31 * adj[6];
            const double idetJ = 1.0 / detJ;
            const double w_detJ = W[q] * detJ;

            // Step 3: Physical velocity gradient
            double L[3][3] = {{0.0}};
            for (int a = 0; a < nnodes_; a++) {
                double dNa[3];
                for (int j = 0; j < dim_; j++) {
                    dNa[j] = idetJ * (Gt(a, 0, q) * adj[j * 3 + 0] + Gt(a, 1, q) * adj[j * 3 + 1] +
                                      Gt(a, 2, q) * adj[j * 3 + 2]);
                }
                for (int i = 0; i < dim_; i++) {
                    for (int j = 0; j < dim_; j++) {
                        L[i][j] += dNa[j] * X(a, i, e);
                    }
                }
            }

            // Step 4: B-bar trace correction
            const double tr_std = L[0][0] + L[1][1] + L[2][2];
            const double dtr = (tr_bar - tr_std) / 3.0;

            double Lbar[3][3];
            for (int i = 0; i < dim_; i++) {
                for (int j = 0; j < dim_; j++) {
                    Lbar[i][j] = L[i][j];
                }
            }
            Lbar[0][0] += dtr;
            Lbar[1][1] += dtr;
            Lbar[2][2] += dtr;

            // Step 5: TRANSPOSED material tangent contraction
            //   σ'(j, k) = sum_{l,m} C(l, m, j, k) * L̄(l, m)
            // (Compare to forward: C(j, k, l, m) * L̄(l, m))
            double sigma[3][3] = {{0.0}};
            for (int j = 0; j < dim_; j++) {
                for (int k = 0; k < dim_; k++) {
                    for (int l = 0; l < dim_; l++) {
                        for (int m = 0; m < dim_; m++) {
                            sigma[j][k] += C(l, m, j, k, q, e) * Lbar[l][m];
                        }
                    }
                }
            }

            // Step 6: Pressure
            const double p = (sigma[0][0] + sigma[1][1] + sigma[2][2]) / 3.0;

            // Step 7: Accumulate with B-bar test side (same as forward kernel)
            for (int a = 0; a < nnodes_; a++) {
                double dNa[3];
                for (int j = 0; j < dim_; j++) {
                    dNa[j] = idetJ * (Gt(a, 0, q) * adj[j * 3 + 0] + Gt(a, 1, q) * adj[j * 3 + 1] +
                                      Gt(a, 2, q) * adj[j * 3 + 2]);
                }
                for (int k = 0; k < dim_; k++) {
                    double f_std = 0.0;
                    for (int j = 0; j < dim_; j++) {
                        f_std += dNa[j] * sigma[j][k];
                    }
                    double f_bbar = (Nbar(a, k, e) - dNa[k]) * p;
                    Y(a, k, e) += (f_std + f_bbar) * w_detJ;
                }
            }
        } // End of qpts
    }); // End of nelems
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
