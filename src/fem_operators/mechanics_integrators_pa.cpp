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
    // One thread per (element, point): D(m, k) = w_q sum_j adj(J)(m, j) sigma(j, k), the
    // reference stress whose contraction with the reference shape derivatives AddMultPA adds to
    // the residual
    mfem::forall(nelems * nqpts_, [=] MFEM_HOST_DEVICE(int i_point) {
        const int j_qpts = i_point % nqpts_;
        const int i_elems = i_point / nqpts_;
        double adj[dim_ * dim_];
        // adj is in row major memory order; this view (the RAJA default layout, last index
        // fastest) reads it as A(m, k) = adj(J)(m, k)
        RAJA::View<const double, RAJA::Layout<DIM2>> A(&adj[0], dim_, dim_);
        exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);
        // sigma in Voigt order (xx, yy, zz, yz, xz, xy) as a full symmetric 3x3
        const double sigma[3][3] = {
            {S(0, j_qpts, i_elems), S(5, j_qpts, i_elems), S(4, j_qpts, i_elems)},
            {S(5, j_qpts, i_elems), S(1, j_qpts, i_elems), S(3, j_qpts, i_elems)},
            {S(4, j_qpts, i_elems), S(3, j_qpts, i_elems), S(2, j_qpts, i_elems)}};
        for (int k = 0; k < dim_; k++) {
            for (int m = 0; m < dim_; m++) {
                D(m, k, j_qpts, i_elems) = W[j_qpts] *
                                           (sigma[k][0] * A(m, 0) + sigma[k][1] * A(m, 1) +
                                            sigma[k][2] * A(m, 2));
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
    // One thread per (element, node): Y_{ik} += sum_q sum_j Gt_{ij}(q) D_{jk}(q), summed in
    // registers and added to the output once
    mfem::forall(nelems * nnodes_, [=] MFEM_HOST_DEVICE(int i_node) {
        const int i = i_node % nnodes_;
        const int i_elems = i_node / nnodes_;
        double sum[3] = {0.0, 0.0, 0.0};
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            for (int j = 0; j < dim_; j++) {
                const double gt = Gt(i, j, j_qpts);
                for (int k = 0; k < dim_; k++) {
                    sum[k] += gt * D(j, k, j_qpts, i_elems);
                }
            }
        }
        for (int k = 0; k < dim_; k++) {
            Y(i, k, i_elems) += sum[k];
        }
    });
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
    const auto DS = exaconstit::kernel::ColumnMajorView(dshape, nnodes, 3, nqpts);
    const auto J = exaconstit::kernel::ColumnMajorView(jacobian, 9, nqpts, nelems);
    const auto T = exaconstit::kernel::ColumnMajorView(tangent, 36, nqpts, nelems);
    const auto W = exaconstit::kernel::ColumnMajorView(weights, nqpts);
    const auto X = exaconstit::kernel::ColumnMajorView(x, nnodes, 3, nelems);
    const auto NB = exaconstit::kernel::ColumnMajorView(nbar, nnodes, 3, nelems);
    auto Y = exaconstit::kernel::ColumnMajorView(y, nnodes, 3, nelems);
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        const double* x_e = &X(0, 0, i_elems);
        double* y_e = &Y(0, 0, i_elems);
        const double* nbar_e = nbar ? &NB(0, 0, i_elems) : nullptr;
        const double tr_bar = nbar_e ? exaconstit::kernel::BBarTrace(nnodes, nbar_e, x_e) : 0.0;
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const double* dshape_q = &DS(0, 0, j_qpts);

            double adj[9];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, j_qpts, i_elems), adj);

            double grad_ref[3][3], vgrad[3][3], stress[3][3], stress_ref[3][3];
            exaconstit::kernel::ReferenceGradient(nnodes, dshape_q, x_e, grad_ref);
            exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
            if (nbar_e) {
                // vgrad is det(J) L, so the average trace is scaled the same way
                exaconstit::kernel::BBarCorrectVelocityGradient(detJ * tr_bar, &vgrad[0][0]);
            }
            exaconstit::kernel::VoigtTangentAction(
                &T(0, j_qpts, i_elems), vgrad, W(j_qpts) / detJ, transpose, stress);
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
// ApplyTangentPABatchedKernel
//
// y += K x (or K^T x), the action of ApplyTangentPA for elements without tensor structure
// (simplices), NBE elements per thread block and one thread per (element, quadrature point):
// - the block loads the reference shape derivatives (the same for every element) and each
//   element's input values into shared memory;
// - each point's thread runs the quadrature point steps of ApplyTangentPA and writes its
//   reference stress (and with B-bar its det(J) p) to shared memory;
// - each element's threads then sum the points' contributions per node a (one node per
//   thread, all three components) and add them to y once, instead of once per point.
// MFEM_FOREACH_THREAD, MFEM_SHARED and MFEM_SYNC_THREAD as in ApplyTangentPAHexKernel
// (mechanics_integrators_tensor.cpp); on the host the kernel runs as plain loops over one
// element at a time; the per-node sums use exaconstit::kernel::ThreadSlots (all nodes of the
// element on the host, the node index last, so that the host loops vectorize across nodes).
// The steps at each point are those of ApplyTangentPA; the sums over the points (each output
// entry in point order) and the B-bar pressure term (summed over the points, then multiplied
// by Nbar) are grouped differently, so the result agrees with ApplyTangentPA to rounding.
//
// NNODES, NQPTS: element nodes and points; TRANSPOSE: apply K^T (C^T at each point) instead of
// K; layouts as in ApplyTangentPA.
// -----------------------------------------------------------------------------
template <int NNODES, int NQPTS, int NBE, bool BBAR, bool TRANSPOSE>
void ApplyTangentPABatchedKernel(const int nelems,
                                 const double* dshape,
                                 const double* jacobian,
                                 const double* tangent,
                                 const double* weights,
                                 const double* nbar,
                                 const exaconstit::kernel::ElementIO io) {
    static_assert(NNODES <= NQPTS, "the output sums take one node per thread of an element");
    constexpr int NDOFS = 3 * NNODES;
    const auto DS = exaconstit::kernel::ColumnMajorView(dshape, NNODES, 3, NQPTS);
    const auto J = exaconstit::kernel::ColumnMajorView(jacobian, 9, NQPTS, nelems);
    const auto T = exaconstit::kernel::ColumnMajorView(tangent, 36, NQPTS, nelems);
    const auto W = exaconstit::kernel::ColumnMajorView(weights, NQPTS);
    const auto NB = exaconstit::kernel::ColumnMajorView(nbar, NNODES, 3, nelems);
    mfem::forall_2D_batch(nelems, NQPTS, 1, NBE, [=] MFEM_HOST_DEVICE(int i_elems) {
        // Element slot of the block
        const int tz = MFEM_THREAD_ID(z);
        // NB is captured here, outside the if constexpr blocks that use it (nvcc does not allow
        // an extended lambda to capture a variable there first)
        (void)NB;
        MFEM_SHARED double dshape_s[NQPTS][3][NNODES];
        MFEM_SHARED double x_s[NBE][3][NNODES];
        MFEM_SHARED double stress_ref_s[NBE][NQPTS][3][3];
        MFEM_SHARED double pressure_s[NBE][BBAR ? NQPTS : 1];
        MFEM_SHARED double tr_bar_s[NBE];
        if (tz == 0) {
            MFEM_FOREACH_THREAD(q, x, NQPTS) {
                for (int k = 0; k < 3; k++) {
                    for (int a = 0; a < NNODES; a++) {
                        dshape_s[q][k][a] = DS(a, k, q);
                    }
                }
            }
        }
        MFEM_FOREACH_THREAD(i, x, NDOFS) {
            x_s[tz][i / NNODES][i % NNODES] = io.Input(i % NNODES, i / NNODES, i_elems);
        }
        MFEM_SYNC_THREAD;
        if constexpr (BBAR) {
            // the element average of the divergence, once per element
            MFEM_FOREACH_THREAD(i, x, 1) {
                tr_bar_s[tz] = exaconstit::kernel::BBarTrace(
                    NNODES, &NB(0, 0, i_elems), &x_s[tz][0][0]);
            }
            MFEM_SYNC_THREAD;
        }

        MFEM_FOREACH_THREAD(q, x, NQPTS) {
            double adj[9];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, q, i_elems), adj);
            double grad_ref[3][3], vgrad[3][3], stress[3][3];
            exaconstit::kernel::ReferenceGradient(
                NNODES, &dshape_s[q][0][0], &x_s[tz][0][0], grad_ref);
            exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
            if constexpr (BBAR) {
                // vgrad is det(J) L, so the average trace is scaled the same way
                exaconstit::kernel::BBarCorrectVelocityGradient(detJ * tr_bar_s[tz], &vgrad[0][0]);
            }
            exaconstit::kernel::VoigtTangentAction<TRANSPOSE>(
                &T(0, q, i_elems), vgrad, W(q) / detJ, stress);
            if constexpr (BBAR) {
                pressure_s[tz][q] = detJ * exaconstit::kernel::DeviatoricStress(stress);
            }
            exaconstit::kernel::ReferenceStress(adj, stress, stress_ref_s[tz][q]);
        }
        MFEM_SYNC_THREAD;

        // y_e(a, c) += sum_q sum_k dN_a/dxi_k stress_ref_q(k, c), and with B-bar
        // sum_q det(J) p_q Nbar(a, c) (stress = w C : Lbar, so p already holds w). One node per
        // thread with its three components in registers; on the host the node loop is the
        // innermost one, so the sums over the points vectorize across the nodes
        constexpr int NS = exaconstit::kernel::ThreadSlots<NNODES>();
        double y_sum[3][NS];
        MFEM_FOREACH_THREAD(a, x, NNODES) {
            const int s = NS == 1 ? 0 : a;
            for (int c = 0; c < 3; c++) {
                y_sum[c][s] = 0.0;
            }
        }
        for (int q = 0; q < NQPTS; q++) {
            for (int k = 0; k < 3; k++) {
                const double* stress_ref_k = stress_ref_s[tz][q][k];
                MFEM_FOREACH_THREAD(a, x, NNODES) {
                    const int s = NS == 1 ? 0 : a;
                    const double dshape_a = dshape_s[q][k][a];
                    for (int c = 0; c < 3; c++) {
                        y_sum[c][s] += dshape_a * stress_ref_k[c];
                    }
                }
            }
        }
        double pressure = 0.0;
        if constexpr (BBAR) {
            for (int q = 0; q < NQPTS; q++) {
                pressure += pressure_s[tz][q];
            }
        }
        MFEM_FOREACH_THREAD(a, x, NNODES) {
            const int s = NS == 1 ? 0 : a;
            for (int c = 0; c < 3; c++) {
                double sum = y_sum[c][s];
                if constexpr (BBAR) {
                    sum += pressure * NB(a, c, i_elems);
                }
                io.Output(a, c, i_elems, sum);
            }
        }
    });
}

// ApplyTangentPABatchedKernel for the simplices of ExaConstit's rules (2p + 1): linear
// tetrahedra (4 nodes, 8 points) and quadratic ones (10 nodes, 14 points). The number of
// elements per block keeps the block near 128 threads. Returns false for other elements.
bool ApplyTangentPABatched(const int nqpts,
                           const int nelems,
                           const int nnodes,
                           const double* dshape,
                           const double* jacobian,
                           const double* tangent,
                           const double* weights,
                           const double* nbar,
                           const bool transpose,
                           const exaconstit::kernel::ElementIO& io) {
    // B-bar and the transpose are template parameters, so that the kernels have no such
    // branches in their loops (on the host those keep the compiler from vectorizing them)
    const auto run = [&](auto kernel) {
        kernel(nelems, dshape, jacobian, tangent, weights, nbar, io);
        return true;
    };
    if (nnodes == 4 && nqpts == 8) {
        if (nbar && transpose) {
            return run(ApplyTangentPABatchedKernel<4, 8, 16, true, true>);
        } else if (nbar) {
            return run(ApplyTangentPABatchedKernel<4, 8, 16, true, false>);
        } else if (transpose) {
            return run(ApplyTangentPABatchedKernel<4, 8, 16, false, true>);
        }
        return run(ApplyTangentPABatchedKernel<4, 8, 16, false, false>);
    }
    if (nnodes == 10 && nqpts == 14) {
        if (nbar && transpose) {
            return run(ApplyTangentPABatchedKernel<10, 14, 8, true, true>);
        } else if (nbar) {
            return run(ApplyTangentPABatchedKernel<10, 14, 8, true, false>);
        } else if (transpose) {
            return run(ApplyTangentPABatchedKernel<10, 14, 8, false, true>);
        }
        return run(ApplyTangentPABatchedKernel<10, 14, 8, false, false>);
    }
    return false;
}

// -----------------------------------------------------------------------------
// ApplyTangentElements
//
// The element kernels with their own input/output (ElementIO): the sum factorization kernel
// ApplyTangentPAHex (mechanics_integrators_tensor.cpp) for hexahedra of order 1 and 2 and
// ApplyTangentPABatched for tetrahedra of order 1 and 2. Returns false for other elements.
// el is the typical element of the space, ir the rule of the tangent quadrature function.
// -----------------------------------------------------------------------------
bool ApplyTangentElements(const mfem::FiniteElement& el,
                          const mfem::IntegrationRule& ir,
                          const int nelems,
                          const int nnodes,
                          const double* dshape,
                          const double* jacobian,
                          const double* tangent,
                          const double* nbar,
                          const bool transpose,
                          const exaconstit::kernel::ElementIO& io) {
    if (exaconstit::kernel::ApplyTangentPAHex(
            el, ir, nelems, jacobian, tangent, nbar, transpose, io)) {
        return true;
    }
    return el.GetGeomType() == mfem::Geometry::TETRAHEDRON &&
           ApplyTangentPABatched(ir.GetNPoints(),
                                 nelems,
                                 nnodes,
                                 dshape,
                                 jacobian,
                                 tangent,
                                 ir.GetWeights().Read(),
                                 nbar,
                                 transpose,
                                 io);
}

// ElementIO with all views set (unused ones on null data); mode as given
exaconstit::kernel::ElementIO MakeElementIO(const exaconstit::kernel::ElementIO::Mode mode,
                                            const int nnodes,
                                            const int nelems,
                                            const int ndofs,
                                            const bool byvdim,
                                            const int* gather_map,
                                            const double* x_e,
                                            double* y_e,
                                            const double* x_l,
                                            double* y_l) {
    using exaconstit::kernel::ColumnMajorView;
    const int rows = byvdim ? 3 : ndofs;
    const int cols = byvdim ? ndofs : 3;
    return exaconstit::kernel::ElementIO{mode,
                                         ColumnMajorView(x_e, nnodes, 3, nelems),
                                         ColumnMajorView(y_e, nnodes, 3, nelems),
                                         ColumnMajorView(x_l, rows, cols),
                                         ColumnMajorView(y_l, rows, cols),
                                         ColumnMajorView(gather_map, nnodes, nelems),
                                         byvdim};
}

// -----------------------------------------------------------------------------
// ApplyTangent
//
// y += K x (or K^T x) on E-vectors, with or without B-bar (nbar as in ApplyTangentPA): the
// kernels of ApplyTangentElements, ApplyTangentPA for other elements.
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
    const auto io = MakeElementIO(exaconstit::kernel::ElementIO::Mode::EVECTOR,
                                  nnodes,
                                  nelems,
                                  0,
                                  false,
                                  nullptr,
                                  x,
                                  y,
                                  nullptr,
                                  nullptr);
    if (ApplyTangentElements(
            el, ir, nelems, nnodes, dshape, jacobian, tangent, nbar, transpose, io)) {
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

// -----------------------------------------------------------------------------
// ApplyTangentRestricted
//
// y = R^T K R x (or with K^T) on L-vectors through the element restriction er, on the host:
// the kernels gather their input through the restriction's gather map and, one element after
// the other, add their output straight into y in element order, so every entry of y gets the
// same sum as from ElementRestriction::MultTranspose; the E-vector gather, the zeroing of the
// output E-vector and the scatter of the PA path are not needed. Returns false, without doing
// anything, for elements without such a kernel (see ApplyTangentElements) and with GPU and
// OpenMP backends, where the elements do not run in order: there the gather inside the
// kernels costs more than MFEM's separate gather, so MFEM's E-vector path is used.
// -----------------------------------------------------------------------------
bool ApplyTangentRestricted(const mfem::FiniteElement& el,
                            const mfem::IntegrationRule& ir,
                            const mfem::ElementRestriction& er,
                            const int nelems,
                            const int nnodes,
                            const int ndofs,
                            const bool byvdim,
                            const double* dshape,
                            const double* jacobian,
                            const double* tangent,
                            const double* nbar,
                            const bool transpose,
                            const mfem::Vector& x,
                            mfem::Vector& y) {
    const bool supported = exaconstit::kernel::ApplyTangentPAHexSupports(el, ir) ||
                           (el.GetGeomType() == mfem::Geometry::TETRAHEDRON &&
                            ((nnodes == 4 && ir.GetNPoints() == 8) ||
                             (nnodes == 10 && ir.GetNPoints() == 14)));
    if (!supported || mfem::Device::Allows(mfem::Backend::DEVICE_MASK | mfem::Backend::OMP_MASK)) {
        return false;
    }
    y.UseDevice(true);
    y = 0.0;
    const auto io = MakeElementIO(exaconstit::kernel::ElementIO::Mode::GATHER_SCATTER,
                                  nnodes,
                                  nelems,
                                  ndofs,
                                  byvdim,
                                  er.GatherMap().Read(),
                                  nullptr,
                                  nullptr,
                                  x.Read(),
                                  y.ReadWrite());
    MFEM_VERIFY(ApplyTangentElements(
                    el, ir, nelems, nnodes, dshape, jacobian, tangent, nbar, transpose, io),
                "no restricted kernel for this element");
    return true;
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

// y = R^T K R x (or K^T) through the element restriction, see ApplyTangentRestricted; shared by
// the B-bar integrator through BBarShapeGradients.
bool ExaNLFIntegrator::MultGradPARestricted(const mfem::ElementRestriction& er,
                                            const mfem::Vector& x,
                                            mfem::Vector& /* ye */,
                                            mfem::Vector& y,
                                            bool transpose) const {
    CALI_CXX_MARK_SCOPE("enlfi_mgPAR");
    // host backends only, see ApplyTangentRestricted
    if (mfem::Device::Allows(mfem::Backend::DEVICE_MASK | mfem::Backend::OMP_MASK)) {
        return false;
    }
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    MFEM_ASSERT(m_typical_fe != nullptr && ir.GetNPoints() == nqpts,
                "AssembleGradPA must come first");
    return ApplyTangentRestricted(*m_typical_fe,
                                  ir,
                                  er,
                                  nelems,
                                  nnodes,
                                  m_ndofs,
                                  m_byvdim,
                                  grad.Read(),
                                  jacobian.Read(),
                                  tangent->Read(),
                                  BBarShapeGradients(),
                                  transpose,
                                  x,
                                  y);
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
// The node blocks K_e(a, a) (3x3) of K_e = sum_q w_q det(J_q) B^T C B of every element (B̄ in
// place of B when nbar is given, as in ApplyTangentPA): one thread per element node a, with the
// same TestNodeTangent / AddTangentBlock steps as AssembleTangentEAChunks
// (mechanics_integrators_ea.cpp). The block is added to nshifts E-vectors stored one after the
// other, as shifted diagonals: out(a, c, e, s) += K_e(a, a)(c, (c + s) mod 3). With nshifts = 1
// that is the diagonal of K_e; with 3 it is the whole block (for the block Jacobi
// preconditioner). Layouts: see mechanics_integrators_kernels.hpp.
// -----------------------------------------------------------------------------
void AssembleTangentDiagonal(const int nqpts,
                             const int nelems,
                             const int nnodes,
                             const double* dshape,
                             const double* jacobian,
                             const double* tangent,
                             const double* weights,
                             const double* nbar,
                             const int nshifts,
                             double* out) {
    const auto DS = exaconstit::kernel::ColumnMajorView(dshape, nnodes, 3, nqpts);
    const auto J = exaconstit::kernel::ColumnMajorView(jacobian, 9, nqpts, nelems);
    const auto T = exaconstit::kernel::ColumnMajorView(tangent, 36, nqpts, nelems);
    const auto W = exaconstit::kernel::ColumnMajorView(weights, nqpts);
    const auto NB = exaconstit::kernel::ColumnMajorView(nbar, nnodes, 3, nelems);
    auto OUT = exaconstit::kernel::ColumnMajorView(out, nnodes, 3, nelems, nshifts);
    mfem::forall(nelems * nnodes, [=] MFEM_HOST_DEVICE(int idx) {
        const int a = idx % nnodes;
        const int i_elems = idx / nnodes;
        const double* nbar_e = nbar ? &NB(0, 0, i_elems) : nullptr;
        double block[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const double* dshape_q = &DS(0, 0, j_qpts);
            double adj[9];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, j_qpts, i_elems), adj);
            double grad_a[3], shift_a[3];
            exaconstit::kernel::ScaledShapeGradient(nnodes, a, dshape_q, adj, grad_a);
            exaconstit::kernel::BBarShift(nnodes, a, nbar_e, detJ, grad_a, shift_a);
            double node_tangent[3][6];
            exaconstit::kernel::TestNodeTangent(
                &T(0, j_qpts, i_elems), grad_a, shift_a, W(j_qpts) / detJ, node_tangent);
            exaconstit::kernel::AddTangentBlock(node_tangent, grad_a, shift_a, block);
        }
        for (int s = 0; s < nshifts; s++) {
            for (int c = 0; c < 3; c++) {
                OUT(a, c, i_elems, s) += block[c][(c + s) % 3];
            }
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
                            1,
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

// The 3x3 node blocks of every element's tangent stiffness as three shifted diagonals (see
// AssembleTangentDiagonal), for the block Jacobi preconditioner; shared by the B-bar integrator
// through BBarShapeGradients.
void ExaNLFIntegrator::AssembleGradNodeBlocks(mfem::Vector& blocks) const {
    CALI_CXX_MARK_SCOPE("enlfi_AssembleGradNodeBlocks");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    MFEM_ASSERT(blocks.Size() == 3 * 3 * nnodes * nelems, "blocks: three E-vectors");
    AssembleTangentDiagonal(nqpts,
                            nelems,
                            nnodes,
                            grad.Read(),
                            jacobian.Read(),
                            tangent->Read(),
                            ir.GetWeights().Read(),
                            BBarShapeGradients(),
                            3,
                            blocks.ReadWrite());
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
                            1,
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

    // One thread per (element, node): the node's three residual entries are summed over the
    // points in registers and added to the output once
    mfem::forall(nelems * nnodes_, [=] MFEM_HOST_DEVICE(int i_node) {
        const int knds = i_node % nnodes_;
        const int i_elems = i_node / nnodes_;
        double adj[dim_ * dim_];
        RAJA::View<const double, RAJA::Layout<DIM2, RAJA::Index_type, 0>> A(&adj[0], layout_adj);
        double y_sum[3] = {0.0, 0.0, 0.0};
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            // adj(J) and det(J) at this quadrature point
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);
            const double idetJ = 1.0 / detJ;
            const double c_detJ = detJ * W[j_qpts];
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

            y_sum[0] += c_detJ * (b4 * S(1, j_qpts, i_elems) + b4 * S(2, j_qpts, i_elems) +
                                  b5 * S(0, j_qpts, i_elems) + by * S(5, j_qpts, i_elems) +
                                  bz * S(4, j_qpts, i_elems));

            y_sum[1] += c_detJ * (b6 * S(0, j_qpts, i_elems) + b6 * S(2, j_qpts, i_elems) +
                                  b7 * S(1, j_qpts, i_elems) + bx * S(5, j_qpts, i_elems) +
                                  bz * S(3, j_qpts, i_elems));

            y_sum[2] += c_detJ * (b8 * S(0, j_qpts, i_elems) + b8 * S(1, j_qpts, i_elems) +
                                  b9 * S(2, j_qpts, i_elems) + bx * S(4, j_qpts, i_elems) +
                                  by * S(3, j_qpts, i_elems));
        }
        for (int k = 0; k < dim_; k++) {
            Y(knds, k, i_elems) += y_sum[k];
        }
    });
}
