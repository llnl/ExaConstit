/**
 * @file mechanics_integrators_pa.cpp
 * @brief ExaNLFIntegrator and ICExaNLFIntegrator: partial assembly (PA) of the residual, the
 * tangent stiffness action (and its transpose), its diagonal and its node blocks
 *
 * @details Which kernel applies the tangent stiffness:
 * - AddMultGradPA() and AddMultTransposeGradPA() (E-vectors) call ApplyTangent;
 * - MultGradPARestricted() (L-vectors, host backends) calls ApplyTangentRestricted;
 * - both run ApplyTangentElements, which picks the sum factorization kernel ApplyTangentPAHex
 *   (mechanics_integrators_tensor.cpp) for hexahedra of order 1 and 2 or the batched kernel
 *   ApplyTangentPABatched for tetrahedra of order 1 and 2;
 * - ApplyTangent falls back to the general kernel ApplyTangentPA for all other elements.
 * All of them do the quadrature point steps of mechanics_integrators_kernels.hpp, which also
 * derives them, and give the same result up to rounding. With the B-bar integrator they get
 * the element-averaged shape gradients (ExaNLFIntegrator::BBarShapeGradients()) and add the
 * B-bar terms.
 */

#include "fem_operators/mechanics_integrators.hpp"
#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "fem_operators/mechanics_integrators_tensor.hpp"
#include "utilities/mechanics_kernels.hpp"
#include "utilities/mechanics_log.hpp"
#include "utilities/unified_logger.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

#include "RAJA/RAJA.hpp"

using exaconstit::kernel::ColumnMajorView;

/**
 * The residual of an element is
 *   f_e(a, k) = sum_q w_q det(J_q) sum_j dN_a/dx_j sigma(j, k)
 *             = sum_q sum_m dN_a/dxi_m D(m, k, q),   D(m, k, q) = w_q sum_j adj(J)(m, j) sigma(j,
 * k), using dN_a/dx_j = (1 / det(J)) sum_m dN_a/dxi_m adj(J)(m, j). This method computes D (the
 * dmat member) from the Cauchy stress at the end of the step; AddMultPA() contracts it with
 * the reference shape derivatives.
 */
void ExaNLFIntegrator::AssemblePA(const mfem::FiniteElementSpace& fes) {
    CALI_CXX_MARK_SCOPE("enlfi_assemblePA");
    // The residual is assembled at the start of every Newton iteration, so the Jacobians are
    // copied from the (possibly moved) mesh every time
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, true);
    const auto W = ir->GetWeights().Read();

    auto stress_end = m_sim_state->GetQuadratureFunction("cauchy_stress_end");

    const int dim = 3;
    if (dmat.Size() != (dim * dim * nqpts * nelems)) {
        dmat.SetSize(dim * dim * nqpts * nelems, mfem::Device::GetMemoryType());
        dmat.UseDevice(true);
    }

    const auto J = ColumnMajorView(jacobian.Read(), dim, dim, nqpts, nelems);
    // Cauchy stress in Voigt order (xx, yy, zz, yz, xz, xy) at each point
    const auto S = ColumnMajorView(stress_end->Read(), 2 * dim, nqpts, nelems);
    auto D = ColumnMajorView(dmat.Write(), dim, dim, nqpts, nelems);

    const int nqpts_ = nqpts;
    // One thread per (element, point)
    mfem::forall(nelems * nqpts_, [=] MFEM_HOST_DEVICE(int i_point) {
        const int j_qpts = i_point % nqpts_;
        const int i_elems = i_point / nqpts_;
        double adj[3][3];
        exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);
        // sigma in Voigt order as a full symmetric 3x3
        const double sigma[3][3] = {
            {S(0, j_qpts, i_elems), S(5, j_qpts, i_elems), S(4, j_qpts, i_elems)},
            {S(5, j_qpts, i_elems), S(1, j_qpts, i_elems), S(3, j_qpts, i_elems)},
            {S(4, j_qpts, i_elems), S(3, j_qpts, i_elems), S(2, j_qpts, i_elems)}};
        for (int k = 0; k < 3; k++) {
            for (int m = 0; m < 3; m++) {
                D(m, k, j_qpts, i_elems) = W[j_qpts] *
                                           (sigma[k][0] * adj[m][0] + sigma[k][1] * adj[m][1] +
                                            sigma[k][2] * adj[m][2]);
            }
        }
    });
}

/**
 * The gradient PA stores nothing of its own: the kernels read the 6x6 tangent from the
 * tangent_stiffness quadrature function and the Jacobians set up by SetupGeometry(), and apply
 * B^T C B one quadrature point at a time.
 */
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

/**
 * The residual f_e(a, k) = sum_q sum_m dN_a/dxi_m D(m, k, q), with D from AssemblePA().
 */
void ExaNLFIntegrator::AddMultPA(const mfem::Vector& /*x*/, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amPAV");
    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    const int dim = 3;
    const auto D = ColumnMajorView(dmat.Read(), dim, dim, nqpts, nelems);
    auto Y = ColumnMajorView(y.ReadWrite(), nnodes, dim, nelems);
    // Reference shape derivatives dN_a/dxi_m
    const auto DS = ColumnMajorView(grad.Read(), nnodes, dim, nqpts);

    const int nqpts_ = nqpts;
    const int nnodes_ = nnodes;
    // One thread per (element, node): the node's three residual entries are summed over the
    // points in registers and added to the output once
    mfem::forall(nelems * nnodes_, [=] MFEM_HOST_DEVICE(int i_node) {
        const int a = i_node % nnodes_;
        const int i_elems = i_node / nnodes_;
        double sum[3] = {0.0, 0.0, 0.0};
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            for (int m = 0; m < 3; m++) {
                const double dshape_am = DS(a, m, j_qpts);
                for (int k = 0; k < 3; k++) {
                    sum[k] += dshape_am * D(m, k, j_qpts, i_elems);
                }
            }
        }
        for (int k = 0; k < 3; k++) {
            Y(a, k, i_elems) += sum[k];
        }
    });
}

namespace {

/**
 * @brief y += K x (or K^T x) for any element: the general kernel.
 *
 * @param nqpts Quadrature points per element
 * @param nelems Number of elements
 * @param nnodes Nodes per element
 * @param dshape Reference shape derivatives (nnodes, 3, nqpts)
 * @param jacobian Jacobians (3, 3, nqpts, nelems)
 * @param tangent 6x6 Voigt tangents (6, 6, nqpts, nelems)
 * @param weights Quadrature weights (nqpts)
 * @param nbar Element-averaged physical shape gradients (nnodes, 3, nelems) of the B-bar
 *        integrator, or nullptr for the standard one
 * @param transpose Apply K^T (C^T at each point) instead of K
 * @param x Input E-vector (nnodes, 3, nelems)
 * @param y Output E-vector, added to
 *
 * @details K_e = sum_q w_q det(J_q) B_q^T C_q B_q for every element, without forming K_e: one
 * element per thread, and at each point the five steps of mechanics_integrators_kernels.hpp.
 * With nbar, B-bar replaces B on both sides (BBarShift in mechanics_integrators_kernels.hpp):
 * - trial side: the trace of the velocity gradient is replaced by the element average
 *   tr_bar = sum_a,k dNbar_a/dx_k x_e(a, k) (BBarCorrectVelocityGradient);
 * - test side: B-bar^T S = B^T dev(S) + Nbar tr(S) / 3, the deviatoric part through the
 *   point's gradients and the volumetric part through the averaged ones.
 * The flags are run-time branches here; the specialized kernels make them template
 * parameters.
 */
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
    const auto DS = ColumnMajorView(dshape, nnodes, 3, nqpts);
    const auto J = ColumnMajorView(jacobian, 9, nqpts, nelems);
    const auto T = ColumnMajorView(tangent, 36, nqpts, nelems);
    const auto W = ColumnMajorView(weights, nqpts);
    const auto X = ColumnMajorView(x, nnodes, 3, nelems);
    const auto NBAR = ColumnMajorView(nbar, nnodes, 3, nelems);
    auto Y = ColumnMajorView(y, nnodes, 3, nelems);
    mfem::forall(nelems, [=] MFEM_HOST_DEVICE(int i_elems) {
        const auto x_e = mfem::Reshape(&X(0, 0, i_elems), nnodes, 3);
        const auto y_e = mfem::Reshape(&Y(0, 0, i_elems), nnodes, 3);
        const double tr_bar = nbar ? exaconstit::kernel::BBarTrace(
                                         nnodes, &NBAR(0, 0, i_elems), &X(0, 0, i_elems))
                                   : 0.0;
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const auto dshape_q = mfem::Reshape(&DS(0, 0, j_qpts), nnodes, 3);
            double adj[3][3];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, j_qpts, i_elems), adj);

            // 1., 2.: the det(J)-scaled velocity gradient
            double grad_ref[3][3], vgrad[3][3], stress[3][3], stress_ref[3][3];
            exaconstit::kernel::ReferenceGradient(nnodes, dshape_q, x_e, grad_ref);
            exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
            if (nbar) {
                // vgrad is det(J) L, so the average trace is scaled the same way
                exaconstit::kernel::BBarCorrectVelocityGradient(detJ * tr_bar, &vgrad[0][0]);
            }
            // 3.: S~ = (w / det(J)) C : vgrad
            exaconstit::kernel::VoigtTangentAction(
                &T(0, j_qpts, i_elems), vgrad, W(j_qpts) / detJ, transpose, stress);
            const double pressure = nbar ? exaconstit::kernel::DeviatoricStress(stress) : 0.0;
            // 4., 5.: back to reference coordinates and contracted with dN/dxi
            exaconstit::kernel::ReferenceStress(adj, stress, stress_ref);
            exaconstit::kernel::AddReferenceGradientTranspose(nnodes, dshape_q, stress_ref, y_e);
            if (nbar) {
                // The volumetric part through the averaged gradients: S~ already holds the
                // factor w / det(J), so the term is det(J) dNbar_a/dx_c p
                for (int c = 0; c < 3; c++) {
                    for (int a = 0; a < nnodes; a++) {
                        y_e(a, c) += detJ * pressure * NBAR(a, c, i_elems);
                    }
                }
            }
        }
    });
}

/**
 * @brief y += K x (or K^T x) for simplices: NBZ elements per thread block.
 *
 * @tparam NNODES Nodes per element
 * @tparam NQPTS Quadrature points per element
 * @tparam NBZ Elements per thread block (the z dimension of the block)
 * @tparam BBAR Add the B-bar terms (nbar is read only then)
 * @tparam TRANSPOSE Apply K^T (C^T at each point) instead of K
 * @param nelems Number of elements
 * @param dshape Reference shape derivatives (NNODES, 3, NQPTS)
 * @param jacobian Jacobians (3, 3, NQPTS, nelems)
 * @param tangent 6x6 Voigt tangents (6, 6, NQPTS, nelems)
 * @param weights Quadrature weights (NQPTS)
 * @param nbar Element-averaged physical shape gradients (NNODES, 3, nelems), with BBAR
 * @param io Where the element input comes from and the output goes (ElementIO)
 *
 * @details The action of ApplyTangentPA for elements without tensor structure, with one thread
 * per (element, quadrature point); the block's elements are its z threads (see the
 * block-batched kernels in mechanics_integrators_kernels.hpp):
 * - the block loads the reference shape derivatives (the same for every element) and each
 *   element's input values into shared memory;
 * - each point's thread runs steps 1 to 4 of ApplyTangentPA and writes its reference stress
 *   (and with B-bar its det(J) p) to shared memory;
 * - each element's threads then do step 5 one node per thread, summing the points'
 *   contributions to all three components of the node, and add them to the output once
 *   instead of once per point.
 * On the host the kernel runs as plain loops over one element at a time; the per-node sums
 * then hold all nodes of the element (ThreadSlots), with the node index last, so that the host
 * loops vectorize across nodes. The sums over the points (each output entry in point order) and
 * the B-bar volumetric term (summed over the points, then multiplied by Nbar) are grouped
 * differently from ApplyTangentPA, so the results agree up to rounding.
 */
template <int NNODES, int NQPTS, int NBZ, bool BBAR, bool TRANSPOSE>
void ApplyTangentPABatchedKernel(const int nelems,
                                 const double* dshape,
                                 const double* jacobian,
                                 const double* tangent,
                                 const double* weights,
                                 const double* nbar,
                                 const exaconstit::kernel::ElementIO io) {
    static_assert(NNODES <= NQPTS, "the output sums take one node per thread of an element");
    constexpr int NDOFS = 3 * NNODES;
    const auto DS = ColumnMajorView(dshape, NNODES, 3, NQPTS);
    const auto J = ColumnMajorView(jacobian, 9, NQPTS, nelems);
    const auto T = ColumnMajorView(tangent, 36, NQPTS, nelems);
    const auto W = ColumnMajorView(weights, NQPTS);
    const auto NBAR = ColumnMajorView(nbar, NNODES, 3, nelems);
    mfem::forall_2D_batch(nelems, NQPTS, 1, NBZ, [=] MFEM_HOST_DEVICE(int i_elems) {
        // Element slot of the block
        const int tz = MFEM_THREAD_ID(z);
        // NBAR is captured here, outside the if constexpr blocks that use it (nvcc does not
        // allow an extended lambda to capture a variable there first)
        (void)NBAR;
        MFEM_SHARED double dshape_s[NQPTS][3][NNODES];
        MFEM_SHARED double x_s[NBZ][3][NNODES];
        MFEM_SHARED double stress_ref_s[NBZ][NQPTS][3][3];
        MFEM_SHARED double pressure_s[NBZ][BBAR ? NQPTS : 1];
        MFEM_SHARED double tr_bar_s[NBZ];
        if (tz == 0) {
            MFEM_FOREACH_THREAD(q, x, NQPTS) {
                for (int k = 0; k < 3; k++) {
                    for (int a = 0; a < NNODES; a++) {
                        dshape_s[q][k][a] = DS(a, k, q);
                    }
                }
            }
        }
        // Entry i of the element vector is component c = i / NNODES of node a = i % NNODES
        MFEM_FOREACH_THREAD(i, x, NDOFS) {
            const int a = i % NNODES, c = i / NNODES;
            x_s[tz][c][a] = io.Input(a, c, i_elems);
        }
        MFEM_SYNC_THREAD;
        // x_s[tz] and dshape_s[q] as (node, component) and (node, direction) views
        const auto x_e = mfem::Reshape(static_cast<const double*>(&x_s[tz][0][0]), NNODES, 3);
        if constexpr (BBAR) {
            // The element average of the divergence, once per element: a loop of one
            // iteration, so that a single thread of the element computes it
            MFEM_FOREACH_THREAD(i, x, 1) {
                tr_bar_s[tz] = exaconstit::kernel::BBarTrace(
                    NNODES, &NBAR(0, 0, i_elems), &x_s[tz][0][0]);
            }
            MFEM_SYNC_THREAD;
        }

        MFEM_FOREACH_THREAD(q, x, NQPTS) {
            const auto dshape_q = mfem::Reshape(
                static_cast<const double*>(&dshape_s[q][0][0]), NNODES, 3);
            double adj[3][3];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, q, i_elems), adj);
            double grad_ref[3][3], vgrad[3][3], stress[3][3];
            exaconstit::kernel::ReferenceGradient(NNODES, dshape_q, x_e, grad_ref);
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

        // Step 5: y_e(a, c) += sum_q sum_k dN_a/dxi_k stress_ref_q(k, c), and with B-bar
        // sum_q det(J) p_q dNbar_a/dx_c (S~ already holds w / det(J)). One node per thread, with
        // its three components in registers.
        constexpr int NS = exaconstit::kernel::ThreadSlots<NNODES>();
        double y_sum[3][NS];
        MFEM_FOREACH_THREAD(a, x, NNODES) {
            for (int c = 0; c < 3; c++) {
                y_sum[c][exaconstit::kernel::ThreadSlot<NNODES>(a)] = 0.0;
            }
        }
        for (int q = 0; q < NQPTS; q++) {
            for (int k = 0; k < 3; k++) {
                MFEM_FOREACH_THREAD(a, x, NNODES) {
                    const int s = exaconstit::kernel::ThreadSlot<NNODES>(a);
                    const double dshape_ak = dshape_s[q][k][a];
                    for (int c = 0; c < 3; c++) {
                        y_sum[c][s] += dshape_ak * stress_ref_s[tz][q][k][c];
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
            const int s = exaconstit::kernel::ThreadSlot<NNODES>(a);
            for (int c = 0; c < 3; c++) {
                double sum = y_sum[c][s];
                if constexpr (BBAR) {
                    sum += pressure * NBAR(a, c, i_elems);
                }
                io.Output(a, c, i_elems, sum);
            }
        }
    });
}

/**
 * @brief Whether ApplyTangentPABatched has a kernel for these elements: the simplices of
 * ExaConstit's rules (order 2p + 1), linear tetrahedra (4 nodes, 8 points) and quadratic ones
 * (10 nodes, 14 points).
 */
bool ApplyTangentPABatchedSupports(const mfem::FiniteElement& el, const int nqpts) {
    const int nnodes = el.GetDof();
    return el.GetGeomType() == mfem::Geometry::TETRAHEDRON &&
           ((nnodes == 4 && nqpts == 8) || (nnodes == 10 && nqpts == 14));
}

/**
 * @brief Run ApplyTangentPABatchedKernel for given sizes, with the flags as template parameters.
 *
 * @details The B-bar and transpose flags become template parameters, so that the kernels have
 * no branches on them in their loops (on the host those would keep the compiler from
 * vectorizing the loops). Parameters as for ApplyTangentPABatchedKernel.
 */
template <int NNODES, int NQPTS, int NBZ>
void RunApplyTangentPABatched(const int nelems,
                              const double* dshape,
                              const double* jacobian,
                              const double* tangent,
                              const double* weights,
                              const double* nbar,
                              const bool transpose,
                              const exaconstit::kernel::ElementIO& io) {
    using exaconstit::kernel::DispatchBool;
    DispatchBool(nbar != nullptr, [&](auto bbar) {
        DispatchBool(transpose, [&](auto tr) {
            ApplyTangentPABatchedKernel<NNODES,
                                        NQPTS,
                                        NBZ,
                                        decltype(bbar)::value,
                                        decltype(tr)::value>(
                nelems, dshape, jacobian, tangent, weights, nbar, io);
        });
    });
}

/**
 * @brief y += K x (or K^T x) for linear and quadratic tetrahedra (ApplyTangentPABatchedKernel).
 *
 * @return false, without doing anything, for other elements (ApplyTangentPABatchedSupports)
 *
 * @details Parameters as for ApplyTangentPA, with @p io for the input and output. The number of
 * elements per block keeps the block near 128 threads: 16 linear tetrahedra of 8 points (128
 * threads) or 8 quadratic ones of 14 points (112 threads).
 */
bool ApplyTangentPABatched(const mfem::FiniteElement& el,
                           const int nqpts,
                           const int nelems,
                           const double* dshape,
                           const double* jacobian,
                           const double* tangent,
                           const double* weights,
                           const double* nbar,
                           const bool transpose,
                           const exaconstit::kernel::ElementIO& io) {
    if (!ApplyTangentPABatchedSupports(el, nqpts)) {
        return false;
    }
    constexpr int NBZ_LINEAR = 16;
    constexpr int NBZ_QUADRATIC = 8;
    if (el.GetDof() == 4) {
        RunApplyTangentPABatched<4, 8, NBZ_LINEAR>(
            nelems, dshape, jacobian, tangent, weights, nbar, transpose, io);
    } else {
        RunApplyTangentPABatched<10, 14, NBZ_QUADRATIC>(
            nelems, dshape, jacobian, tangent, weights, nbar, transpose, io);
    }
    return true;
}

/**
 * @brief The element kernels that take an ElementIO: ApplyTangentPAHex for hexahedra of order
 * 1 and 2, ApplyTangentPABatched for tetrahedra of order 1 and 2.
 *
 * @param el Typical element of the space
 * @param ir Integration rule of the tangent quadrature function
 * @return false, without doing anything, for other elements
 *
 * @details The other parameters are as for ApplyTangentPA, with @p io for the input and
 * output.
 */
bool ApplyTangentElements(const mfem::FiniteElement& el,
                          const mfem::IntegrationRule& ir,
                          const int nelems,
                          const double* dshape,
                          const double* jacobian,
                          const double* tangent,
                          const double* nbar,
                          const bool transpose,
                          const exaconstit::kernel::ElementIO& io) {
    return exaconstit::kernel::ApplyTangentPAHex(
               el, ir, nelems, jacobian, tangent, nbar, transpose, io) ||
           ApplyTangentPABatched(el,
                                 ir.GetNPoints(),
                                 nelems,
                                 dshape,
                                 jacobian,
                                 tangent,
                                 ir.GetWeights().Read(),
                                 nbar,
                                 transpose,
                                 io);
}

/**
 * @brief y += K x (or K^T x) on E-vectors, with or without B-bar.
 *
 * @details The kernels of ApplyTangentElements, or ApplyTangentPA for other elements;
 * parameters as for ApplyTangentElements, with the E-vectors @p x and @p y.
 */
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
    const auto io = exaconstit::kernel::ElementIO::EVector(nnodes, nelems, x, y);
    if (ApplyTangentElements(el, ir, nelems, dshape, jacobian, tangent, nbar, transpose, io)) {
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

/**
 * @brief y = R^T K R x (or with K^T) on L-vectors, through the element restriction @p er, on
 * the host.
 *
 * @param ndofs Scalar dofs (nodes) of the L-vectors
 * @param by_vdim Whether the L-vectors are ordered by vector dimension
 * @return false, without doing anything, for elements without such a kernel (see
 *         ApplyTangentElements) and with GPU and OpenMP backends
 *
 * @details The kernels gather their input through the restriction's gather map and, one
 * element after the other, add their output straight into y in element order, so every entry
 * of y gets the same sum as from ElementRestriction::MultTranspose. The E-vector gather, the
 * zeroing of the output E-vector and the scatter of the PA path are not needed. With GPU and
 * OpenMP backends the elements do not run in order; on GPUs the gather inside the kernels
 * also costs more than MFEM's separate gather, so MFEM's E-vector path is used there. The other
 * parameters are as for ApplyTangentElements.
 */
bool ApplyTangentRestricted(const mfem::FiniteElement& el,
                            const mfem::IntegrationRule& ir,
                            const mfem::ElementRestriction& er,
                            const int nelems,
                            const int nnodes,
                            const int ndofs,
                            const bool by_vdim,
                            const double* dshape,
                            const double* jacobian,
                            const double* tangent,
                            const double* nbar,
                            const bool transpose,
                            const mfem::Vector& x,
                            mfem::Vector& y) {
    const bool supported = exaconstit::kernel::ApplyTangentPAHexSupports(el, ir) ||
                           ApplyTangentPABatchedSupports(el, ir.GetNPoints());
    if (!supported || mfem::Device::Allows(mfem::Backend::DEVICE_MASK | mfem::Backend::OMP_MASK)) {
        return false;
    }
    // y is overwritten
    y.UseDevice(true);
    y = 0.0;
    const auto io = exaconstit::kernel::ElementIO::GatherScatter(
        nnodes, nelems, ndofs, by_vdim, er.GatherMap().Read(), x.Read(), y.ReadWrite());
    const bool applied = ApplyTangentElements(
        el, ir, nelems, dshape, jacobian, tangent, nbar, transpose, io);
    MFEM_VERIFY(applied, "no restricted kernel for this element");
    return true;
}

} // namespace

void ExaNLFIntegrator::AddTangentAction(const mfem::Vector& x,
                                        mfem::Vector& y,
                                        bool transpose) const {
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    MFEM_ASSERT(m_typical_fe != nullptr && ir.GetNPoints() == nqpts,
                "AssembleGradPA must come first");
    MFEM_ASSERT(space_dims == 3, "the kernels are 3D only");
    ApplyTangent(*m_typical_fe,
                 ir,
                 nelems,
                 nnodes,
                 grad.Read(),
                 jacobian.Read(),
                 tangent->Read(),
                 BBarShapeGradients(),
                 transpose,
                 x.Read(),
                 y.ReadWrite());
}

// y += K x, see ApplyTangent.
void ExaNLFIntegrator::AddMultGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amPAG");
    AddTangentAction(x, y, false);
}

// y += K^T x, see ApplyTangent. The transpose is needed by the trust-region dogleg solver,
// whose Cauchy point uses the merit function gradient K^T r.
void ExaNLFIntegrator::AddMultTransposeGradPA(const mfem::Vector& x, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("enlfi_amTGPA");
    AddTangentAction(x, y, true);
}

// y = R^T K R x (or K^T) through the element restriction, see ApplyTangentRestricted.
bool ExaNLFIntegrator::MultGradPARestricted(const mfem::ElementRestriction& er,
                                            const mfem::Vector& x,
                                            mfem::Vector& /* ye */,
                                            mfem::Vector& y,
                                            bool transpose) const {
    CALI_CXX_MARK_SCOPE("enlfi_mgPAR");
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
                                  m_by_vdim,
                                  grad.Read(),
                                  jacobian.Read(),
                                  tangent->Read(),
                                  BBarShapeGradients(),
                                  transpose,
                                  x,
                                  y);
}

namespace {

/**
 * @brief Add the 3x3 node blocks K_e(a, a) of every element's tangent stiffness, as shifted
 * diagonals.
 *
 * @tparam BBAR Add the B-bar terms (nbar is read only then)
 * @param nqpts Quadrature points per element
 * @param nelems Number of elements
 * @param nnodes Nodes per element
 * @param dshape Reference shape derivatives (nnodes, 3, nqpts)
 * @param jacobian Jacobians (3, 3, nqpts, nelems)
 * @param tangent 6x6 Voigt tangents (6, 6, nqpts, nelems)
 * @param weights Quadrature weights (nqpts)
 * @param nbar Element-averaged physical shape gradients (nnodes, 3, nelems), with BBAR
 * @param nshifts Number of shifted diagonals to add: 1 (the diagonal) or 3 (the whole block)
 * @param[in,out] out nshifts E-vectors one after the other, out(a, c, e, s) +=
 *        K_e(a c, a (c + s) mod 3), the entry in the row of (node a, component c) and the column
 *        of (node a, component (c + s) mod 3)
 *
 * @details One thread per element node a builds its block over the quadrature points, with the
 * same TestNodeTangent / AddTangentBlock steps as AssembleTangentEAChunks
 * (mechanics_integrators_ea.cpp), for the node as both test and trial node.
 */
template <bool BBAR>
void AssembleTangentNodeBlocks(const int nqpts,
                               const int nelems,
                               const int nnodes,
                               const double* dshape,
                               const double* jacobian,
                               const double* tangent,
                               const double* weights,
                               const double* nbar,
                               const int nshifts,
                               double* out) {
    const auto DS = ColumnMajorView(dshape, nnodes, 3, nqpts);
    const auto J = ColumnMajorView(jacobian, 9, nqpts, nelems);
    const auto T = ColumnMajorView(tangent, 36, nqpts, nelems);
    const auto W = ColumnMajorView(weights, nqpts);
    const auto NBAR = ColumnMajorView(nbar, nnodes, 3, nelems);
    auto OUT = ColumnMajorView(out, nnodes, 3, nelems, nshifts);
    mfem::forall(nelems * nnodes, [=] MFEM_HOST_DEVICE(int i_node) {
        const int a = i_node % nnodes;
        const int i_elems = i_node / nnodes;
        // NBAR is captured here, outside the if constexpr block that uses it (see
        // ApplyTangentPABatchedKernel)
        (void)NBAR;
        double block[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        for (int j_qpts = 0; j_qpts < nqpts; j_qpts++) {
            const auto dshape_q = mfem::Reshape(&DS(0, 0, j_qpts), nnodes, 3);
            double adj[3][3];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, j_qpts, i_elems), adj);
            double grad_a[3], shift_a[3] = {0.0, 0.0, 0.0};
            exaconstit::kernel::ScaledShapeGradient(a, dshape_q, adj, grad_a);
            if constexpr (BBAR) {
                exaconstit::kernel::BBarShift(
                    a, mfem::Reshape(&NBAR(0, 0, i_elems), nnodes, 3), detJ, grad_a, shift_a);
            }
            double node_tangent[3][6];
            exaconstit::kernel::TestNodeTangent<BBAR>(
                &T(0, j_qpts, i_elems), grad_a, shift_a, W(j_qpts) / detJ, node_tangent);
            exaconstit::kernel::AddTangentBlock<BBAR>(node_tangent, grad_a, shift_a, block);
        }
        for (int s = 0; s < nshifts; s++) {
            for (int c = 0; c < 3; c++) {
                OUT(a, c, i_elems, s) += block[c][(c + s) % 3];
            }
        }
    });
}

/**
 * @brief AssembleTangentNodeBlocks with B-bar chosen by whether @p nbar is given.
 */
void AssembleTangentNodeBlocks(const int nqpts,
                               const int nelems,
                               const int nnodes,
                               const double* dshape,
                               const double* jacobian,
                               const double* tangent,
                               const double* weights,
                               const double* nbar,
                               const int nshifts,
                               double* out) {
    exaconstit::kernel::DispatchBool(nbar != nullptr, [&](auto bbar) {
        AssembleTangentNodeBlocks<decltype(bbar)::value>(
            nqpts, nelems, nnodes, dshape, jacobian, tangent, weights, nbar, nshifts, out);
    });
}

} // namespace

// The diagonal of the tangent stiffness, for the Jacobi preconditioner: the first shifted
// diagonal of AssembleTangentNodeBlocks.
void ExaNLFIntegrator::AssembleGradDiagonalPA(mfem::Vector& diag) const {
    CALI_CXX_MARK_SCOPE("enlfi_AssembleGradDiagonalPA");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    MFEM_ASSERT(m_typical_fe != nullptr && ir.GetNPoints() == nqpts,
                "AssembleGradPA must come first");
    MFEM_ASSERT(space_dims == 3, "the kernels are 3D only");
    AssembleTangentNodeBlocks(nqpts,
                              nelems,
                              nnodes,
                              grad.Read(),
                              jacobian.Read(),
                              tangent->Read(),
                              ir.GetWeights().Read(),
                              BBarShapeGradients(),
                              1,
                              diag.ReadWrite());
}

// The 3x3 node blocks of every element's tangent stiffness as three shifted diagonals, for the
// block Jacobi preconditioner, see AssembleTangentNodeBlocks.
void ExaNLFIntegrator::AssembleGradNodeBlocks(mfem::Vector& blocks) const {
    CALI_CXX_MARK_SCOPE("enlfi_AssembleGradNodeBlocks");
    auto tangent = m_sim_state->GetQuadratureFunction("tangent_stiffness");
    const mfem::IntegrationRule& ir = tangent->GetSpaceShared()->GetIntRule(0);
    MFEM_ASSERT(m_typical_fe != nullptr && ir.GetNPoints() == nqpts,
                "AssembleGradPA or AssembleGradEA must come first");
    MFEM_ASSERT(blocks.Size() == 3 * 3 * nnodes * nelems, "blocks: three E-vectors");
    AssembleTangentNodeBlocks(nqpts,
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

// Nothing is stored: the gradient methods are the base class's, which get the B-bar terms
// through BBarShapeGradients().
void ICExaNLFIntegrator::AssembleGradPA(const mfem::Vector& /* x */,
                                        const mfem::FiniteElementSpace& fes) {
    this->AssembleGradPA(fes);
}

void ICExaNLFIntegrator::AssembleGradPA(const mfem::FiniteElementSpace& fes) {
    CALI_CXX_MARK_SCOPE("icenlfi_assembleGradPA");
    // Shape function derivatives and Jacobians (set up by AssemblePA already, normally)
    SetupGeometry(fes, false);
    // The element-averaged derivatives Nbar are computed by AssemblePA(), which comes first
    // in a Newton iteration; compute them here if that has not happened yet.
    if (elem_deriv_shapes.Size() != (nnodes * space_dims * nelems)) {
        this->AssemblePA(fes);
    }
}

// The setup of the B-bar residual: the Jacobians (as for the base class) and the
// element-averaged shape gradients Nbar, with the B-bar implementation that the material
// models share (utilities/mechanics_kernels.hpp). The residual itself is computed directly from
// the stress by AddMultPA().
void ICExaNLFIntegrator::AssemblePA(const mfem::FiniteElementSpace& fes) {
    CALI_CXX_MARK_SCOPE("icenlfi_assemblePA");
    // The residual is assembled at the start of every Newton iteration, so the Jacobians are
    // copied from the (possibly moved) mesh every time
    const mfem::IntegrationRule* ir = &SetupGeometry(fes, true);

    if (elem_deriv_shapes.Size() != (nnodes * space_dims * nelems)) {
        elem_deriv_shapes.SetSize(nnodes * space_dims * nelems, mfem::Device::GetMemoryType());
        elem_deriv_shapes.UseDevice();
    }
    exaconstit::kernel::ElementAveragedShapeGradients(nqpts,
                                                      nelems,
                                                      nnodes,
                                                      jacobian.Read(),
                                                      grad.Read(),
                                                      ir->GetWeights().Read(),
                                                      elem_deriv_shapes.Write());
}

/**
 * The B-bar residual f_e(a, c) = sum_q w_q det(J) [sum_j dN_a/dx_j sigma(c, j) +
 * shift(c) tr(sigma)], with the physical gradient dN_a/dx_j and the B-bar shift
 * shift(c) = (dNbar_a/dx_c - dN_a/dx_c) / 3 (the unscaled form of BBarShift in
 * mechanics_integrators_kernels.hpp).
 */
void ICExaNLFIntegrator::AddMultPA(const mfem::Vector& /*x*/, mfem::Vector& y) const {
    CALI_CXX_MARK_SCOPE("icenlfi_amPAV");
    MFEM_VERIFY_0(space_dims == 3, "Dimensions of 1 or 2 not supported.");

    auto stress_end = m_sim_state->GetQuadratureFunction("cauchy_stress_end");
    const mfem::IntegrationRule& ir =
        m_sim_state->GetQuadratureFunction("tangent_stiffness")->GetSpaceShared()->GetIntRule(0);
    const auto W = ir.GetWeights().Read();

    const int dim = 3;
    const auto J = ColumnMajorView(jacobian.Read(), dim, dim, nqpts, nelems);
    // Cauchy stress in Voigt order (xx, yy, zz, yz, xz, xy) at each point
    const auto S = ColumnMajorView(stress_end->Read(), 2 * dim, nqpts, nelems);
    auto Y = ColumnMajorView(y.ReadWrite(), nnodes, dim, nelems);
    // Reference shape derivatives dN_a/dxi_k
    const auto DS = ColumnMajorView(grad.Read(), nnodes, dim, nqpts);
    // Element-averaged physical shape gradients dNbar_a/dx_k
    const auto NBAR = ColumnMajorView(elem_deriv_shapes.Read(), nnodes, dim, nelems);

    const double one_third = 1.0 / 3.0;
    const int nqpts_ = nqpts;
    const int nnodes_ = nnodes;

    // One thread per (element, node): the node's three residual entries are summed over the
    // points in registers and added to the output once
    mfem::forall(nelems * nnodes_, [=] MFEM_HOST_DEVICE(int i_node) {
        const int a = i_node % nnodes_;
        const int i_elems = i_node / nnodes_;
        double y_sum[3] = {0.0, 0.0, 0.0};
        for (int j_qpts = 0; j_qpts < nqpts_; j_qpts++) {
            double adj[3][3];
            const double detJ = exaconstit::kernel::Adjugate3D(&J(0, 0, j_qpts, i_elems), adj);
            const double inv_detJ = 1.0 / detJ;
            const double w_detJ = detJ * W[j_qpts];
            // Physical gradient dN_a/dx_c and B-bar shift of the node
            double grad_a[3], shift[3];
            for (int c = 0; c < 3; c++) {
                grad_a[c] = inv_detJ *
                            (DS(a, 0, j_qpts) * adj[0][c] + DS(a, 1, j_qpts) * adj[1][c] +
                             DS(a, 2, j_qpts) * adj[2][c]);
                shift[c] = one_third * (NBAR(a, c, i_elems) - grad_a[c]);
            }
            const double sxx = S(0, j_qpts, i_elems), syy = S(1, j_qpts, i_elems),
                         szz = S(2, j_qpts, i_elems), syz = S(3, j_qpts, i_elems),
                         sxz = S(4, j_qpts, i_elems), sxy = S(5, j_qpts, i_elems);
            // sum_j dN_a/dx_j sigma(c, j) + shift(c) tr(sigma), with the normal term written as
            // (shift(c) + dN_a/dx_c) sigma(c, c)
            y_sum[0] += w_detJ * (shift[0] * syy + shift[0] * szz + (shift[0] + grad_a[0]) * sxx +
                                  grad_a[1] * sxy + grad_a[2] * sxz);
            y_sum[1] += w_detJ * (shift[1] * sxx + shift[1] * szz + (shift[1] + grad_a[1]) * syy +
                                  grad_a[0] * sxy + grad_a[2] * syz);
            y_sum[2] += w_detJ * (shift[2] * sxx + shift[2] * syy + (shift[2] + grad_a[2]) * szz +
                                  grad_a[0] * sxz + grad_a[1] * syz);
        }
        for (int k = 0; k < 3; k++) {
            Y(a, k, i_elems) += y_sum[k];
        }
    });
}
