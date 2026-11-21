/**
 * @file mechanics_integrators_tensor.cpp
 * @brief Tensor-product (sum factorization) PA kernels of the integrators for hexahedra
 */

#include "fem_operators/mechanics_integrators_tensor.hpp"

#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/mechanics_kernels.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

namespace {

/// Slots of the x contraction (T1): the 1D basis in x is B or G.
constexpr int BX = 0, GX = 1;
/// Slots of the y contraction (t2): the (x, y) basis pairs that one of the three reference
/// gradient components needs. d/dxi_x uses (G, B), d/dxi_y (B, G), d/dxi_z (B, B). The
/// transposed contractions (r2, T2) are indexed by the gradient component k instead.
constexpr int BX_BY = 0, GX_BY = 1, BX_GY = 2;

/**
 * @brief y += K x (or K^T x) for hexahedra, by sum factorization.
 *
 * @tparam D1D Nodes per direction
 * @tparam Q1D Quadrature points per direction (the point index is qx + Q1D (qy + Q1D qz), the
 *         order of mfem::IntegrationRule on the cube)
 * @tparam NBZ Elements per thread block
 * @tparam BBAR Add the B-bar terms (nbar is read only then)
 * @tparam TRANSPOSE Apply K^T (C^T at each point) instead of K
 * @param nelems Number of elements
 * @param b1d 1D shape functions at the 1D points, (Q1D, D1D) first index fastest
 *        (mfem::DofToQuad::TENSOR B)
 * @param g1d Their derivatives, same layout (mfem::DofToQuad::TENSOR G)
 * @param dof_map Element node of each lexicographic node a = ax + D1D (ay + D1D az), or nullptr
 *        if they are the same
 * @param jacobian Jacobians (3, 3, nqpts, nelems)
 * @param tangent 6x6 Voigt tangents (6, 6, nqpts, nelems)
 * @param weights Quadrature weights (nqpts)
 * @param nbar Element-averaged physical shape gradients (nnodes, 3, nelems), with BBAR
 * @param io Where the element input comes from and the output goes (ElementIO)
 *
 * @details The action of ApplyTangentPA (mechanics_integrators_pa.cpp) for hexahedra whose
 * shape functions are products of 1D shape functions,
 *   N_a(xi) = n_ax(xi_x) n_ay(xi_y) n_az(xi_z),  a = (ax, ay, az),
 * with quadrature points on a tensor grid q = (qx, qy, qz). With the 1D tables
 * B(q, a) = n_a(xi_q) and G(q, a) = n_a'(xi_q) (not the strain matrix B_q of the kernels'
 * documentation), the reference gradient at all points takes three 1D contractions instead of a
 * sum over all nodes at every point (sum factorization):
 *   d/dxi_x = sum_az B(qz, az) sum_ay B(qy, ay) sum_ax G(qx, ax) X(ax, ay, az)
 *   d/dxi_y = sum_az B(qz, az) sum_ay G(qy, ay) sum_ax B(qx, ax) X(ax, ay, az)
 *   d/dxi_z = sum_az G(qz, az) sum_ay B(qy, ay) sum_ax B(qx, ax) X(ax, ay, az)
 * and the same contractions, transposed, bring the reference stress back to the nodes. The
 * pointwise step at each quadrature point is the one of ApplyTangentPA (steps 2 to 4 of
 * mechanics_integrators_kernels.hpp), with its B-bar changes when BBAR is set. Only the (x, y)
 * basis pairs that one of the three gradient components needs are kept: two after the x
 * contraction (BX, GX), three after the y one (BX_BY, GX_BY, BX_GY).
 *
 * Per element this costs O(p^4) operations instead of the O(p^6) of the general kernel
 * (nodes x points). Each element gets a Q1D x Q1D tile of threads, one per column (qx, qy) of
 * quadrature points, and each thread walks its column along z, as in MFEM's 3D register
 * kernels (mfem/fem/kernels.hpp). A block holds NBZ elements, as MFEM's 2D kernels batch them,
 * to keep the blocks a reasonable size (an order 1 element has only 4 columns); see the
 * block-batched kernels in mechanics_integrators_kernels.hpp for the MFEM kernel macros.
 * MFEM_SHARED arrays get one slot per element of the block, MFEM_THREAD_ID(z). The z
 * contraction, the pointwise step and the transposed z contraction only use the thread's own
 * column, kept in the per-column arrays t2, r2 and p_sum with exaconstit::kernel::ThreadSlots
 * slots per direction (one column per GPU thread). On the host the kernel runs as ordinary
 * nested loops over one element at a time, and the column arrays hold all columns of the
 * element.
 */
template <int D1D, int Q1D, int NBZ, bool BBAR, bool TRANSPOSE>
void ApplyTangentPAHexKernel(const int nelems,
                             const double* b1d,
                             const double* g1d,
                             const int* dof_map,
                             const double* jacobian,
                             const double* tangent,
                             const double* weights,
                             const double* nbar,
                             const exaconstit::kernel::ElementIO io) {
    static_assert(D1D <= Q1D, "the D1D x D1D loops run on the Q1D x Q1D thread tile");
    constexpr int NNODES = D1D * D1D * D1D;
    constexpr int NQPTS = Q1D * Q1D * Q1D;
    constexpr int NS = exaconstit::kernel::ThreadSlots<Q1D>();
    using exaconstit::kernel::ColumnMajorView;
    const auto B1D = ColumnMajorView(b1d, Q1D, D1D);
    const auto G1D = ColumnMajorView(g1d, Q1D, D1D);
    const auto J = ColumnMajorView(jacobian, 9, NQPTS, nelems);
    const auto T = ColumnMajorView(tangent, 36, NQPTS, nelems);
    const auto W = ColumnMajorView(weights, NQPTS);
    const auto NBAR = ColumnMajorView(nbar, NNODES, 3, nelems);
    mfem::forall_2D_batch(nelems, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE(int i_elems) {
        // NBAR is captured here, outside the if constexpr blocks that use it (nvcc does not
        // allow an extended lambda to capture a variable there first)
        (void)NBAR;
        // Element slot of the block
        const int tz = MFEM_THREAD_ID(z);
        MFEM_SHARED double B[Q1D][D1D];
        MFEM_SHARED double G[Q1D][D1D];
        // Element input, per component c, lexicographic node order: X[c][az][ay][ax]
        MFEM_SHARED double X_s[NBZ][3][D1D][D1D][D1D];
        // After the x contraction: [c][BX or GX][az][ay][qx]; reused for the transposed y
        MFEM_SHARED double T1_s[NBZ][3][2][D1D][D1D][Q1D];
        // After the transposed z contraction, per row k of the reference stress:
        // [c][k][az][qy][qx], still to contract with the transposed (x, y) bases of d/dxi_k:
        // (G, B) for k = 0, (B, G) for k = 1, (B, B) for k = 2
        MFEM_SHARED double T2_s[NBZ][3][3][D1D][Q1D][Q1D];
        // B-bar sums: tr_bar partial sums [ay][ax], det(J) p partial sums [qy][qx]
        MFEM_SHARED double R_s[NBZ][BBAR ? 2 : 1][Q1D][Q1D];
        auto& X = X_s[tz];
        auto& T1 = T1_s[tz];
        auto& T2 = T2_s[tz];
        auto& R = R_s[tz];

        if (tz == 0) {
            MFEM_FOREACH_THREAD(d, y, D1D) {
                MFEM_FOREACH_THREAD(q, x, Q1D) {
                    B[q][d] = B1D(q, d);
                    G[q][d] = G1D(q, d);
                }
            }
        }
        MFEM_FOREACH_THREAD(ay, y, D1D) {
            MFEM_FOREACH_THREAD(ax, x, D1D) {
                double tr_sum = 0.0;
                for (int az = 0; az < D1D; az++) {
                    const int lex = ax + D1D * (ay + D1D * az);
                    const int a = dof_map ? dof_map[lex] : lex;
                    for (int c = 0; c < 3; c++) {
                        X[c][az][ay][ax] = io.Input(a, c, i_elems);
                        if constexpr (BBAR) {
                            tr_sum += NBAR(a, c, i_elems) * X[c][az][ay][ax];
                        }
                    }
                }
                if constexpr (BBAR) {
                    R[0][ay][ax] = tr_sum;
                }
            }
        }
        MFEM_SYNC_THREAD;
        // B-bar: the element average of the divergence, tr_bar = sum_a,c Nbar_a,c x_e(a, c). Every
        // thread adds up the D1D x D1D partial sums itself: they are few, and it saves another
        // barrier and shared value.
        double tr_bar = 0.0;
        if constexpr (BBAR) {
            for (int ay = 0; ay < D1D; ay++) {
                for (int ax = 0; ax < D1D; ax++) {
                    tr_bar += R[0][ay][ax];
                }
            }
        }

        // Contract x
        MFEM_FOREACH_THREAD(ay, y, D1D) {
            MFEM_FOREACH_THREAD(qx, x, Q1D) {
                for (int az = 0; az < D1D; az++) {
                    for (int c = 0; c < 3; c++) {
                        double bx = 0.0, gx = 0.0;
                        for (int ax = 0; ax < D1D; ax++) {
                            bx += B[qx][ax] * X[c][az][ay][ax];
                            gx += G[qx][ax] * X[c][az][ay][ax];
                        }
                        T1[c][BX][az][ay][qx] = bx;
                        T1[c][GX][az][ay][qx] = gx;
                    }
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Each column (qx, qy) of points: contract y (t2), then, point by point along z,
        // contract z, apply the tangent and accumulate the transposed z contraction (r2)
        double t2[3][3][D1D][NS][NS];
        double r2[3][3][D1D][NS][NS];
        double p_sum[NS][NS];
        MFEM_FOREACH_THREAD(qy, y, Q1D) {
            MFEM_FOREACH_THREAD(qx, x, Q1D) {
                const int sy = exaconstit::kernel::ThreadSlot<Q1D>(qy);
                const int sx = exaconstit::kernel::ThreadSlot<Q1D>(qx);
                for (int az = 0; az < D1D; az++) {
                    for (int c = 0; c < 3; c++) {
                        double bb = 0.0, gb = 0.0, bg = 0.0;
                        for (int ay = 0; ay < D1D; ay++) {
                            bb += B[qy][ay] * T1[c][BX][az][ay][qx];
                            gb += B[qy][ay] * T1[c][GX][az][ay][qx];
                            bg += G[qy][ay] * T1[c][BX][az][ay][qx];
                        }
                        t2[c][BX_BY][az][sy][sx] = bb;
                        t2[c][GX_BY][az][sy][sx] = gb;
                        t2[c][BX_GY][az][sy][sx] = bg;
                        for (int s = 0; s < 3; s++) {
                            r2[c][s][az][sy][sx] = 0.0;
                        }
                    }
                }
                p_sum[sy][sx] = 0.0;
            }
        }
        for (int qz = 0; qz < Q1D; qz++) {
            MFEM_FOREACH_THREAD(qy, y, Q1D) {
                MFEM_FOREACH_THREAD(qx, x, Q1D) {
                    const int sy = exaconstit::kernel::ThreadSlot<Q1D>(qy);
                    const int sx = exaconstit::kernel::ThreadSlot<Q1D>(qx);
                    double grad_ref[3][3];
                    for (int c = 0; c < 3; c++) {
                        double dx = 0.0, dy = 0.0, dz = 0.0;
                        for (int az = 0; az < D1D; az++) {
                            dx += B[qz][az] * t2[c][GX_BY][az][sy][sx];
                            dy += B[qz][az] * t2[c][BX_GY][az][sy][sx];
                            dz += G[qz][az] * t2[c][BX_BY][az][sy][sx];
                        }
                        grad_ref[0][c] = dx;
                        grad_ref[1][c] = dy;
                        grad_ref[2][c] = dz;
                    }
                    const int q = qx + Q1D * (qy + Q1D * qz);
                    double adj[3][3];
                    const double detJ = exaconstit::kernel::Adjugate3D(&J(0, q, i_elems), adj);
                    double vgrad[3][3], stress[3][3], stress_ref[3][3];
                    exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
                    if constexpr (BBAR) {
                        exaconstit::kernel::BBarCorrectVelocityGradient(detJ * tr_bar,
                                                                        &vgrad[0][0]);
                    }
                    exaconstit::kernel::VoigtTangentAction<TRANSPOSE>(
                        &T(0, q, i_elems), vgrad, W(q) / detJ, stress);
                    if constexpr (BBAR) {
                        p_sum[sy][sx] += detJ * exaconstit::kernel::DeviatoricStress(stress);
                    }
                    exaconstit::kernel::ReferenceStress(adj, stress, stress_ref);
                    for (int az = 0; az < D1D; az++) {
                        for (int c = 0; c < 3; c++) {
                            // Slot k: row k of the reference stress, which goes back through
                            // the transposed bases of d/dxi_k (G in z only for k = 2)
                            r2[c][0][az][sy][sx] += B[qz][az] * stress_ref[0][c];
                            r2[c][1][az][sy][sx] += B[qz][az] * stress_ref[1][c];
                            r2[c][2][az][sy][sx] += G[qz][az] * stress_ref[2][c];
                        }
                    }
                }
            }
        }
        MFEM_FOREACH_THREAD(qy, y, Q1D) {
            MFEM_FOREACH_THREAD(qx, x, Q1D) {
                const int sy = exaconstit::kernel::ThreadSlot<Q1D>(qy);
                const int sx = exaconstit::kernel::ThreadSlot<Q1D>(qx);
                for (int c = 0; c < 3; c++) {
                    for (int s = 0; s < 3; s++) {
                        for (int az = 0; az < D1D; az++) {
                            T2[c][s][az][qy][qx] = r2[c][s][az][sy][sx];
                        }
                    }
                }
                if constexpr (BBAR) {
                    R[1][qy][qx] = p_sum[sy][sx];
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Transposed y: T1[c][GX] collects the d/dxi_x term (B in y, then G in x), T1[c][BX] the
        // d/dxi_y and d/dxi_z terms (G or B in y, then B in x)
        MFEM_FOREACH_THREAD(ay, y, D1D) {
            MFEM_FOREACH_THREAD(qx, x, Q1D) {
                for (int az = 0; az < D1D; az++) {
                    for (int c = 0; c < 3; c++) {
                        double s0 = 0.0, s12 = 0.0;
                        for (int qy = 0; qy < Q1D; qy++) {
                            s0 += B[qy][ay] * T2[c][0][az][qy][qx];
                            s12 += G[qy][ay] * T2[c][1][az][qy][qx] +
                                   B[qy][ay] * T2[c][2][az][qy][qx];
                        }
                        T1[c][GX][az][ay][qx] = s0;
                        T1[c][BX][az][ay][qx] = s12;
                    }
                }
            }
        }
        MFEM_SYNC_THREAD;
        // B-bar: the pressure term sum_q det(J) p Nbar (p from stress = w C : Lbar, so it holds w)
        double p_bar = 0.0;
        if constexpr (BBAR) {
            for (int qy = 0; qy < Q1D; qy++) {
                for (int qx = 0; qx < Q1D; qx++) {
                    p_bar += R[1][qy][qx];
                }
            }
        }

        // Transposed x, added into the element's output
        MFEM_FOREACH_THREAD(ay, y, D1D) {
            MFEM_FOREACH_THREAD(ax, x, D1D) {
                for (int az = 0; az < D1D; az++) {
                    const int lex = ax + D1D * (ay + D1D * az);
                    const int a = dof_map ? dof_map[lex] : lex;
                    for (int c = 0; c < 3; c++) {
                        double sum = 0.0;
                        for (int qx = 0; qx < Q1D; qx++) {
                            sum += G[qx][ax] * T1[c][GX][az][ay][qx] +
                                   B[qx][ax] * T1[c][BX][az][ay][qx];
                        }
                        if constexpr (BBAR) {
                            sum += p_bar * NBAR(a, c, i_elems);
                        }
                        io.Output(a, c, i_elems, sum);
                    }
                }
            }
        }
    });
}

/**
 * @brief Run ApplyTangentPAHexKernel for D1D nodes per direction, with D1D = Q1D (the order
 * 2p + 1 rule has p + 1 points per direction).
 *
 * @param maps 1D shape functions and derivatives at the 1D points (mfem::DofToQuad::TENSOR)
 *
 * @details B-bar (whether @p nbar is given) and the transpose become template parameters, so
 * that the kernels have no branches on them in their loops: on the host those would keep the
 * compiler from vectorizing the pointwise step across qx. The other parameters are as for
 * ApplyTangentPAHexKernel.
 */
template <int D1D, int NBZ>
void ApplyTangentPAHexSized(const int nelems,
                            const mfem::DofToQuad& maps,
                            const int* dof_map,
                            const double* jacobian,
                            const double* tangent,
                            const double* weights,
                            const double* nbar,
                            const bool transpose,
                            const exaconstit::kernel::ElementIO& io) {
    using exaconstit::kernel::DispatchBool;
    DispatchBool(nbar != nullptr, [&](auto bbar) {
        DispatchBool(transpose, [&](auto tr) {
            ApplyTangentPAHexKernel<D1D, D1D, NBZ, decltype(bbar)::value, decltype(tr)::value>(
                nelems,
                maps.B.Read(),
                maps.G.Read(),
                dof_map,
                jacobian,
                tangent,
                weights,
                nbar,
                io);
        });
    });
}

} // namespace

namespace exaconstit {
namespace kernel {

bool ApplyTangentPAHexSupports(const mfem::FiniteElement& el, const mfem::IntegrationRule& ir) {
    const int order = el.GetOrder();
    return el.GetGeomType() == mfem::Geometry::CUBE &&
           dynamic_cast<const mfem::TensorBasisElement*>(&el) != nullptr && order >= 1 &&
           order <= 2 && ir.GetNPoints() == (order + 1) * (order + 1) * (order + 1);
}

bool ApplyTangentPAHex(const mfem::FiniteElement& el,
                       const mfem::IntegrationRule& ir,
                       const int nelems,
                       const double* jacobian,
                       const double* tangent,
                       const double* nbar,
                       const bool transpose,
                       const ElementIO& io) {
    if (!ApplyTangentPAHexSupports(el, ir)) {
        return false;
    }
    const auto* tensor_el = dynamic_cast<const mfem::TensorBasisElement*>(&el);
    const int order = el.GetOrder();
    const mfem::DofToQuad& maps = el.GetDofToQuad(ir, mfem::DofToQuad::TENSOR);
    const mfem::Array<int>& dof_map = tensor_el->GetDofMap();
    const int* d_dof_map = dof_map.Size() > 0 ? dof_map.Read() : nullptr;
    const double* weights = ir.GetWeights().Read();
    // Elements per block: order 1 elements have 2 x 2 columns of points, so 8 of them make a
    // block of 32 threads (one warp); order 2 elements have 3 x 3, so 7 make 63 threads (just
    // under two warps)
    constexpr int NBZ_ORDER1 = 8;
    constexpr int NBZ_ORDER2 = 7;
    if (order == 1) {
        ApplyTangentPAHexSized<2, NBZ_ORDER1>(
            nelems, maps, d_dof_map, jacobian, tangent, weights, nbar, transpose, io);
    } else {
        ApplyTangentPAHexSized<3, NBZ_ORDER2>(
            nelems, maps, d_dof_map, jacobian, tangent, weights, nbar, transpose, io);
    }
    return true;
}

} // namespace kernel
} // namespace exaconstit
