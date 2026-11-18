// ExaNLFIntegrator and ICExaNLFIntegrator: tensor-product (sum factorization) partial assembly
// kernels for hexahedra.

#include "fem_operators/mechanics_integrators_tensor.hpp"

#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/mechanics_kernels.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

namespace {

// -----------------------------------------------------------------------------
// ColumnSlots
//
// Slots per direction of the per-column arrays of ApplyTangentPAHexKernel. On the device each
// thread owns one column (qx, qy) of quadrature points and keeps the column's data in
// registers: one slot. On the host the MFEM_FOREACH_THREAD loops visit all columns of an
// element in turn, so the arrays hold all Q1D x Q1D columns (the column index last, so that the
// compiler can vectorize the work across qx). The value is fixed per compilation pass: the
// device pass of the CUDA / HIP compiler (__CUDA_ARCH__, __HIP_DEVICE_COMPILE__) builds the
// kernel with 1, the host pass, used by the CPU backends, with Q1D. The same device / host
// split as the register tensors of mfem/fem/kernels.hpp.
// -----------------------------------------------------------------------------
template <int Q1D>
MFEM_HOST_DEVICE constexpr int ColumnSlots() {
#if (defined(MFEM_USE_CUDA) && defined(__CUDA_ARCH__)) || \
    (defined(MFEM_USE_HIP) && defined(__HIP_DEVICE_COMPILE__))
    return 1;
#else
    return Q1D;
#endif
}

// -----------------------------------------------------------------------------
// ApplyTangentPAHexKernel
//
// y += K x (or K^T x), the action of ApplyTangentPA (mechanics_integrators_pa.cpp), for
// hexahedra whose shape functions are products of 1D shape functions,
//   N_a(xi) = n_ax(xi_x) n_ay(xi_y) n_az(xi_z),  a = (ax, ay, az),
// with quadrature points on a tensor grid q = (qx, qy, qz). With B(q, a) = n_a(xi_q) and
// G(q, a) = n_a'(xi_q) the reference gradient of x at all points takes three 1D contractions
// instead of a sum over all nodes at every point (sum factorization):
//   d/dxi_x = sum_az B(qz, az) sum_ay B(qy, ay) sum_ax G(qx, ax) X(ax, ay, az)
//   d/dxi_y = sum_az B(qz, az) sum_ay G(qy, ay) sum_ax B(qx, ax) X(ax, ay, az)
//   d/dxi_z = sum_az G(qz, az) sum_ay B(qy, ay) sum_ax B(qx, ax) X(ax, ay, az)
// and the same contractions, transposed, bring the reference stress back to the nodes. The
// pointwise step at each quadrature point is the one of ApplyTangentPA: ScaledVelocityGradient,
// VoigtTangentAction, ReferenceStress (mechanics_integrators_kernels.hpp), with the B-bar
// changes of ApplyTangentPA when BBAR is set (nbar then holds the element-averaged shape
// gradients). Only the (x, y) basis pairs that one of the three gradient components needs are
// kept: two after the x contraction (B, G), three after the y one (BB, GB, BG).
//
// Per element this costs O(p^4) operations instead of the O(p^6) of the general kernel
// (nodes x points). Each element gets a Q1D x Q1D tile of threads, one per column (qx, qy) of
// quadrature points, and each thread walks its column along z, as in MFEM's 3D register
// kernels (mfem/fem/kernels.hpp). A block holds NBZ elements, as MFEM's 2D kernels batch them,
// to keep the blocks a reasonable size (an order 1 element has only 4 columns). Written with MFEM's
// kernel macros:
// - MFEM_SHARED arrays are shared by all threads of the block (GPU shared memory), so each
//   thread can read the intermediate results the others computed; they get one slot per
//   element of the block, MFEM_THREAD_ID(z);
// - MFEM_FOREACH_THREAD(i, x, N) shares the loop i = 0, ..., N - 1 out among the threads along
//   x (likewise y);
// - MFEM_SYNC_THREAD waits until all threads of the block are there, needed before a thread
//   reads what other threads wrote.
// The z contraction, the pointwise step and the transposed z contraction only use the
// thread's own column, kept in the per-column arrays t2, r2, p_sum (ColumnSlots). On the host the
// macros become plain loops, so the kernel runs as ordinary nested loops over one element at a
// time; the column arrays then hold all columns of the element.
//
// D1D: nodes per direction; Q1D: quadrature points per direction (the point index is
// qx + Q1D (qy + Q1D qz), the order of mfem::IntegrationRule on the cube). b1d, g1d: B and G,
// (Q1D, D1D) first index fastest (mfem::DofToQuad::TENSOR). dof_map: element node of each
// lexicographic node a = ax + D1D (ay + D1D az), nullptr if they are the same. nbar: as in
// ApplyTangentPA, used only with BBAR. Other layouts: see mechanics_integrators_kernels.hpp.
// -----------------------------------------------------------------------------
template <int D1D, int Q1D, int NBZ, bool BBAR>
void ApplyTangentPAHexKernel(const int nelems,
                             const double* b1d,
                             const double* g1d,
                             const int* dof_map,
                             const double* jacobian,
                             const double* tangent,
                             const double* weights,
                             const double* nbar,
                             const bool transpose,
                             const double* x,
                             double* y) {
    static_assert(D1D <= Q1D, "the D1D x D1D loops run on the Q1D x Q1D thread tile");
    constexpr int NNODES = D1D * D1D * D1D;
    constexpr int NQPTS = Q1D * Q1D * Q1D;
    constexpr int NS = ColumnSlots<Q1D>();
    mfem::forall_2D_batch(nelems, Q1D, Q1D, NBZ, [=] MFEM_HOST_DEVICE(int i_elems) {
        // Element slot of the block
        const int tz = MFEM_THREAD_ID(z);
        MFEM_SHARED double B[Q1D][D1D];
        MFEM_SHARED double G[Q1D][D1D];
        // Element input, per component c, lexicographic node order: X[c][az][ay][ax]
        MFEM_SHARED double X_s[NBZ][3][D1D][D1D][D1D];
        // After the x contraction: [c][B or G in x][az][ay][qx]; reused for the transposed y
        MFEM_SHARED double T1_s[NBZ][3][2][D1D][D1D][Q1D];
        // After the transposed z contraction, per row k of the reference stress:
        // [c][k][az][qy][qx], still to contract with (G, B), (B, G), (B, B) in (x, y)
        MFEM_SHARED double T2_s[NBZ][3][3][D1D][Q1D][Q1D];
        // B-bar sums: tr_bar partial sums [ay][ax], det(J) p partial sums [qy][qx]
        MFEM_SHARED double R_s[NBZ][BBAR ? 2 : 1][Q1D][Q1D];
        auto& X = X_s[tz];
        auto& T1 = T1_s[tz];
        auto& T2 = T2_s[tz];
        auto& R = R_s[tz];

        const double* x_e = x + 3 * NNODES * i_elems;
        double* y_e = y + 3 * NNODES * i_elems;
        const double* tangent_e = tangent + 36 * NQPTS * i_elems;
        const double* nbar_e = BBAR ? nbar + 3 * NNODES * i_elems : nullptr;

        if (tz == 0) {
            MFEM_FOREACH_THREAD(d, y, D1D) {
                MFEM_FOREACH_THREAD(q, x, Q1D) {
                    B[q][d] = b1d[q + Q1D * d];
                    G[q][d] = g1d[q + Q1D * d];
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
                        X[c][az][ay][ax] = x_e[a + NNODES * c];
                        if constexpr (BBAR) {
                            tr_sum += nbar_e[a + NNODES * c] * X[c][az][ay][ax];
                        }
                    }
                }
                if constexpr (BBAR) {
                    R[0][ay][ax] = tr_sum;
                }
            }
        }
        MFEM_SYNC_THREAD;
        // B-bar: the element average of the divergence, tr_bar = sum_a,c Nbar_a,c x_e(a, c)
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
                        T1[c][0][az][ay][qx] = bx;
                        T1[c][1][az][ay][qx] = gx;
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
                const int sy = NS == 1 ? 0 : qy;
                const int sx = NS == 1 ? 0 : qx;
                for (int az = 0; az < D1D; az++) {
                    for (int c = 0; c < 3; c++) {
                        double bb = 0.0, gb = 0.0, bg = 0.0;
                        for (int ay = 0; ay < D1D; ay++) {
                            bb += B[qy][ay] * T1[c][0][az][ay][qx];
                            gb += B[qy][ay] * T1[c][1][az][ay][qx];
                            bg += G[qy][ay] * T1[c][0][az][ay][qx];
                        }
                        t2[c][0][az][sy][sx] = bb;
                        t2[c][1][az][sy][sx] = gb;
                        t2[c][2][az][sy][sx] = bg;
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
                    const int sy = NS == 1 ? 0 : qy;
                    const int sx = NS == 1 ? 0 : qx;
                    double grad_ref[3][3];
                    for (int c = 0; c < 3; c++) {
                        double dx = 0.0, dy = 0.0, dz = 0.0;
                        for (int az = 0; az < D1D; az++) {
                            dx += B[qz][az] * t2[c][1][az][sy][sx];
                            dy += B[qz][az] * t2[c][2][az][sy][sx];
                            dz += G[qz][az] * t2[c][0][az][sy][sx];
                        }
                        grad_ref[0][c] = dx;
                        grad_ref[1][c] = dy;
                        grad_ref[2][c] = dz;
                    }
                    const int q = qx + Q1D * (qy + Q1D * qz);
                    double adj[9];
                    const double detJ = exaconstit::kernel::Adjugate3D(
                        jacobian + 9 * (q + NQPTS * i_elems), adj);
                    double vgrad[3][3], stress[3][3], stress_ref[3][3];
                    exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
                    if constexpr (BBAR) {
                        exaconstit::kernel::BBarCorrectVelocityGradient(detJ * tr_bar,
                                                                        &vgrad[0][0]);
                    }
                    exaconstit::kernel::VoigtTangentAction(
                        tangent_e + 36 * q, vgrad, weights[q] / detJ, transpose, stress);
                    if constexpr (BBAR) {
                        p_sum[sy][sx] += detJ * exaconstit::kernel::DeviatoricStress(stress);
                    }
                    exaconstit::kernel::ReferenceStress(adj, stress, stress_ref);
                    for (int az = 0; az < D1D; az++) {
                        for (int c = 0; c < 3; c++) {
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
                const int sy = NS == 1 ? 0 : qy;
                const int sx = NS == 1 ? 0 : qx;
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

        // Transposed y: T1[c][0] goes on with G in x (the d/dxi_x term), T1[c][1] with B in x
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
                        T1[c][0][az][ay][qx] = s0;
                        T1[c][1][az][ay][qx] = s12;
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
                            sum += G[qx][ax] * T1[c][0][az][ay][qx] +
                                   B[qx][ax] * T1[c][1][az][ay][qx];
                        }
                        if constexpr (BBAR) {
                            sum += p_bar * nbar_e[a + NNODES * c];
                        }
                        y_e[a + NNODES * c] += sum;
                    }
                }
            }
        }
    });
}

// ApplyTangentPAHexKernel for one order, with D1D = Q1D (the order 2p + 1 rule has p + 1
// points per direction). B-bar or not is a template parameter, so that the standard kernel has
// no B-bar branches in its loops: on the host such branches keep the compiler from vectorizing
// the pointwise step across qx.
template <int D1D, int NBZ>
void ApplyTangentPAHexOrder(const int nelems,
                            const mfem::DofToQuad& maps,
                            const int* dof_map,
                            const double* jacobian,
                            const double* tangent,
                            const double* weights,
                            const double* nbar,
                            const bool transpose,
                            const double* x,
                            double* y) {
    if (nbar) {
        ApplyTangentPAHexKernel<D1D, D1D, NBZ, true>(nelems,
                                                     maps.B.Read(),
                                                     maps.G.Read(),
                                                     dof_map,
                                                     jacobian,
                                                     tangent,
                                                     weights,
                                                     nbar,
                                                     transpose,
                                                     x,
                                                     y);
    } else {
        ApplyTangentPAHexKernel<D1D, D1D, NBZ, false>(nelems,
                                                      maps.B.Read(),
                                                      maps.G.Read(),
                                                      dof_map,
                                                      jacobian,
                                                      tangent,
                                                      weights,
                                                      nullptr,
                                                      transpose,
                                                      x,
                                                      y);
    }
}

} // namespace

namespace exaconstit {
namespace kernel {

bool ApplyTangentPAHex(const mfem::FiniteElement& el,
                       const mfem::IntegrationRule& ir,
                       const int nelems,
                       const double* jacobian,
                       const double* tangent,
                       const double* nbar,
                       const bool transpose,
                       const double* x,
                       double* y) {
    const auto* tensor_el = dynamic_cast<const mfem::TensorBasisElement*>(&el);
    const int order = el.GetOrder();
    if (el.GetGeomType() != mfem::Geometry::CUBE || tensor_el == nullptr || order < 1 ||
        order > 2 || ir.GetNPoints() != (order + 1) * (order + 1) * (order + 1)) {
        return false;
    }
    const mfem::DofToQuad& maps = el.GetDofToQuad(ir, mfem::DofToQuad::TENSOR);
    const mfem::Array<int>& dof_map = tensor_el->GetDofMap();
    const int* d_dof_map = dof_map.Size() > 0 ? dof_map.Read() : nullptr;
    const double* weights = ir.GetWeights().Read();
    // Elements per block: blocks of 2 x 2 x 8 = 32 and 3 x 3 x 7 = 63 threads
    if (order == 1) {
        ApplyTangentPAHexOrder<2, 8>(
            nelems, maps, d_dof_map, jacobian, tangent, weights, nbar, transpose, x, y);
    } else {
        ApplyTangentPAHexOrder<3, 7>(
            nelems, maps, d_dof_map, jacobian, tangent, weights, nbar, transpose, x, y);
    }
    return true;
}

} // namespace kernel
} // namespace exaconstit
