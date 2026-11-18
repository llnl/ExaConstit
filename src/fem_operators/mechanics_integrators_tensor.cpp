// ExaNLFIntegrator: tensor-product (sum factorization) partial assembly kernels for hexahedra.

#include "fem_operators/mechanics_integrators_tensor.hpp"

#include "fem_operators/mechanics_integrators_kernels.hpp"
#include "utilities/mechanics_kernels.hpp"

#include "mfem.hpp"
#include "mfem/general/forall.hpp"

namespace {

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
// VoigtTangentAction, ReferenceStress (mechanics_integrators_kernels.hpp).
//
// Per element this costs O(p^4) operations instead of the O(p^6) of the general kernel
// (nodes x points). Only the (x, y) basis pairs that one of the three gradient components
// needs are kept: two after the x contraction (B, G), three after the y one (BB, GB, BG).
//
// One block of Q1D^3 threads per element, one thread per quadrature point, written with MFEM's
// kernel macros:
// - MFEM_SHARED arrays are shared by all threads of the block (GPU shared memory), so each
//   thread can read the intermediate results the others computed;
// - MFEM_FOREACH_THREAD(i, x, N) shares the loop i = 0, ..., N - 1 out among the threads along
//   x (likewise y, z);
// - MFEM_SYNC_THREAD waits until all threads of the block are there, needed before a thread
//   reads what other threads wrote.
// On the host the macros become plain loops, so the kernel runs as ordinary nested loops over
// one element at a time. (At order 1 a block has only 8 threads; packing several elements
// into one block would use the GPU better, a possible later improvement.)
//
// D1D: nodes per direction; Q1D: quadrature points per direction (the point index is
// qx + Q1D (qy + Q1D qz), the order of mfem::IntegrationRule on the cube). b1d, g1d: B and G,
// (Q1D, D1D) first index fastest (mfem::DofToQuad::TENSOR). dof_map: element node of each
// lexicographic node a = ax + D1D (ay + D1D az), nullptr if they are the same. Other layouts:
// see mechanics_integrators_kernels.hpp.
// -----------------------------------------------------------------------------
template <int D1D, int Q1D>
void ApplyTangentPAHexKernel(const int nelems,
                             const double* b1d,
                             const double* g1d,
                             const int* dof_map,
                             const double* jacobian,
                             const double* tangent,
                             const double* weights,
                             const bool transpose,
                             const double* x,
                             double* y) {
    constexpr int NNODES = D1D * D1D * D1D;
    constexpr int NQPTS = Q1D * Q1D * Q1D;
    mfem::forall_3D(nelems, Q1D, Q1D, Q1D, [=] MFEM_HOST_DEVICE(int i_elems) {
        MFEM_SHARED double B[Q1D][D1D];
        MFEM_SHARED double G[Q1D][D1D];
        // Element input, per component c, lexicographic node order
        MFEM_SHARED double X[3][D1D][D1D][D1D];
        // After one contraction: [c][B or G in x][az][ay][qx]; reused for the last transposed
        // contraction
        MFEM_SHARED double T1[3][2][D1D][D1D][Q1D];
        // After two contractions: [c][(B, B), (G, B), (B, G) in (x, y)][az][qy][qx]; reused for
        // the first transposed contraction
        MFEM_SHARED double T2[3][3][D1D][Q1D][Q1D];
        // Reference stress stress_ref[k][c] at every point
        MFEM_SHARED double S[3][3][Q1D][Q1D][Q1D];

        const double* x_e = x + 3 * NNODES * i_elems;
        double* y_e = y + 3 * NNODES * i_elems;

        if (MFEM_THREAD_ID(z) == 0) {
            MFEM_FOREACH_THREAD(d, y, D1D) {
                MFEM_FOREACH_THREAD(q, x, Q1D) {
                    B[q][d] = b1d[q + Q1D * d];
                    G[q][d] = g1d[q + Q1D * d];
                }
            }
        }
        MFEM_FOREACH_THREAD(az, z, D1D) {
            MFEM_FOREACH_THREAD(ay, y, D1D) {
                MFEM_FOREACH_THREAD(ax, x, D1D) {
                    const int lex = ax + D1D * (ay + D1D * az);
                    const int a = dof_map ? dof_map[lex] : lex;
                    for (int c = 0; c < 3; c++) {
                        X[c][az][ay][ax] = x_e[a + NNODES * c];
                    }
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Contract x
        MFEM_FOREACH_THREAD(az, z, D1D) {
            MFEM_FOREACH_THREAD(ay, y, D1D) {
                MFEM_FOREACH_THREAD(qx, x, Q1D) {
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

        // Contract y
        MFEM_FOREACH_THREAD(az, z, D1D) {
            MFEM_FOREACH_THREAD(qy, y, Q1D) {
                MFEM_FOREACH_THREAD(qx, x, Q1D) {
                    for (int c = 0; c < 3; c++) {
                        double bb = 0.0, gb = 0.0, bg = 0.0;
                        for (int ay = 0; ay < D1D; ay++) {
                            bb += B[qy][ay] * T1[c][0][az][ay][qx];
                            gb += B[qy][ay] * T1[c][1][az][ay][qx];
                            bg += G[qy][ay] * T1[c][0][az][ay][qx];
                        }
                        T2[c][0][az][qy][qx] = bb;
                        T2[c][1][az][qy][qx] = gb;
                        T2[c][2][az][qy][qx] = bg;
                    }
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Contract z and apply the tangent at each point
        MFEM_FOREACH_THREAD(qz, z, Q1D) {
            MFEM_FOREACH_THREAD(qy, y, Q1D) {
                MFEM_FOREACH_THREAD(qx, x, Q1D) {
                    double grad_ref[3][3];
                    for (int c = 0; c < 3; c++) {
                        double dx = 0.0, dy = 0.0, dz = 0.0;
                        for (int az = 0; az < D1D; az++) {
                            dx += B[qz][az] * T2[c][1][az][qy][qx];
                            dy += B[qz][az] * T2[c][2][az][qy][qx];
                            dz += G[qz][az] * T2[c][0][az][qy][qx];
                        }
                        grad_ref[0][c] = dx;
                        grad_ref[1][c] = dy;
                        grad_ref[2][c] = dz;
                    }
                    const int q = qx + Q1D * (qy + Q1D * qz);
                    const int qpt = q + NQPTS * i_elems;
                    double adj[9];
                    const double detJ = exaconstit::kernel::Adjugate3D(jacobian + 9 * qpt, adj);
                    double vgrad[3][3], stress[3][3], stress_ref[3][3];
                    exaconstit::kernel::ScaledVelocityGradient(grad_ref, adj, vgrad);
                    exaconstit::kernel::VoigtTangentAction(
                        tangent + 36 * qpt, vgrad, weights[q] / detJ, transpose, stress);
                    exaconstit::kernel::ReferenceStress(adj, stress, stress_ref);
                    for (int k = 0; k < 3; k++) {
                        for (int c = 0; c < 3; c++) {
                            S[k][c][qz][qy][qx] = stress_ref[k][c];
                        }
                    }
                }
            }
        }
        MFEM_SYNC_THREAD;

        // Transposed contractions: z
        MFEM_FOREACH_THREAD(az, z, D1D) {
            MFEM_FOREACH_THREAD(qy, y, Q1D) {
                MFEM_FOREACH_THREAD(qx, x, Q1D) {
                    for (int c = 0; c < 3; c++) {
                        double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                        for (int qz = 0; qz < Q1D; qz++) {
                            s0 += B[qz][az] * S[0][c][qz][qy][qx];
                            s1 += B[qz][az] * S[1][c][qz][qy][qx];
                            s2 += G[qz][az] * S[2][c][qz][qy][qx];
                        }
                        T2[c][0][az][qy][qx] = s0;
                        T2[c][1][az][qy][qx] = s1;
                        T2[c][2][az][qy][qx] = s2;
                    }
                }
            }
        }
        MFEM_SYNC_THREAD;

        // y: T1[c][0] goes on with G in x (the d/dxi_x term), T1[c][1] with B in x
        MFEM_FOREACH_THREAD(az, z, D1D) {
            MFEM_FOREACH_THREAD(ay, y, D1D) {
                MFEM_FOREACH_THREAD(qx, x, Q1D) {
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

        // x, and add into the element's output
        MFEM_FOREACH_THREAD(az, z, D1D) {
            MFEM_FOREACH_THREAD(ay, y, D1D) {
                MFEM_FOREACH_THREAD(ax, x, D1D) {
                    const int lex = ax + D1D * (ay + D1D * az);
                    const int a = dof_map ? dof_map[lex] : lex;
                    for (int c = 0; c < 3; c++) {
                        double sum = 0.0;
                        for (int qx = 0; qx < Q1D; qx++) {
                            sum += G[qx][ax] * T1[c][0][az][ay][qx] +
                                   B[qx][ax] * T1[c][1][az][ay][qx];
                        }
                        y_e[a + NNODES * c] += sum;
                    }
                }
            }
        }
    });
}

} // namespace

namespace exaconstit {
namespace kernel {

bool ApplyTangentPAHex(const mfem::FiniteElement& el,
                       const mfem::IntegrationRule& ir,
                       const int nelems,
                       const double* jacobian,
                       const double* tangent,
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
    if (order == 1) {
        ApplyTangentPAHexKernel<2, 2>(nelems,
                                      maps.B.Read(),
                                      maps.G.Read(),
                                      d_dof_map,
                                      jacobian,
                                      tangent,
                                      weights,
                                      transpose,
                                      x,
                                      y);
    } else {
        ApplyTangentPAHexKernel<3, 3>(nelems,
                                      maps.B.Read(),
                                      maps.G.Read(),
                                      d_dof_map,
                                      jacobian,
                                      tangent,
                                      weights,
                                      transpose,
                                      x,
                                      y);
    }
    return true;
}

} // namespace kernel
} // namespace exaconstit
