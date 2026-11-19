#pragma once

/**
 * @file mechanics_integrators_kernels.hpp
 * @brief Quadrature point operations of the integrators' PA and EA kernels
 *
 * The tangent stiffness of an element is K_e = sum_q w_q det(J_q) B_q^T C_q B_q. Its action on
 * an element vector x_e is applied one quadrature point at a time:
 *
 *   1. ReferenceGradient:        G(k, c) = sum_a dN_a/dxi_k x_e(a, c)
 *   2. ScaledVelocityGradient:   L(c, j) = sum_k G(k, c) adj(J)(k, j)  (det(J) dx_c/dx_j)
 *   3. VoigtTangentAction:       S = w / det(J) * C : L, a symmetric 3x3 matrix
 *   4. ReferenceStress:          T(k, c) = sum_j adj(J)(k, j) S(j, c)
 *   5. AddReferenceGradientTranspose: y_e(a, c) += sum_k dN_a/dxi_k T(k, c)
 *
 * which is y_e = K_e x_e, since the two adjugates and the 1/det(J) give the factor
 * w det(J) of physical gradients. Steps 1, 2, 4 and 5 are the same for K_e^T; only step 3
 * uses C^T.
 *
 * The element assembly (EA) and the diagonal build K_e itself, one 3x3 block per pair of a
 * test node a and a trial node b. With the det(J)-scaled physical gradients
 * g_a = ScaledShapeGradient(a) and g_b, at each point
 *
 *   K_e(a, c; b, d) += w / det(J) * sum_{u,v} b_a,c[u] C_voigt(u, v) b_b,d[v]
 *
 * where b_a,c is the Voigt strain of a unit motion of node a in direction c (g_a[l] in slot
 * VoigtIndex(c, l)). It is computed in two steps so that the work on the test node is shared
 * by all trial nodes: TestNodeTangent contracts the tangent with b_a,c (once per test node),
 * and AddTangentBlock with b_b,d (once per pair). For the B-bar integrator both strains get
 * the BBarShift of their node in the normal slots.
 *
 * The material tangent C is stored as the 6x6 matrix of the tangent_stiffness quadrature
 * function (Voigt order xx, yy, zz, yz, xz, xy, engineering shear strains), not as the 81
 * components of the 4th order tensor: C_ijkl has the minor symmetries C_ijkl = C_jikl = C_ijlk,
 * so C : L depends only on the 6 strain components of L and is a symmetric matrix, and the 81
 * components of C hold only 36 independent values.
 *
 * Layouts (column-major, first index fastest), see also the element geometry group of
 * utilities/mechanics_kernels.hpp:
 *  - Reference shape derivatives at one point:  dshape[a + nnodes k] = dN_a / dxi_k
 *  - Element vector:                            x_e[a + nnodes c] = component c at node a
 *  - Adjugate at one point:                     adj[3 k + j] = adj(J)(k, j), row-major
 *  - Tangent at one point:                      tangent[i + 6 j] = C_voigt(i, j)
 *
 * The kernels of mechanics_integrators_pa.cpp and _ea.cpp store all elements and points one
 * after the other: dshape (nnodes, 3, nqpts), jacobian (3, 3, nqpts, nelems), tangent
 * (6, 6, nqpts, nelems), E-vectors (nnodes, 3, nelems), and the EA matrices
 * (ndofs, ndofs, nelems) with ndofs = 3 nnodes and the trial (column) index fastest.
 * All functions are 3D only.
 */

#include "mfem/config/tconfig.hpp"
#include "mfem/general/forall.hpp"

#include "RAJA/RAJA.hpp"

#include <array>
#include <cstddef>

namespace exaconstit {
namespace kernel {

/**
 * @brief RAJA view of an array in the column-major layouts above (first index fastest).
 *
 * @tparam T entry type (const for read-only views)
 * @tparam Sizes integer types of the extents
 * @param data first entry
 * @param sizes extent of each index, first index first
 * @return a view with RAJA::Index_type offsets (64-bit, so large E-vectors and EA matrices
 *         index safely), the first index the stride-one one
 */
template <typename T, typename... Sizes>
RAJA::View<T, RAJA::Layout<sizeof...(Sizes), RAJA::Index_type, 0>> ColumnMajorView(T* data,
                                                                                   Sizes... sizes) {
    constexpr std::size_t rank = sizeof...(Sizes);
    std::array<RAJA::idx_t, rank> perm;
    for (std::size_t i = 0; i < rank; i++) {
        perm[i] = static_cast<RAJA::idx_t>(rank - 1 - i);
    }
    return RAJA::View<T, RAJA::Layout<rank, RAJA::Index_type, 0>>(
        data,
        RAJA::make_permuted_layout(
            std::array<RAJA::Index_type, rank>{{static_cast<RAJA::Index_type>(sizes)...}}, perm));
}

/**
 * @brief Slots of a per-thread array in the block-batched kernels.
 *
 * @details In ApplyTangentPAHexKernel (mechanics_integrators_tensor.cpp) and
 * ApplyTangentPABatchedKernel (mechanics_integrators_pa.cpp) each GPU thread owns one item of
 * an element (a column of points, a node) and keeps its data in registers: one slot. On the
 * host the MFEM_FOREACH_THREAD loops visit all N items of an element in turn, so the arrays
 * hold all of them, with the item index last so that the compiler can vectorize the loops over
 * the items. The value is fixed per compilation pass: the device pass of the CUDA / HIP
 * compiler (__CUDA_ARCH__, __HIP_DEVICE_COMPILE__) gives 1, the host pass, used by the CPU
 * backends, N. The same device / host split as the register tensors of mfem/fem/kernels.hpp.
 *
 * @tparam N number of items of an element (columns of points, nodes)
 */
template <int N>
MFEM_HOST_DEVICE constexpr int ThreadSlots() {
#if (defined(MFEM_USE_CUDA) && defined(__CUDA_ARCH__)) || \
    (defined(MFEM_USE_HIP) && defined(__HIP_DEVICE_COMPILE__))
    return 1;
#else
    return N;
#endif
}

/**
 * @brief Where a PA tangent kernel reads its element input and puts its element output.
 *
 * @details Two modes, chosen by the caller (ApplyTangent or ApplyTangentRestricted in
 * mechanics_integrators_pa.cpp):
 * - EVECTOR: the MFEM PA interface, input E-vector x_e(a, c, e), output y_e(a, c, e) += value;
 * - GATHER_SCATTER (host backends only): input gathered from the L-vector through the element
 *   restriction's gather map, output added into the L-vector; the elements run one after the
 *   other, so each L-vector entry sums its element contributions in element order, as
 *   ElementRestriction::MultTranspose does.
 * Element node a of element e is L-vector dof gather_map(a, e) (negative values: -1 - dof,
 * with a sign change). Each kernel reads every element input entry and writes every element
 * output entry once.
 */
struct ElementIO {
    enum class Mode { EVECTOR, GATHER_SCATTER };
    using View2 = RAJA::View<const double, RAJA::Layout<2, RAJA::Index_type, 0>>;
    using View3 = RAJA::View<const double, RAJA::Layout<3, RAJA::Index_type, 0>>;
    using OutView2 = RAJA::View<double, RAJA::Layout<2, RAJA::Index_type, 0>>;
    using OutView3 = RAJA::View<double, RAJA::Layout<3, RAJA::Index_type, 0>>;
    using MapView = RAJA::View<const int, RAJA::Layout<2, RAJA::Index_type, 0>>;

    Mode mode;
    View3 x_e;          ///< EVECTOR input (nnodes, 3, nelems)
    OutView3 y_e;       ///< EVECTOR output (nnodes, 3, nelems)
    View2 x_l;          ///< GATHER_SCATTER input L-vector, (ndofs, 3) or (3, ndofs) when byvdim
    OutView2 y_l;       ///< GATHER_SCATTER output L-vector, same layout as x_l
    MapView gather_map; ///< (nnodes, nelems)
    bool byvdim;        ///< L-vectors ordered by vector dimension

    /// L-vector dof of node a of element e and its sign
    MFEM_HOST_DEVICE inline int Dof(const int a, const int e, double& sign) const {
        const int g = gather_map(a, e);
        sign = (g >= 0) ? 1.0 : -1.0;
        return (g >= 0) ? g : -1 - g;
    }
    /// Component c of the element input at node a of element e
    MFEM_HOST_DEVICE inline double Input(const int a, const int c, const int e) const {
        if (mode == Mode::EVECTOR) {
            return x_e(a, c, e);
        }
        double sign;
        const int l = Dof(a, e, sign);
        return sign * (byvdim ? x_l(c, l) : x_l(l, c));
    }
    /// Put value, component c of the element output at node a of element e
    MFEM_HOST_DEVICE inline void
    Output(const int a, const int c, const int e, const double value) const {
        if (mode == Mode::EVECTOR) {
            y_e(a, c, e) += value;
        } else {
            double sign;
            const int l = Dof(a, e, sign);
            (byvdim ? y_l(c, l) : y_l(l, c)) += sign * value;
        }
    }
};

/**
 * @brief Voigt index of the symmetric pair (i, j): xx, yy, zz, yz, xz, xy = 0, ..., 5
 */
MFEM_HOST_DEVICE constexpr int VoigtIndex(const int i, const int j) {
    return (i == j) ? i : 6 - i - j;
}

/**
 * @brief Gradient of an element vector in reference coordinates at one quadrature point.
 *
 * @param nnodes number of element nodes
 * @param dshape reference shape derivatives at the point
 * @param x_e element vector
 * @param[out] grad_ref grad_ref[k][c] = sum_a dN_a/dxi_k x_e(a, c)
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void ReferenceGradient(const int nnodes,
                                                                  const double* dshape,
                                                                  const double* x_e,
                                                                  double grad_ref[3][3]) {
    for (int k = 0; k < 3; k++) {
        for (int c = 0; c < 3; c++) {
            double sum = 0.0;
            for (int a = 0; a < nnodes; a++) {
                sum += dshape[a + nnodes * k] * x_e[a + nnodes * c];
            }
            grad_ref[k][c] = sum;
        }
    }
}

/**
 * @brief Velocity gradient in physical coordinates, times det(J), at one quadrature point.
 *
 * @param grad_ref gradient in reference coordinates (ReferenceGradient)
 * @param adj adjugate of the Jacobian at the point
 * @param[out] vgrad vgrad[c][j] = sum_k grad_ref[k][c] adj(J)(k, j) = det(J) dx_c / dx_j
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
ScaledVelocityGradient(const double grad_ref[3][3], const double* adj, double vgrad[3][3]) {
    for (int c = 0; c < 3; c++) {
        for (int j = 0; j < 3; j++) {
            vgrad[c][j] = grad_ref[0][c] * adj[j] + grad_ref[1][c] * adj[3 + j] +
                          grad_ref[2][c] * adj[6 + j];
        }
    }
}

/**
 * @brief Apply the 6x6 Voigt tangent (or its transpose) at one quadrature point to a velocity
 * gradient.
 *
 * @tparam TRANSPOSE apply C^T instead of C
 * @param tangent tangent at the point (tangent_stiffness layout)
 * @param vgrad velocity gradient (any scaling, e.g. from ScaledVelocityGradient)
 * @param scale factor applied to the result
 * @param[out] stress the symmetric 3x3 matrix scale * C : vgrad
 *
 * @details The strain components are e = (L_xx, L_yy, L_zz, L_yz + L_zy, L_xz + L_zx,
 * L_xy + L_yx) and s = scale * C e: 36 multiplications instead of the 81 of the full tensor.
 * s holds the stress tensor components (no factor 2 on the shear terms), so stress(i, j) =
 * s[VoigtIndex(i, j)]. TRANSPOSE is a template parameter so that the offsets are constants once
 * the loops are unrolled (GPUs) and the kernels' loops over points have no branch (so that the
 * compiler can vectorize them on the host).
 */
template <bool TRANSPOSE>
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void VoigtTangentAction(const double* tangent,
                                                                   const double vgrad[3][3],
                                                                   const double scale,
                                                                   double stress[3][3]) {
    const double strain[6] = {vgrad[0][0],
                              vgrad[1][1],
                              vgrad[2][2],
                              vgrad[1][2] + vgrad[2][1],
                              vgrad[0][2] + vgrad[2][0],
                              vgrad[0][1] + vgrad[1][0]};
    // C(i, j) is tangent[i + 6 j]; C^T(i, j) is tangent[j + 6 i]
    double s[6];
    for (int i = 0; i < 6; i++) {
        double sum = 0.0;
        for (int j = 0; j < 6; j++) {
            sum += tangent[TRANSPOSE ? j + 6 * i : i + 6 * j] * strain[j];
        }
        s[i] = scale * sum;
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            stress[i][j] = s[VoigtIndex(i, j)];
        }
    }
}

/**
 * @brief VoigtTangentAction with the transpose chosen at run time (for the general kernels).
 *
 * @param transpose apply C^T instead of C
 *
 * @details The other parameters are as in VoigtTangentAction<TRANSPOSE>.
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void VoigtTangentAction(const double* tangent,
                                                                   const double vgrad[3][3],
                                                                   const double scale,
                                                                   const bool transpose,
                                                                   double stress[3][3]) {
    if (transpose) {
        VoigtTangentAction<true>(tangent, vgrad, scale, stress);
    } else {
        VoigtTangentAction<false>(tangent, vgrad, scale, stress);
    }
}

/**
 * @brief Map a physical "stress" back to reference coordinates at one quadrature point.
 *
 * @param adj adjugate of the Jacobian at the point
 * @param stress symmetric 3x3 matrix (VoigtTangentAction)
 * @param[out] stress_ref stress_ref[k][c] = sum_j adj(J)(k, j) stress[j][c]
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
ReferenceStress(const double* adj, const double stress[3][3], double stress_ref[3][3]) {
    for (int k = 0; k < 3; k++) {
        for (int c = 0; c < 3; c++) {
            stress_ref[k][c] = adj[3 * k] * stress[0][c] + adj[3 * k + 1] * stress[1][c] +
                               adj[3 * k + 2] * stress[2][c];
        }
    }
}

/**
 * @brief Remove the pressure from a symmetric 3x3 matrix, for the B-bar test side.
 *
 * @param[in,out] stress symmetric 3x3 matrix (VoigtTangentAction), replaced by its deviator
 * @return the pressure p = tr(stress) / 3
 *
 * @details The B-bar test side B̄^T S = B^T dev(S) + Nbar tr(S) / 3 applies the point's
 * gradients to the deviator and the element-averaged ones to p.
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE double DeviatoricStress(double stress[3][3]) {
    const double pressure = (stress[0][0] + stress[1][1] + stress[2][2]) / 3.0;
    for (int i = 0; i < 3; i++) {
        stress[i][i] -= pressure;
    }
    return pressure;
}

/**
 * @brief Add the action of the transposed reference gradient at one quadrature point.
 *
 * @param nnodes number of element nodes
 * @param dshape reference shape derivatives at the point
 * @param stress_ref stress in reference coordinates (ReferenceStress)
 * @param[in,out] y_e element vector, y_e(a, c) += sum_k dN_a/dxi_k stress_ref[k][c]
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void AddReferenceGradientTranspose(
    const int nnodes, const double* dshape, const double stress_ref[3][3], double* y_e) {
    for (int c = 0; c < 3; c++) {
        for (int a = 0; a < nnodes; a++) {
            y_e[a + nnodes * c] += dshape[a] * stress_ref[0][c] +
                                   dshape[a + nnodes] * stress_ref[1][c] +
                                   dshape[a + 2 * nnodes] * stress_ref[2][c];
        }
    }
}

/**
 * @brief Physical gradient of one shape function, times det(J), at one quadrature point.
 *
 * @param nnodes number of element nodes
 * @param a node of the shape function
 * @param dshape reference shape derivatives at the point
 * @param adj adjugate of the Jacobian at the point
 * @param[out] grad_a grad_a[j] = sum_k dN_a/dxi_k adj(J)(k, j) = det(J) dN_a / dx_j
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void ScaledShapeGradient(
    const int nnodes, const int a, const double* dshape, const double* adj, double grad_a[3]) {
    for (int j = 0; j < 3; j++) {
        grad_a[j] = dshape[a] * adj[j] + dshape[a + nnodes] * adj[3 + j] +
                    dshape[a + 2 * nnodes] * adj[6 + j];
    }
}

/**
 * @brief B-bar shift of a node's strain rows at one quadrature point.
 *
 * @param nnodes number of element nodes
 * @param a node
 * @param nbar_e element-averaged physical shape gradients of the element for the B-bar
 *        integrator, nbar_e[a + nnodes k] = dNbar_a/dx_k (see the B-bar group of
 *        utilities/mechanics_kernels.hpp), or nullptr for the standard integrator
 * @param detJ det(J) at the point
 * @param grad_a ScaledShapeGradient of the node
 * @param[out] shift shift[c] = (det(J) dNbar_a/dx_c - grad_a[c]) / 3, zero without B-bar
 *
 * @details The B-bar strain of a unit motion of node a in direction c replaces the
 * volumetric part tr(L) / 3 = dN_a/dx_c / 3 of the standard strain with the element average
 * dNbar_a/dx_c / 3, i.e. adds shift[c] / det(J) to the three normal strains (Hughes 1980).
 * The B-bar test side B̄^T sigma likewise adds shift[c] / det(J) tr(sigma) to component c.
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void BBarShift(const int nnodes,
                                                          const int a,
                                                          const double* nbar_e,
                                                          const double detJ,
                                                          const double grad_a[3],
                                                          double shift[3]) {
    for (int c = 0; c < 3; c++) {
        shift[c] = nbar_e ? (detJ * nbar_e[a + nnodes * c] - grad_a[c]) / 3.0 : 0.0;
    }
}

/**
 * @brief Tangent of one test node at one quadrature point, contracted with the test side.
 *
 * @param tangent tangent at the point (tangent_stiffness layout)
 * @param grad_a ScaledShapeGradient of the test node
 * @tparam BBAR false for the standard integrator: shift_a is not used
 * @param shift_a BBarShift of the test node (used only with BBAR)
 * @param scale w / det(J) at the point
 * @param[out] node_tangent node_tangent[c][v] = scale * sum_u b_a,c[u] C_voigt(u, v), where
 *        b_a,c is the (det(J)-scaled) Voigt strain of a unit motion of the test node in
 *        direction c: grad_a[l] in slot VoigtIndex(c, l), plus shift_a[c] in the three
 *        normal slots
 *
 * @details With the trial node's strain b_b,d, the 3x3 block of K_e is
 * block[c][d] = sum_v node_tangent[c][v] b_b,d[v] (AddTangentBlock).
 */
template <bool BBAR = true>
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void TestNodeTangent(const double* tangent,
                                                                const double grad_a[3],
                                                                const double shift_a[3],
                                                                const double scale,
                                                                double node_tangent[3][6]) {
    for (int c = 0; c < 3; c++) {
        for (int v = 0; v < 6; v++) {
            const double* column = tangent + 6 * v;
            double sum = grad_a[0] * column[VoigtIndex(c, 0)] +
                         grad_a[1] * column[VoigtIndex(c, 1)] +
                         grad_a[2] * column[VoigtIndex(c, 2)];
            if constexpr (BBAR) {
                sum += shift_a[c] * (column[0] + column[1] + column[2]);
            }
            node_tangent[c][v] = scale * sum;
        }
    }
}

/**
 * @brief Add the 3x3 tangent stiffness block of a test and a trial node at one quadrature
 * point.
 *
 * @param node_tangent TestNodeTangent of the test node at the point
 * @param grad_b ScaledShapeGradient of the trial node
 * @tparam BBAR false for the standard integrator: shift_b is not used
 * @param shift_b BBarShift of the trial node (used only with BBAR)
 * @param[in,out] block block[c][d] += sum_v node_tangent[c][v] b_b,d[v]: row (test node,
 *        component c), column (trial node, component d) of K_e, with b_b,d the strain of
 *        TestNodeTangent for the trial node
 */
template <bool BBAR = true>
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void AddTangentBlock(const double node_tangent[3][6],
                                                                const double grad_b[3],
                                                                const double shift_b[3],
                                                                double block[3][3]) {
    for (int c = 0; c < 3; c++) {
        const double normal_sum = node_tangent[c][0] + node_tangent[c][1] + node_tangent[c][2];
        for (int d = 0; d < 3; d++) {
            double sum = node_tangent[c][VoigtIndex(d, 0)] * grad_b[0] +
                         node_tangent[c][VoigtIndex(d, 1)] * grad_b[1] +
                         node_tangent[c][VoigtIndex(d, 2)] * grad_b[2];
            if constexpr (BBAR) {
                sum += shift_b[d] * normal_sum;
            }
            block[c][d] += sum;
        }
    }
}

} // namespace kernel
} // namespace exaconstit
