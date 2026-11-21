#pragma once

/**
 * @file mechanics_integrators_kernels.hpp
 * @brief Quadrature point operations shared by the integrators' PA and EA kernels
 *
 * @details
 * **Notation.** An element has nodes a = 0, ..., nnodes - 1 with shape functions N_a(xi) of
 * the reference coordinates xi. At a quadrature point q with weight w_q, J = dx/dxi is the
 * Jacobian of the element map (J(j, k) = dx_j/dxi_k), det(J) its determinant and
 * adj(J) = det(J) J^-1 its adjugate. The velocity in the element is u(x) = sum_a N_a v_e(a, .),
 * where v_e(a, c) is component c of the velocity of node a (the element vector).
 *
 * **Physical gradients without inverses.** Since J^-1 = adj(J) / det(J),
 *
 *   dN_a/dx_j = sum_k dN_a/dxi_k J^-1(k, j) = (1 / det(J)) sum_k dN_a/dxi_k adj(J)(k, j),
 *
 * so the kernels work with det(J)-scaled gradients, which need no division:
 *
 *   g_a(j)  = det(J) dN_a/dx_j = sum_k dN_a/dxi_k adj(J)(k, j)       (ScaledShapeGradient)
 *   L~(c, j) = det(J) du_c/dx_j = sum_a v_e(a, c) g_a(j)                (ScaledVelocityGradient)
 *
 * **Tangent stiffness action.** The tangent stiffness of an element is
 *
 *   K_e = sum_q w_q det(J_q) B_q^T C_q B_q,
 *
 * where B_q maps the element velocities to the 6 Voigt components of the symmetric velocity
 * gradient at the point, and C_q is the material tangent there. Its action y_e = K_e v_e is,
 * entry by entry,
 *
 *   y_e(a, c) = sum_q w_q det(J) sum_j dN_a/dx_j S(j, c),   S = C : L   (L = du/dx).
 *
 * With dN_a/dx_j = g_a(j) / det(J) and L = L~ / det(J), the three factors of det(J) reduce to
 * one division: y_e(a, c) = sum_q sum_k dN_a/dxi_k T(k, c) with T = adj(J) (w / det(J)) C : L~.
 * The kernels compute it one point at a time in five steps:
 *
 *   1. ReferenceGradient:             G(k, c) = sum_a dN_a/dxi_k v_e(a, c)
 *   2. ScaledVelocityGradient:        L~(c, j) = sum_k G(k, c) adj(J)(k, j)
 *   3. VoigtTangentAction:            S~ = (w / det(J)) C : L~, a symmetric 3x3 matrix
 *   4. ReferenceStress:               T(k, c) = sum_j adj(J)(k, j) S~(j, c)
 *   5. AddReferenceGradientTranspose: y_e(a, c) += sum_k dN_a/dxi_k T(k, c)
 *
 * Steps 1, 2, 4 and 5 are the same for K_e^T = sum_q w_q det(J_q) B_q^T C_q^T B_q; only step 3
 * uses C^T.
 *
 * **The 6x6 Voigt tangent.** C is stored as the 6x6 matrix of the tangent_stiffness quadrature
 * function, C_voigt(v(i, j), v(k, l)) = C_ijkl with the Voigt index v (VoigtIndex: xx, yy,
 * zz, yz, xz, xy = 0, ..., 5), not as the 81 components of the 4th order tensor. The material
 * models fill it that way. C has the minor symmetries C_ijkl = C_jikl = C_ijlk, so
 *
 *   (C : L)(i, j) = sum_kl C_ijkl L_kl = sum_k C_ijkk L_kk + sum_{k<l} C_ijkl (L_kl + L_lk)
 *                = sum_v C_voigt(v(i, j), v) e_v,
 *
 * with the engineering strain components e = (L_xx, L_yy, L_zz, L_yz + L_zy, L_xz + L_zx,
 * L_xy + L_yx). C : L is therefore symmetric, depends only on these 6 numbers, and costs 36
 * multiplications instead of 81.
 *
 * **Element assembly.** The element assembly (EA) and the diagonal build K_e itself, one 3x3
 * block per pair of a test node a and a trial node b. With b_a,c the (det(J)-scaled) Voigt
 * strain of a unit velocity of node a in direction c, which holds g_a(l) in slot
 * VoigtIndex(c, l), each point adds
 *
 *   K_e(a, c; b, d) += (w / det(J)) sum_{u,v} b_a,c[u] C_voigt(u, v) b_b,d[v].
 *
 * This is done in two steps so that the work on the test node is shared by all trial nodes:
 * TestNodeTangent contracts the tangent with b_a,c (once per test node), and AddTangentBlock
 * with b_b,d (once per pair of nodes). For the B-bar integrator both strains get the BBarShift
 * of their node in the normal slots.
 *
 * **Layouts.** The per-point helpers take MFEM views (mfem::DeviceTensor) of one element at one
 * point, first index fastest:
 *  - reference shape derivatives dshape(a, k) = dN_a/dxi_k, a (nnodes, 3) view;
 *  - element vectors v_e(a, c), (nnodes, 3) views;
 *  - the adjugate adj[k][j] = adj(J)(k, j) of exaconstit::kernel::Adjugate3D;
 *  - the tangent at the point, tangent[i + 6 j] = C_voigt(i, j).
 * The kernels of mechanics_integrators_pa.cpp and _ea.cpp store all elements and points one
 * after the other (see also the element geometry group of utilities/mechanics_kernels.hpp):
 * dshape (nnodes, 3, nqpts), jacobian (3, 3, nqpts, nelems), tangent (6, 6, nqpts, nelems),
 * E-vectors (nnodes, 3, nelems), and the EA matrices (ndofs, ndofs, nelems) with
 * ndofs = 3 nnodes and the trial (column) index fastest. All functions are 3D only.
 *
 * **Block-batched GPU kernels.** ApplyTangentPABatchedKernel (mechanics_integrators_pa.cpp)
 * and ApplyTangentPAHexKernel (mechanics_integrators_tensor.cpp) are written with MFEM's
 * kernel macros (mfem/general/forall.hpp): mfem::forall_2D_batch runs a block of threads per
 * group of elements, MFEM_THREAD_ID(z) is the element of the block, MFEM_FOREACH_THREAD(i, x, n)
 * a loop over i = 0, ..., n - 1 spread over the x threads, MFEM_SHARED memory shared by the
 * threads of a block, and MFEM_SYNC_THREAD a barrier. On the host the same code runs as plain
 * loops, one element at a time, with each MFEM_FOREACH_THREAD a full loop (see ThreadSlots).
 */

#include "utilities/mechanics_kernels.hpp"

#include "mfem/config/tconfig.hpp"
#include "mfem/general/forall.hpp"
#include "mfem/linalg/dtensor.hpp"

#include "RAJA/RAJA.hpp"

#include <array>
#include <cstddef>
#include <type_traits>

namespace exaconstit {
namespace kernel {

/**
 * @brief Type of a RAJA view of rank @p Rank in the column-major layouts above.
 *
 * @tparam T Entry type (const for read-only views)
 * @tparam Rank Number of indices
 */
template <typename T, int Rank>
using ColumnMajorViewType = RAJA::View<T, RAJA::Layout<Rank, RAJA::Index_type, 0>>;

/**
 * @brief RAJA view of an array in the column-major layouts above (first index fastest).
 *
 * @tparam T Entry type (const for read-only views)
 * @tparam Sizes Integer types of the extents
 * @param data First entry
 * @param sizes Extent of each index, first index first
 * @return A view with RAJA::Index_type offsets (64-bit, so that large E-vectors and EA matrices
 *         index safely), whose first index is the stride-one one
 */
template <typename T, typename... Sizes>
ColumnMajorViewType<T, sizeof...(Sizes)> ColumnMajorView(T* data, Sizes... sizes) {
    constexpr std::size_t rank = sizeof...(Sizes);
    std::array<RAJA::idx_t, rank> perm;
    for (std::size_t i = 0; i < rank; i++) {
        perm[i] = static_cast<RAJA::idx_t>(rank - 1 - i);
    }
    return ColumnMajorViewType<T, rank>(
        data,
        RAJA::make_permuted_layout(
            std::array<RAJA::Index_type, rank>{{static_cast<RAJA::Index_type>(sizes)...}}, perm));
}

/**
 * @brief Number of slots of a per-thread array in the block-batched kernels.
 *
 * @tparam N Number of items of an element (columns of points, nodes)
 * @return 1 in the device pass of the CUDA / HIP compiler, N in the host pass
 *
 * @details In ApplyTangentPAHexKernel and ApplyTangentPABatchedKernel each GPU thread owns one
 * item of an element (a column of points, a node) and keeps its data in registers: one slot.
 * On the host the MFEM_FOREACH_THREAD loops visit all N items of an element in turn, so the
 * arrays hold all of them, with the item index last so that the compiler can vectorize the
 * loops over the items. The device pass (__CUDA_ARCH__, __HIP_DEVICE_COMPILE__) gives 1, the
 * host pass, used by the CPU backends, gives N: the same device / host split as the register
 * tensors of mfem/fem/kernels.hpp.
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
 * @brief Slot of item @p i in an array of ThreadSlots<N>() slots.
 *
 * @tparam N Number of items of an element
 * @param i Item of the calling thread
 * @return 0 on a GPU, where each thread has its own single slot; @p i on the host
 */
template <int N>
MFEM_HOST_DEVICE constexpr int ThreadSlot(const int i) {
    return ThreadSlots<N>() == 1 ? 0 : i;
}

/**
 * @brief Call @p f with a compile-time constant of the value of @p b.
 *
 * @param b Value to turn into a template argument
 * @param f Generic callable, called as f(std::true_type{}) or f(std::false_type{})
 * @return The result of @p f
 *
 * @details Used to select a kernel template from run-time flags, e.g. B-bar and the transpose:
 * `DispatchBool(transpose, [&](auto tr) { return Kernel<decltype(tr)::value>(...); })`.
 */
template <typename F>
decltype(auto) DispatchBool(const bool b, F&& f) {
    if (b) {
        return f(std::true_type{});
    }
    return f(std::false_type{});
}

/**
 * @brief Where a PA tangent kernel reads its element input and puts its element output.
 *
 * @details Built with EVector() or GatherScatter(); the views of the other mode are empty.
 * - EVECTOR: the MFEM PA interface. The input is an E-vector x_e(a, c, e) and the output is
 *   added into an E-vector, y_e(a, c, e) += value.
 * - GATHER_SCATTER (host backends only): the input is gathered from the L-vector x_l through
 *   the element restriction's gather map, and the output is added into the L-vector y_l. The
 *   elements run one after the other, so each L-vector entry sums its element contributions in
 *   element order, as ElementRestriction::MultTranspose does.
 * Node a of element e is L-vector dof gather_map(a, e). The gather map stores a dof whose
 * orientation is opposite to the element's as -1 - dof, and its values change sign. Each
 * kernel reads every element input entry and writes every element output entry once.
 */
struct ElementIO {
    enum class Mode { EVECTOR, GATHER_SCATTER };

    Mode mode;
    ColumnMajorViewType<const double, 3> x_e; ///< EVECTOR input E-vector (nnodes, 3, nelems)
    ColumnMajorViewType<double, 3> y_e;       ///< EVECTOR output E-vector (nnodes, 3, nelems)
    /// GATHER_SCATTER input L-vector, (ndofs, 3), or (3, ndofs) when ordered by vdim
    ColumnMajorViewType<const double, 2> x_l;
    ColumnMajorViewType<double, 2> y_l;           ///< GATHER_SCATTER output L-vector, as x_l
    ColumnMajorViewType<const int, 2> gather_map; ///< GATHER_SCATTER map (nnodes, nelems)
    bool by_vdim;                                  ///< L-vectors ordered by vector dimension

    /**
     * @brief Input and output through E-vectors.
     * @param nnodes Nodes per element
     * @param nelems Number of elements
     * @param x Input E-vector
     * @param y Output E-vector, added to
     */
    static ElementIO EVector(const int nnodes, const int nelems, const double* x, double* y) {
        return {Mode::EVECTOR,
                ColumnMajorView(x, nnodes, 3, nelems),
                ColumnMajorView(y, nnodes, 3, nelems),
                ColumnMajorView(static_cast<const double*>(nullptr), 0, 0),
                ColumnMajorView(static_cast<double*>(nullptr), 0, 0),
                ColumnMajorView(static_cast<const int*>(nullptr), 0, 0),
                false};
    }

    /**
     * @brief Input gathered from and output added into L-vectors (host backends only).
     * @param nnodes Nodes per element
     * @param nelems Number of elements
     * @param ndofs Scalar dofs (nodes) of the L-vectors
     * @param by_vdim Whether the L-vectors are ordered by vector dimension
     * @param gather_map ElementRestriction::GatherMap() of the space
     * @param x Input L-vector
     * @param y Output L-vector, added to
     */
    static ElementIO GatherScatter(const int nnodes,
                                   const int nelems,
                                   const int ndofs,
                                   const bool by_vdim,
                                   const int* gather_map,
                                   const double* x,
                                   double* y) {
        const int rows = by_vdim ? 3 : ndofs;
        const int cols = by_vdim ? ndofs : 3;
        return {Mode::GATHER_SCATTER,
                ColumnMajorView(static_cast<const double*>(nullptr), 0, 0, 0),
                ColumnMajorView(static_cast<double*>(nullptr), 0, 0, 0),
                ColumnMajorView(x, rows, cols),
                ColumnMajorView(y, rows, cols),
                ColumnMajorView(gather_map, nnodes, nelems),
                by_vdim};
    }

    /// L-vector dof of node a of element e, and its sign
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
        return sign * (by_vdim ? x_l(c, l) : x_l(l, c));
    }
    /// Add value to component c of the element output at node a of element e
    MFEM_HOST_DEVICE inline void
    Output(const int a, const int c, const int e, const double value) const {
        if (mode == Mode::EVECTOR) {
            y_e(a, c, e) += value;
        } else {
            double sign;
            const int l = Dof(a, e, sign);
            (by_vdim ? y_l(c, l) : y_l(l, c)) += sign * value;
        }
    }
};

/**
 * @brief Voigt index of the symmetric pair (i, j): xx, yy, zz, yz, xz, xy = 0, ..., 5.
 *
 * @details For i != j the three pairs (1, 2), (0, 2), (0, 1) have i + j = 3, 2, 1, so
 * 6 - i - j gives their slots 3, 4, 5.
 */
MFEM_HOST_DEVICE constexpr int VoigtIndex(const int i, const int j) {
    return (i == j) ? i : 6 - i - j;
}

/**
 * @brief Step 1: gradient of an element vector in reference coordinates at one point.
 *
 * @param nnodes Number of element nodes
 * @param dshape Reference shape derivatives at the point, dshape(a, k) = dN_a/dxi_k
 * @param v_e Element vector, v_e(a, c)
 * @param[out] grad_ref grad_ref[k][c] = sum_a dN_a/dxi_k v_e(a, c)
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
ReferenceGradient(const int nnodes,
                  const mfem::DeviceTensor<2, const double>& dshape,
                  const mfem::DeviceTensor<2, const double>& v_e,
                  double grad_ref[3][3]) {
    for (int k = 0; k < 3; k++) {
        for (int c = 0; c < 3; c++) {
            double sum = 0.0;
            for (int a = 0; a < nnodes; a++) {
                sum += dshape(a, k) * v_e(a, c);
            }
            grad_ref[k][c] = sum;
        }
    }
}

/**
 * @brief Step 2: velocity gradient in physical coordinates, times det(J), at one point.
 *
 * @param grad_ref Gradient in reference coordinates (ReferenceGradient)
 * @param adj Adjugate of the Jacobian at the point (Adjugate3D)
 * @param[out] vgrad vgrad[c][j] = sum_k grad_ref[k][c] adj(J)(k, j) = det(J) du_c/dx_j
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
ScaledVelocityGradient(const double grad_ref[3][3], const double adj[3][3], double vgrad[3][3]) {
    for (int c = 0; c < 3; c++) {
        for (int j = 0; j < 3; j++) {
            vgrad[c][j] = grad_ref[0][c] * adj[0][j] + grad_ref[1][c] * adj[1][j] +
                          grad_ref[2][c] * adj[2][j];
        }
    }
}

/**
 * @brief Step 3: apply the 6x6 Voigt tangent (or its transpose) to a velocity gradient.
 *
 * @tparam TRANSPOSE Apply C^T instead of C
 * @param tangent Tangent at the point, tangent[i + 6 j] = C_voigt(i, j)
 * @param vgrad Velocity gradient (any scaling, e.g. from ScaledVelocityGradient)
 * @param scale Factor applied to the result
 * @param[out] stress The symmetric 3x3 matrix scale C : vgrad
 *
 * @details With the engineering strain components e = (L_xx, L_yy, L_zz, L_yz + L_zy,
 * L_xz + L_zx, L_xy + L_yx) of L = vgrad, s = scale C_voigt e holds the 6 stress components
 * (no factor 2 on the shear terms; see the file documentation), and
 * stress[i][j] = s[VoigtIndex(i, j)]. TRANSPOSE is a template parameter so that the kernels'
 * loops over the points have no branch on it, which lets the compiler vectorize them on the
 * host and makes the tangent offsets constants on GPUs.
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
    const auto C = mfem::Reshape(tangent, 6, 6);
    double s[6];
    for (int i = 0; i < 6; i++) {
        double sum = 0.0;
        for (int j = 0; j < 6; j++) {
            sum += (TRANSPOSE ? C(j, i) : C(i, j)) * strain[j];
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
 * @brief VoigtTangentAction with the transpose chosen at run time.
 *
 * @param transpose Apply C^T instead of C
 *
 * @details Used by the general kernel ApplyTangentPA only; the other parameters are those of
 * VoigtTangentAction<TRANSPOSE>.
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
 * @brief Step 4: map a physical "stress" back to reference coordinates at one point.
 *
 * @param adj Adjugate of the Jacobian at the point (Adjugate3D)
 * @param stress Symmetric 3x3 matrix (VoigtTangentAction)
 * @param[out] stress_ref stress_ref[k][c] = sum_j adj(J)(k, j) stress[j][c]
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
ReferenceStress(const double adj[3][3], const double stress[3][3], double stress_ref[3][3]) {
    for (int k = 0; k < 3; k++) {
        for (int c = 0; c < 3; c++) {
            stress_ref[k][c] = adj[k][0] * stress[0][c] + adj[k][1] * stress[1][c] +
                               adj[k][2] * stress[2][c];
        }
    }
}

/**
 * @brief Remove the volumetric part of a symmetric 3x3 matrix, for the B-bar test side.
 *
 * @param[in,out] stress Symmetric 3x3 matrix S (VoigtTangentAction), replaced by its deviator
 * @return p = tr(S) / 3
 *
 * @details The B-bar test side applies B-bar^T to S: B^T dev(S) through the point's gradients
 * plus the element-averaged gradients times p (see BBarShift). In the kernels S is the scaled
 * stress rate of step 3, so p is not a physical pressure.
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE double DeviatoricStress(double stress[3][3]) {
    const double pressure = (stress[0][0] + stress[1][1] + stress[2][2]) / 3.0;
    for (int i = 0; i < 3; i++) {
        stress[i][i] -= pressure;
    }
    return pressure;
}

/**
 * @brief Step 5: add the action of the transposed reference gradient at one point.
 *
 * @param nnodes Number of element nodes
 * @param dshape Reference shape derivatives at the point, dshape(a, k) = dN_a/dxi_k
 * @param stress_ref Stress in reference coordinates (ReferenceStress)
 * @param[in,out] y_e Element vector, y_e(a, c) += sum_k dN_a/dxi_k stress_ref[k][c]
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
AddReferenceGradientTranspose(const int nnodes,
                              const mfem::DeviceTensor<2, const double>& dshape,
                              const double stress_ref[3][3],
                              const mfem::DeviceTensor<2, double>& y_e) {
    for (int c = 0; c < 3; c++) {
        for (int a = 0; a < nnodes; a++) {
            y_e(a, c) += dshape(a, 0) * stress_ref[0][c] + dshape(a, 1) * stress_ref[1][c] +
                         dshape(a, 2) * stress_ref[2][c];
        }
    }
}

/**
 * @brief Physical gradient of one shape function, times det(J), at one point.
 *
 * @param a Node of the shape function
 * @param dshape Reference shape derivatives at the point, dshape(a, k) = dN_a/dxi_k
 * @param adj Adjugate of the Jacobian at the point (Adjugate3D)
 * @param[out] grad_a grad_a[j] = sum_k dN_a/dxi_k adj(J)(k, j) = det(J) dN_a/dx_j
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
ScaledShapeGradient(const int a,
                    const mfem::DeviceTensor<2, const double>& dshape,
                    const double adj[3][3],
                    double grad_a[3]) {
    for (int j = 0; j < 3; j++) {
        grad_a[j] = dshape(a, 0) * adj[0][j] + dshape(a, 1) * adj[1][j] + dshape(a, 2) * adj[2][j];
    }
}

/**
 * @brief B-bar shift of a node's strain at one point.
 *
 * @param a Node
 * @param nbar_e Element-averaged physical shape gradients of the element for the B-bar
 *        integrator, nbar_e(a, k) = dNbar_a/dx_k (see the B-bar group of
 *        utilities/mechanics_kernels.hpp)
 * @param detJ det(J) at the point
 * @param grad_a ScaledShapeGradient of the node
 * @param[out] shift shift[c] = (det(J) dNbar_a/dx_c - grad_a[c]) / 3
 *
 * @details The standard strain of a unit velocity of node a in direction c has the
 * volumetric part tr(L) / 3 = (dN_a/dx_c) / 3 in each of its three normal components. The
 * B-bar strain replaces it with the element average (dNbar_a/dx_c) / 3, i.e. adds
 * (dNbar_a/dx_c - dN_a/dx_c) / 3 = shift[c] / det(J) to each normal component; the kernels'
 * strains are det(J)-scaled, so they add shift[c]. Likewise the B-bar test side
 * B-bar^T S adds shift[c] / det(J) tr(S) to component c.
 *
 * T. J. R. Hughes, "Generalization of selective integration procedures to anisotropic and
 * nonlinear media", Int. J. Numer. Meth. Engng. 15(9), 1413-1418 (1980),
 * doi:10.1002/nme.1620150914.
 */
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void
BBarShift(const int a,
          const mfem::DeviceTensor<2, const double>& nbar_e,
          const double detJ,
          const double grad_a[3],
          double shift[3]) {
    for (int c = 0; c < 3; c++) {
        shift[c] = (detJ * nbar_e(a, c) - grad_a[c]) / 3.0;
    }
}

/**
 * @brief Tangent of one test node at one point, contracted with the test side.
 *
 * @tparam BBAR Whether the strains get the B-bar shift (false for the standard integrator,
 *         which does not read shift_a)
 * @param tangent Tangent at the point, tangent[i + 6 j] = C_voigt(i, j)
 * @param grad_a ScaledShapeGradient of the test node
 * @param shift_a BBarShift of the test node (read only with BBAR)
 * @param scale w / det(J) at the point
 * @param[out] node_tangent node_tangent[c][v] = scale sum_u b_a,c[u] C_voigt(u, v), where
 *        b_a,c is the (det(J)-scaled) Voigt strain of a unit velocity of the test node in
 *        direction c: grad_a[l] in slot VoigtIndex(c, l), plus shift_a[c] in the three
 *        normal slots with BBAR. As matrices: node_tangent = scale b_a^T C, 3 x 6.
 *
 * @details With the trial node's strain b_b,d, the 3x3 block of K_e is
 * block[c][d] = sum_v node_tangent[c][v] b_b,d[v] (AddTangentBlock).
 */
template <bool BBAR>
MFEM_HOST_DEVICE inline MFEM_ALWAYS_INLINE void TestNodeTangent(const double* tangent,
                                                                const double grad_a[3],
                                                                const double shift_a[3],
                                                                const double scale,
                                                                double node_tangent[3][6]) {
    const auto C = mfem::Reshape(tangent, 6, 6);
    for (int c = 0; c < 3; c++) {
        for (int v = 0; v < 6; v++) {
            double sum = grad_a[0] * C(VoigtIndex(c, 0), v) + grad_a[1] * C(VoigtIndex(c, 1), v) +
                         grad_a[2] * C(VoigtIndex(c, 2), v);
            if constexpr (BBAR) {
                sum += shift_a[c] * (C(0, v) + C(1, v) + C(2, v));
            }
            node_tangent[c][v] = scale * sum;
        }
    }
}

/**
 * @brief Add the 3x3 tangent stiffness block of a test and a trial node at one point.
 *
 * @tparam BBAR Whether the strains get the B-bar shift (false for the standard integrator,
 *         which does not read shift_b)
 * @param node_tangent TestNodeTangent of the test node at the point
 * @param grad_b ScaledShapeGradient of the trial node
 * @param shift_b BBarShift of the trial node (read only with BBAR)
 * @param[in,out] block block[c][d] += sum_v node_tangent[c][v] b_b,d[v]: the entry of K_e in
 *        the row of (test node, component c) and the column of (trial node, component d),
 *        with b_b,d the strain of TestNodeTangent for the trial node. As matrices:
 *        block += node_tangent b_b, 3 x 3.
 */
template <bool BBAR>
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
