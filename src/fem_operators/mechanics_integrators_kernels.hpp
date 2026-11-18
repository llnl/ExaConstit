#pragma once

/**
 * @file mechanics_integrators_kernels.hpp
 * @brief Quadrature point operations of the integrators' partial assembly (PA) kernels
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
 * All functions are 3D only.
 */

#include "mfem/general/forall.hpp"

namespace exaconstit {
namespace kernel {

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
MFEM_HOST_DEVICE inline void ReferenceGradient(const int nnodes,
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
MFEM_HOST_DEVICE inline void
ScaledVelocityGradient(const double grad_ref[3][3], const double* adj, double vgrad[3][3]) {
    for (int c = 0; c < 3; c++) {
        for (int j = 0; j < 3; j++) {
            vgrad[c][j] = grad_ref[0][c] * adj[j] + grad_ref[1][c] * adj[3 + j] +
                          grad_ref[2][c] * adj[6 + j];
        }
    }
}

/**
 * @brief Apply the 6x6 Voigt tangent at one quadrature point to a velocity gradient.
 *
 * @param tangent tangent at the point (tangent_stiffness layout)
 * @param vgrad velocity gradient (any scaling, e.g. from ScaledVelocityGradient)
 * @param scale factor applied to the result
 * @param transpose apply C^T instead of C
 * @param[out] stress the symmetric 3x3 matrix scale * C : vgrad
 *
 * @details The strain components are e = (L_xx, L_yy, L_zz, L_yz + L_zy, L_xz + L_zx,
 * L_xy + L_yx) and s = scale * C e: 36 multiplications instead of the 81 of the full tensor.
 * s holds the stress tensor components (no factor 2 on the shear terms), so stress(i, j) =
 * s[VoigtIndex(i, j)].
 */
MFEM_HOST_DEVICE inline void VoigtTangentAction(const double* tangent,
                                                const double vgrad[3][3],
                                                const double scale,
                                                const bool transpose,
                                                double stress[3][3]) {
    const double strain[6] = {vgrad[0][0],
                              vgrad[1][1],
                              vgrad[2][2],
                              vgrad[1][2] + vgrad[2][1],
                              vgrad[0][2] + vgrad[2][0],
                              vgrad[0][1] + vgrad[1][0]};
    // C(i, j) is tangent[i + 6 j]; C^T(i, j) is tangent[j + 6 i]
    const int row_stride = transpose ? 6 : 1;
    const int col_stride = transpose ? 1 : 6;
    double s[6];
    for (int i = 0; i < 6; i++) {
        double sum = 0.0;
        for (int j = 0; j < 6; j++) {
            sum += tangent[i * row_stride + j * col_stride] * strain[j];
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
 * @brief Map a physical "stress" back to reference coordinates at one quadrature point.
 *
 * @param adj adjugate of the Jacobian at the point
 * @param stress symmetric 3x3 matrix (VoigtTangentAction)
 * @param[out] stress_ref stress_ref[k][c] = sum_j adj(J)(k, j) stress[j][c]
 */
MFEM_HOST_DEVICE inline void
ReferenceStress(const double* adj, const double stress[3][3], double stress_ref[3][3]) {
    for (int k = 0; k < 3; k++) {
        for (int c = 0; c < 3; c++) {
            stress_ref[k][c] = adj[3 * k] * stress[0][c] + adj[3 * k + 1] * stress[1][c] +
                               adj[3 * k + 2] * stress[2][c];
        }
    }
}

/**
 * @brief Add the action of the transposed reference gradient at one quadrature point.
 *
 * @param nnodes number of element nodes
 * @param dshape reference shape derivatives at the point
 * @param stress_ref stress in reference coordinates (ReferenceStress)
 * @param[in,out] y_e element vector, y_e(a, c) += sum_k dN_a/dxi_k stress_ref[k][c]
 */
MFEM_HOST_DEVICE inline void AddReferenceGradientTranspose(const int nnodes,
                                                           const double* dshape,
                                                           const double stress_ref[3][3],
                                                           double* y_e) {
    for (int c = 0; c < 3; c++) {
        for (int a = 0; a < nnodes; a++) {
            y_e[a + nnodes * c] += dshape[a] * stress_ref[0][c] +
                                   dshape[a + nnodes] * stress_ref[1][c] +
                                   dshape[a + 2 * nnodes] * stress_ref[2][c];
        }
    }
}

} // namespace kernel
} // namespace exaconstit
