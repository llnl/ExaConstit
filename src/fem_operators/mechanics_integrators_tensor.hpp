#pragma once

/**
 * @file mechanics_integrators_tensor.hpp
 * @brief Tensor-product (sum factorization) PA kernels of the integrators for hexahedra
 *
 * Defined in mechanics_integrators_tensor.cpp; the per quadrature point operations they share
 * with the general kernels are in mechanics_integrators_kernels.hpp.
 */

#include "fem_operators/mechanics_integrators_kernels.hpp"

#include "mfem.hpp"

namespace exaconstit {
namespace kernel {

/**
 * @brief Whether ApplyTangentPAHex handles el with the rule ir: a tensor-product hexahedron of
 * order 1 or 2 with an (order + 1)^3 point rule.
 */
bool ApplyTangentPAHexSupports(const mfem::FiniteElement& el, const mfem::IntegrationRule& ir);

/**
 * @brief PA tangent action on hexahedra of order 1 or 2 with sum factorization.
 *
 * @param el the (typical) finite element of the space
 * @param ir the integration rule of the kernels (SetupGeometry)
 * @param nelems number of elements
 * @param jacobian Jacobians, (3, 3, nqpts, nelems)
 * @param tangent 6x6 tangents, (6, 6, nqpts, nelems)
 * @param nbar element-averaged shape gradients (nnodes, 3, nelems) of the B-bar integrator,
 *        nullptr for the standard one
 * @param transpose apply K^T instead of K
 * @param io element input and output (E-vectors, y += K x, or the L-vectors through the
 *        element restriction, see ElementIO)
 * @return false, without doing anything, if el is not a tensor-product hexahedron of order 1
 *         or 2, or ir does not have (order + 1)^3 points (MFEM's cube rules are tensor-product
 *         rules); the caller then uses the general kernel
 *
 * @details The same result as the general PA kernel (ApplyTangentPA in
 * mechanics_integrators_pa.cpp), with the reference gradients computed by 1D contractions,
 * one GPU thread per column of quadrature points and several elements per thread block.
 * Defined in mechanics_integrators_tensor.cpp.
 */
bool ApplyTangentPAHex(const mfem::FiniteElement& el,
                       const mfem::IntegrationRule& ir,
                       const int nelems,
                       const double* jacobian,
                       const double* tangent,
                       const double* nbar,
                       const bool transpose,
                       const ElementIO& io);

} // namespace kernel
} // namespace exaconstit
