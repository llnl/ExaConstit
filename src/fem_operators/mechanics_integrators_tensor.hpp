#pragma once

/**
 * @file mechanics_integrators_tensor.hpp
 * @brief Tensor-product (sum factorization) PA kernels of the integrators for hexahedra
 *
 * @details Defined in mechanics_integrators_tensor.cpp; the quadrature point operations they
 * share with the general kernels are in mechanics_integrators_kernels.hpp.
 */

#include "fem_operators/mechanics_integrators_kernels.hpp"

#include "mfem.hpp"

namespace exaconstit {
namespace kernel {

/**
 * @brief Whether ApplyTangentPAHex has a kernel for an element and rule.
 *
 * @param el Typical finite element of the space
 * @param ir Integration rule of the kernels
 * @return true for a tensor-product hexahedron of order 1 or 2 with an (order + 1)^3 point
 *         rule. Only these orders are instantiated (the kernel's sizes are template
 *         parameters); MFEM's cube rules are tensor-product rules.
 */
bool ApplyTangentPAHexSupports(const mfem::FiniteElement& el, const mfem::IntegrationRule& ir);

/**
 * @brief PA tangent action on hexahedra of order 1 or 2 with sum factorization.
 *
 * @param el Typical finite element of the space
 * @param ir Integration rule of the kernels (ExaNLFIntegrator::SetupGeometry)
 * @param nelems Number of elements
 * @param jacobian Jacobians, (3, 3, nqpts, nelems)
 * @param tangent 6x6 Voigt tangents, (6, 6, nqpts, nelems)
 * @param nbar Element-averaged physical shape gradients (nnodes, 3, nelems) of the B-bar
 *        integrator, or nullptr for the standard one
 * @param transpose Apply K^T instead of K
 * @param io Element input and output: E-vectors (y += K x), or L-vectors through the element
 *        restriction (see ElementIO)
 * @return false, without doing anything, if ApplyTangentPAHexSupports(el, ir) is false; the
 *         caller then uses another kernel
 *
 * @details The same result, up to rounding, as the general PA kernel (ApplyTangentPA in
 * mechanics_integrators_pa.cpp), with the reference gradients computed by 1D contractions, one
 * GPU thread per column of quadrature points and several elements per thread block.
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
