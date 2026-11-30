#pragma once

#include "mfem.hpp"

#include <array>
#include <vector>

/**
 * @file mortar_dual_basis.hpp
 * @brief Dual (biorthogonal) Lagrange multiplier coefficients of one boundary element, with the
 *        crosspoint modification
 *
 * The mortar constraint tests the periodicity gap against multiplier functions \f$M_i\f$ that live
 * on the non-mortar face (theory manual `doc/periodic_bcs_theory.md`, §6). With the dual basis of
 * Wohlmuth (2000) each multiplier is a combination of the element's own linear shape functions
 * \f$N_j\f$ (theory (7.2)),
 * \f[
 *     M_i = \sum_j A_{ij} N_j ,
 * \f]
 * so it is supported on the same elements as \f$N_i\f$. The coefficients are chosen so that the
 * multipliers are biorthogonal to the shape functions on every element E (§7.1):
 * \f[
 *     \int_E M_i N_j \, dE = \delta_{ij} \int_E N_j \, dE ,
 * \f]
 * which makes the non-mortar coupling matrix \f$D_{ij} = \int M_i N_j\f$ diagonal, and implies
 * \f$\sum_i M_i = 1\f$ on every element (partition of unity: a constant field passes through the
 * constraint unchanged).
 *
 * Writing \f$M^E_{kj} = \int_E N_k N_j\f$ (element mass matrix) and \f$s_j = \int_E N_j\f$ (lumped
 * mass), biorthogonality reads \f$A M^E = \mathrm{diag}(s)\f$, so (7.3)
 * \f[
 *     A = \mathrm{diag}(s)\, (M^E)^{-1} .
 * \f]
 * Both integrals are taken over the physical element (with the Jacobian of its map), so A is
 * computed per element: on a general quad, such as the faces of an unstructured or perturbed hex
 * mesh, the Jacobian does not cancel, and the reference-element coefficients of §7.2–7.4 would
 * leave D non-diagonal. On triangles and parallelograms the result equals those closed forms
 * (\f$M_i = (d + 2) N_i - 1\f$ on simplices of dimension d, the tensor product of the segment
 * duals on parallelograms).
 *
 * Higher-order fields (theory manual §9.7, a proposal) build their multipliers from the linear
 * shape functions \f$\phi_k\f$ of a refined boundary mesh, made biorthogonal to the order-p shape
 * functions: BiorthogonalCoefficients() takes the general cross matrix
 * \f$X_{kj} = \int_E \phi_k N_j\f$ (the mass matrix at order 1).
 *
 * Conventions (they differ from the theory manual, which uses the interval [-1, 1] and numbers
 * nodes from 1): A(i, j) is the coefficient of function j in the multiplier of local node i, with
 * nodes numbered from 0 in MFEM's node order of the element (vertices first, in MFEM's vertex
 * order of the reference element):
 * - segment  [0, 1]:   vertices 0 (x = 0), 1 (x = 1)
 * - triangle:          vertices (0,0), (1,0), (0,1)
 * - square [0, 1]^2:   vertices (0,0), (1,0), (1,1), (0,1)
 * On [0, 1] the theory's segment duals \f$(1 \mp 3\xi)/2\f$ become \f$2 - 3x\f$ and \f$3x - 1\f$.
 */

namespace exaconstit::periodic {

/**
 * @brief Biorthogonal coefficients of n functions against n others, \f$A = \mathrm{diag}(d)\,
 *        X^{-1}\f$ (theory manual (7.3) and (9.7a))
 *
 * With \f$X_{kj} = \int_E \phi_k N_j\f$ (the functions \f$\phi_k\f$ the multipliers are
 * built from, against the shape functions \f$N_j\f$ of the velocity) the multipliers
 * \f$M_i = \sum_k A_{ik} \phi_k\f$ satisfy \f$\int_E M_i N_j = \delta_{ij} d_j\f$. At order 1,
 * \f$\phi = N\f$, X is the element mass matrix and d the lumped mass; at order p >= 2,
 * \f$\phi\f$ are the linear (LOR) shape functions of the refined element, N the order-p ones.
 *
 * @param cross n x n matrix X (need not be symmetric)
 * @param scale The diagonal d (n entries, all positive; aborts otherwise, which on a valid
 *              element cannot happen, theory manual §9.7)
 * @return A (n x n)
 */
mfem::DenseMatrix BiorthogonalCoefficients(const mfem::DenseMatrix& cross,
                                           const mfem::Vector& scale);

/**
 * @brief Apply the crosspoint modification to the biorthogonal coefficients of one element
 *
 * A crosspoint is a node of a non-mortar element where it meets a lower level of the box hierarchy
 * (§10): a face element node on a box edge or corner, or an edge element node at a box corner.
 * When such a node is already constrained at that lower level for the velocity component at hand,
 * it must not get a multiplier on this element: its row would duplicate the lower-level condition
 * and make the saddle-point system singular. The modification (Wohlmuth 2001) removes the dropped
 * node's multiplier and hands its function to the kept nodes:
 * \f[
 *     \tilde M_i = M_i + \sum_{b \in B} w_{ib} M_b \quad (i \in K), \qquad \tilde M_b = 0 \quad (b
 * \in B),
 * \f]
 * with K the kept nodes, B the dropped ones and \f$\sum_{i \in K} w_{ib} = 1\f$ for every b.
 *
 * Only the multipliers of the partition of unity take part (unity[k]: the node receives a share
 * of a uniform traction, \f$\int_E N_k > 0\f$, and the constant 1 is the sum of these
 * multipliers, theory manual (9.7c); every node at order 1). A dropped unity node's multiplier
 * goes to the kept unity nodes sharing an element edge with it, or to all kept unity nodes if none
 * does, with equal weights. A dropped node outside the partition of unity (an order-2 triangle's
 * vertex) is removed without handing anything on: constants do not need it.
 *
 * What this preserves, for any set of dropped nodes with at least one kept unity node, given
 * coefficients A that are biorthogonal on the element:
 * - \f$\sum_{i \in K,\ \mathrm{unity}} \tilde M_i = 1\f$ (so constants, and with them the patch
 *   test, are unaffected);
 * - biorthogonality among the kept nodes, \f$\int_E \tilde M_i N_j = \delta_{ij} d_j\f$ for
 *   \f$i, j \in K\f$ (because \f$\int_E M_b N_j = 0\f$ for \f$j \neq b\f$). Only the couplings to
 *   the dropped nodes, whose values are fixed elsewhere, become non-zero.
 * If no unity node is kept, the element's multipliers do not reach the constant; the caller
 * extends a neighbour's multiplier onto it.
 *
 * At order 1 the rule reproduces every case of §10.2–10.3:
 * - segment with one end dropped: \f$\tilde M_{kept} = M_0 + M_1 = 1\f$ (10.1);
 * - triangle with vertex 0 dropped: \f$\tilde M_1 = \tfrac12 + 2(N_1 - N_2)\f$,
 *   \f$\tilde M_2 = \tfrac12 - 2(N_1 - N_2)\f$, the form of §10.3 with b = 2 (the value
 *   biorthogonality fixes);
 * - triangle with two vertices dropped: the kept multiplier is the constant 1;
 * - square with the two nodes of one element edge dropped: each goes to the node across the
 *   perpendicular edge, giving the tensor product of the modified segment (constant 1 across,
 *   unmodified dual along the box edge);
 * - square with three nodes dropped (an element at a face corner): the kept multiplier is 1.
 * It also covers cases §10 does not list, such as a quad with only one vertex, or two diagonal
 * vertices, on a box edge (unstructured hex faces).
 *
 * @param edges   Element edges as pairs of local nodes (at order p >= 2 the edges of the refined
 *                elements)
 * @param A       Unmodified, biorthogonal coefficients (n x n)
 * @param dropped dropped[k]: local node k has no multiplier on this element
 * @param unity   unity[k]: local node k's multiplier belongs to the partition of unity
 * @return The modified coefficients (n x n); rows of dropped nodes are zero
 */
mfem::DenseMatrix ModifiedCoefficients(const std::vector<std::array<int, 2>>& edges,
                                       const mfem::DenseMatrix& A,
                                       const std::vector<bool>& dropped,
                                       const std::vector<bool>& unity);

/// Edges (pairs of local vertices) of a linear boundary element (SEGMENT, TRIANGLE or SQUARE), in
/// MFEM vertex order
std::vector<std::array<int, 2>> LinearElementEdges(mfem::Geometry::Type geom);

} // namespace exaconstit::periodic
