#pragma once

#include "mfem.hpp"

#include <array>
#include <vector>

/**
 * @file mortar_dual_basis.hpp
 * @brief Dual (biorthogonal) Lagrange multiplier basis on linear boundary elements, with the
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
 * Both integrals are taken over the physical element (with the Jacobian of its map). For elements
 * with a constant Jacobian (triangles, parallelogram quads) the Jacobian cancels and A is the same
 * for every element of the type (DualBasisCoefficients(), §7.2–7.4). On a general quad, such as the
 * faces of an unstructured or perturbed hex mesh or the refined sub-quads of a perturbed order-2
 * mesh, it does not, and A must be computed per element (ElementDualBasisCoefficients()); using the
 * reference coefficients there would leave D non-diagonal.
 *
 * Conventions (they differ from the theory manual, which uses the interval [-1, 1] and numbers
 * nodes from 1): A is stored row by row (row i = multiplier of local node i, column j = shape
 * function of local node j), with nodes numbered from 0 in MFEM's vertex order of the reference
 * element:
 * - segment  [0, 1]:   vertices 0 (x = 0), 1 (x = 1)
 * - triangle:          vertices (0,0), (1,0), (0,1)
 * - square [0, 1]^2:   vertices (0,0), (1,0), (1,1), (0,1)
 * On [0, 1] the theory's segment duals \f$(1 \mp 3\xi)/2\f$ become \f$2 - 3x\f$ and \f$3x - 1\f$.
 * The multiplier values at a point are \f$M(\xi) = A N(\xi)\f$ with \f$N(\xi)\f$ from MFEM's
 * `FiniteElement::CalcShape`. The functions above are for linear elements. Higher-order fields
 * (theory manual §9.7, a proposal) build their multipliers from the linear shape functions of a
 * refined boundary mesh, made biorthogonal to the order-p shape functions:
 * BiorthogonalCoefficients() and ModifiedCoefficients() give the general forms.
 */

namespace exaconstit::periodic {

/// Largest number of nodes of a linear boundary element (the square)
constexpr int MAX_DUAL_NODES = 4;

/// Coefficients \f$A_{ij}\f$ of the multipliers of one element, row-major, MAX_DUAL_NODES^2 entries
using DualCoefficients = std::array<double, MAX_DUAL_NODES * MAX_DUAL_NODES>;

/**
 * @brief Number of nodes of the linear element of a boundary geometry
 *
 * @param geom mfem::Geometry::SEGMENT, TRIANGLE or SQUARE
 */
int NumDualNodes(mfem::Geometry::Type geom);

/**
 * @brief Dual basis coefficients of a linear element with a constant Jacobian (closed forms)
 *
 * Simplices (segment, triangle): the inverse of the element mass matrix collapses to
 * \f$A = (d + 2) I - \mathbf{1}\mathbf{1}^T\f$ with d the element dimension (§7.2), i.e.
 * \f$M_i = (d + 2) N_i - 1\f$: \f$M_i = 3N_i - 1\f$ on a segment, \f$M_i = 4N_i - 1\f$ on a
 * triangle. These hold for every segment and triangle.
 *
 * Square (exact for parallelograms only): tensor product of the segment duals (§7.4). With (p, q)
 * the node at x = p, y = q, \f$M_{(p,q)}(x, y) = m_p(x)\, m_q(y)\f$ where \f$m_0 = 2 n_0 - n_1\f$,
 * \f$m_1 = 2 n_1 - n_0\f$ are the segment duals in the segment shape functions \f$n_0 = 1 - x\f$,
 * \f$n_1 = x\f$. Since \f$N_{(p,q)} = n_p(x)\, n_q(y)\f$, the coefficients are the Kronecker
 * product
 * \f$A_{(p,q),(p',q')} = a_{pp'} a_{qq'}\f$ of the segment matrix \f$a = [[2, -1], [-1, 2]]\f$.
 *
 * @param geom mfem::Geometry::SEGMENT, TRIANGLE or SQUARE
 * @return Row-major coefficients; entries beyond NumDualNodes(geom) are zero
 */
DualCoefficients DualBasisCoefficients(mfem::Geometry::Type geom);

/**
 * @brief Dual basis coefficients of one element from its mass matrices, \f$A = \mathrm{diag}(s)
 *        (M^E)^{-1}\f$ (theory (7.3))
 *
 * @param mass   Element mass matrix \f$M^E_{kj} = \int_E N_k N_j\f$ (n x n, n = number of nodes)
 * @param lumped Lumped mass \f$s_j = \int_E N_j\f$ (n entries, all positive for a valid element)
 * @return Row-major coefficients; entries beyond n are zero
 */
DualCoefficients ElementDualBasisCoefficients(const mfem::DenseMatrix& mass,
                                              const mfem::Vector& lumped);

/**
 * @brief Apply the crosspoint modification to dual basis coefficients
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
 * with K the kept nodes, B the dropped ones and \f$\sum_{i \in K} w_{ib} = 1\f$ for every b. The
 * weights split \f$M_b\f$ equally among the kept nodes that share an element edge with b, or, when
 * all of those are dropped too, equally among all kept nodes of the element.
 *
 * What this preserves, for any set of dropped nodes with at least one kept node, given coefficients
 * A that are biorthogonal on the element:
 * - partition of unity \f$\sum_{i \in K} \tilde M_i = 1\f$ (so constants, and with them the patch
 *   test, are unaffected);
 * - biorthogonality among the kept nodes, \f$\int_E \tilde M_i N_j = \delta_{ij} \int_E N_j\f$ for
 *   \f$i, j \in K\f$ (because \f$\int_E M_b N_j = 0\f$ for \f$j \neq b\f$). Only the couplings to
 *   the dropped nodes, whose values are fixed elsewhere, become non-zero.
 * If every node is dropped the element carries no multiplier at all.
 *
 * With the reference coefficients the rule reproduces every case of §10.2–10.3:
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
 * @param geom    mfem::Geometry::SEGMENT, TRIANGLE or SQUARE
 * @param A       Unmodified, biorthogonal coefficients of the element
 * @param dropped dropped[k] is true when local node k has no multiplier on this element
 * @return Row-major coefficients; rows of dropped nodes are zero
 */
DualCoefficients ModifiedDualBasisCoefficients(mfem::Geometry::Type geom,
                                               const DualCoefficients& A,
                                               const std::array<bool, MAX_DUAL_NODES>& dropped);

/**
 * @brief Biorthogonal coefficients of n functions against n others, \f$A = \mathrm{diag}(d)\,
 *        X^{-1}\f$ (theory manual (7.3) and §9.7)
 *
 * With \f$X_{kj} = \int_E \phi_k N_j\f$ (the functions \f$\phi_k\f$ the multipliers are
 * built from, against the shape functions \f$N_j\f$ of the velocity) the multipliers
 * \f$M_i = \sum_k A_{ik} \phi_k\f$ satisfy \f$\int_E M_i N_j = \delta_{ij} d_j\f$. At order 1,
 * \f$\phi = N\f$ and d the lumped mass (ElementDualBasisCoefficients()); at order p >= 2,
 * \f$\phi\f$ are the linear (LOR) shape functions of the refined element, N the order-p ones.
 *
 * @param cross n x n matrix X (need not be symmetric)
 * @param scale The diagonal d (n entries, all positive)
 * @return Row-major n x n coefficients
 */
std::vector<double> BiorthogonalCoefficients(const mfem::DenseMatrix& cross,
                                             const mfem::Vector& scale);

/**
 * @brief The crosspoint modification for n multipliers of one element (general form of
 *        ModifiedDualBasisCoefficients())
 *
 * Only the multipliers of the partition of unity (unity[k]: the constant 1 is the sum of the
 * unity multipliers, theory manual §9.7) take part: a dropped unity node's multiplier goes to the
 * kept unity nodes sharing an element edge with it, or to all kept unity nodes if none does, with
 * equal weights summing to 1. A dropped node outside the partition of unity is removed without
 * handing anything on. This keeps \f$\sum_{i\ \mathrm{kept,\ unity}} \tilde M_i = 1\f$ whenever a
 * kept unity node exists, and biorthogonality among the kept nodes. With every node of the unity
 * it is exactly ModifiedDualBasisCoefficients().
 *
 * @param n       Number of multipliers (nodes) of the element
 * @param edges   Element edges as pairs of local nodes (for p >= 2 the edges of the refined
 *                elements)
 * @param A       Unmodified, biorthogonal coefficients (row-major n x n)
 * @param dropped dropped[k]: local node k has no multiplier on this element
 * @param unity   unity[k]: local node k's multiplier belongs to the partition of unity
 * @return Row-major n x n coefficients; rows of dropped nodes are zero
 */
std::vector<double> ModifiedCoefficients(int n,
                                         const std::vector<std::array<int, 2>>& edges,
                                         const std::vector<double>& A,
                                         const std::vector<bool>& dropped,
                                         const std::vector<bool>& unity);

/// Edges (pairs of local vertices) of a linear boundary element, in MFEM vertex order
std::vector<std::array<int, 2>> LinearElementEdges(mfem::Geometry::Type geom);

} // namespace exaconstit::periodic
