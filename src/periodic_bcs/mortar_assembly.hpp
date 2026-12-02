#pragma once

#include "mfem.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include "periodic_bcs/mortar_dual_basis.hpp"
#include "periodic_bcs/mortar_pairing.hpp"
#include "periodic_bcs/periodic_surface.hpp"
#include "periodic_bcs/periodicity_mask.hpp"

/**
 * @file mortar_assembly.hpp
 * @brief Assemble the mortar constraint matrix C = [-D | A^m] as one parallel sparse matrix
 *
 * For every multiplier \f$\tilde M_i\f$ on the non-mortar side and every velocity component c, the
 * weak periodicity condition (theory manual `doc/periodic_bcs_theory.md`, (6.2)–(6.4)) is the
 * constraint row
 * \f[
 *     \sum_k A^m_{ik} v^+_{k,c} - \sum_j D_{ij} v^-_{j,c} = g_{i,c},
 *     \qquad
 *     D_{ij} = \int_{\Gamma^-} \tilde M_i N^-_j \, d\Gamma,
 *     \qquad
 *     A^m_{ik} = \int_{\Gamma^-} \tilde M_i \, (N^+_k \circ \Pi) \, d\Gamma ,
 * \f]
 * where \f$N^-_j\f$ are the non-mortar shape functions, \f$N^+_k\f$ the mortar ones and \f$\Pi\f$
 * the periodic map (a translation). The same rows are built for the box edges with 1D elements
 * (§10.1). How each integral is computed:
 * - **D over the whole non-mortar element**, with a quadrature rule of the element. It must never
 *   be split over the overlap pieces (§6.4: biorthogonality is an identity over the whole element).
 * - **A^m over the overlaps.** The element is clipped against each mortar partner (both in the
 * plane of the face pair, where \f$\Pi\f$ is the identity), the overlap polygon is split into
 * triangles from its first vertex, and each triangle gets a triangle rule. At each point the
 * non-mortar and mortar reference coordinates come from inverting each element's own map
 *   (`mfem::InverseElementTransformation`), so each shape function is evaluated in its own
 * element's frame and no vertex permutation is ever applied (§11.1). Edges: the overlap interval
 * with a Gauss rule.
 * - Matching (conforming) meshes go through the same path: the overlap is then the whole element.
 *
 * Only geometric integrals are computed by quadrature, once per element (IntegrateSurface()). The
 * multipliers are \f$\tilde M = \tilde A \phi\f$ in functions \f$\phi_k\f$ of the non-mortar
 * element, tested against its velocity shape functions \f$N_j\f$, with
 * \f$A = \mathrm{diag}(d) X^{-1}\f$ and \f$X_{kj} = \int_E \phi_k N_j\f$ (computed per element, so
 * exact on distorted quads too), after the crosspoint modification for the component at hand. Then
 * \f$D = \tilde A X\f$ is diagonal on the kept nodes, \f$A^m = \tilde A B\f$ with the shape
 * coupling \f$B_{kl} = \int_{E \cap \Pi^{-1}(E^+)} \phi_k (N^+_l \circ \Pi)\f$, and the row
 * integrals are \f$W = \tilde A \int \phi\f$. Which nodes are dropped depends on the
 * PeriodicityMask and on the velocity component, so the modification is applied per component at
 * no extra quadrature cost.
 * - **Order 1** (the dual of Wohlmuth 2000, theory §7): \f$\phi = N\f$, so X is the element mass
 *   matrix and \f$d_j = \int_E N_j\f$ the lumped mass.
 * - **Order p >= 2** (theory manual §9.7, a proposal): the non-mortar element is the order-p face
 *   element (the parent, PeriodicSurface::GetFaceParents()), \f$N\f$ its order-p shape functions
 *   and \f$\phi_k\f$ the linear shape functions of its refined (LOR) elements;
 *   \f$d_j = \int_E N_j\f$ on the nodes of the partition of unity and \f$\int_E \phi_j\f$ on the
 *   others (the order-2 triangle's vertices, whose shape functions integrate to zero). Why: under a
 *   uniform pressure the consistent nodal loads of a 6-node triangle are zero at the corners and a
 *   third of the force at each mid-side node (9-node quad: 1/36, 1/9, 4/9), while multipliers
 *   built from the LOR shapes alone distribute it like four 3-node triangles (1/12 at the corners,
 *   1/4 at the mid-sides). On non-matching faces the two sides then disagree on where a uniform
 *   traction goes, and even a homogeneous RVE gets a spurious fluctuation. With the biorthogonal
 *   multipliers each one tests exactly one node's velocity (D diagonal), a constant traction is
 *   balanced by the consistent loads \f$\int N^{(p)}_j t\f$ on both sides, and the patch test
 *   holds on non-matching faces. B is integrated over the clipped overlaps of the refined
 *   elements, one block per mortar parent.
 * The box-edge segments stay linear at every order.
 *
 * Quadrature degrees: on a triangle the integrands are products of two linear functions (degree
 * 2). On parallelogram quads, bilinear times bilinear in coordinates that are affine in the
 * physical plane (degree 4). On general quads the reference coordinates are not polynomial in the
 * physical ones. The rules used (degree 6 for D, degree 8 per overlap triangle) are exact for the
 * first two cases and accurate to round-off-level differences on the mildly distorted quads of
 * box faces. Order p >= 2: degree max(6, 2p + 2) for X and max(8, 2p + 4) per overlap triangle
 * (phi_k N_j has degree p + 1 on triangles).
 *
 * Elements whose nodes are all constrained at a lower level (on tet meshes: triangles at a face
 * corner with every vertex on a box edge) would otherwise carry no multiplier, so the multipliers
 * would not sum to 1 there and the constraint would not test that part of the face. The multiplier
 * of a kept node of a neighbouring element of the same face (the host, sharing a vertex, closest to
 * the element) is extended onto it as the constant 1, as in the crosspoint treatment of Wohlmuth
 * (2001). The extension adds entries only in the element's own (lower-level) columns and its
 * mortar columns, so D keeps its diagonal form on the kept nodes, and constant and linear fields
 * are still reproduced. The host must be on the same rank; elements without one are counted.
 *
 * Parallel assembly: each rank integrates its own non-mortar elements into rows numbered by the
 * multiplier space's L-DOFs (all of them on this rank, owned or not) and columns numbered by the
 * velocity space's global true DOFs. The rows of nodes shared by several ranks are then summed by
 * \f$C = P_\lambda^T C_{local}\f$, with \f$P_\lambda\f$ the multiplier space's DOF to true-DOF
 * matrix. This is how MFEM assembles any parallel bilinear form. C therefore has one row per
 * multiplier true DOF (rows of nodes that carry no multiplier, such as mortar-side nodes and
 * corners, are empty) and one column per velocity true DOF.
 */

namespace exaconstit::periodic {

/**
 * @brief Geometric integrals of one non-mortar element: everything its rows need, for every mask
 *
 * The element is a face parent (PeriodicSurface::GetFaceParents()) or a box-edge segment, with n
 * nodes. The multipliers are built from functions \f$\phi_k\f$ and tested against the velocity
 * shape functions \f$N_j\f$ of the element: at order 1 (and on the box-edge segments)
 * \f$\phi = N\f$, the linear shape functions; at order p >= 2 \f$\phi_k\f$ are the linear shape
 * functions of the refined (LOR) elements and \f$N_j\f$ the order-p ones (theory manual §9.7).
 * Each mortar block holds the coupling to one mortar element (a face parent or a box-edge
 * segment) and the velocity true DOFs of that element's nodes, so the rows can be assembled from
 * these integrals alone.
 */
struct ElementIntegrals {
    /// X_kj = int_E phi_k N_j (n x n; the mass matrix at order 1)
    mfem::DenseMatrix cross;
    /// int_E phi_k (n)
    mfem::Vector phi_integrals;
    /// int_E N_j (n): the consistent nodal weights of a constant traction
    mfem::Vector shape_integrals;
    /// Per mortar block: B_kl = int_overlap phi_k (N^+_l o Pi) (n x nodes of the mortar element)
    std::vector<mfem::DenseMatrix> coupling;
    /// Per mortar block: velocity global true DOF of each node of the mortar element (columns of
    /// B) and component
    std::vector<std::vector<std::array<HYPRE_BigInt, 3>>> mortar_tdofs;
};

/// Integrals of every non-mortar element of this rank (index = position in the surface's face
/// parent / edge segment list; entries of mortar-side elements are empty)
struct SurfaceIntegrals {
    /// Per face parent (PeriodicSurface::GetFaceParents())
    std::vector<ElementIntegrals> faces;
    /// Per box-edge segment (PeriodicSurface::GetEdgeSegments())
    std::vector<ElementIntegrals> edges;
};

/**
 * @brief Integrate X, the phi and shape integrals and B of this rank's non-mortar elements (local,
 *        no communication)
 *
 * Done once: the integrals depend only on the reference geometry and the pairing, not on the
 * periodicity mask, so a mask change only re-runs AssembleMortarConstraints(), and the pairing is
 * not needed after this call. Memory: about n (n + 2) doubles plus n_m (n + 3) numbers per
 * mortar block of each non-mortar element (n nodes, n_m = nodes of the mortar element; 4 at order
 * 1, 9 for an order-2 quadrilateral), i.e. proportional to this rank's boundary.
 */
SurfaceIntegrals IntegrateSurface(const PeriodicSurface& surface, const MortarPairing& pairing);

/// Bytes of the integrals (memory diagnostics)
std::size_t MemoryBytes(const SurfaceIntegrals& integrals);

/// The assembled constraint matrix and, per row, the integral of its multiplier
struct AssembledConstraints {
    /// C: rows = multiplier true DOFs (all surface nodes x 3 components), columns = velocity true
    /// DOFs
    std::unique_ptr<mfem::HypreParMatrix> C;
    /// \f$W_{i,c} = \int \tilde M_i\f$ for every row (multiplier true-DOF vector). The shape
    /// functions sum to 1, so these are also the row sums of D. Used by the checks and the stress
    /// diagnostics.
    mfem::Vector row_integrals;
    /// Number of local element contributions to each row, summed over the ranks (multiplier
    /// true-DOF vector). Rows with zero activity are empty: no multiplier lives there.
    mfem::Vector row_activity;
    /// Non-mortar elements of this rank whose nodes are all constrained at a lower level (for some
    /// tied component), covered by extending a neighbouring element's multiplier (see
    /// AssembleMortarConstraints)
    int num_extended_elements = 0;
    /// Such elements for which no neighbouring element on this rank had a kept node: no multiplier
    /// tests their area (reported; should be 0)
    int num_elements_without_multiplier = 0;
};

/**
 * @brief Integrate D and A^m on this rank's non-mortar elements and assemble C (collective)
 *
 * @param surface      Surface elements, nodes and the multiplier space
 * @param integrals    IntegrateSurface() of the same surface
 * @param velocity_fes The velocity space (defines the columns of C)
 * @param mask         Active face pairs and components; rows of inactive ties are not created
 * @param constrained_elsewhere Per surface node and velocity component: fixed by an ordinary
 *                     essential BC of another BC table (empty: none). Such nodes are treated like
 *                     a lower level of the hierarchy and lose their multiplier for that component;
 *                     otherwise their rows would only couple known values and become empty.
 * @return C and the row integrals
 */
AssembledConstraints
AssembleMortarConstraints(PeriodicSurface& surface,
                          const SurfaceIntegrals& integrals,
                          mfem::ParFiniteElementSpace& velocity_fes,
                          const PeriodicityMask& mask,
                          const std::vector<std::array<bool, 3>>& constrained_elsewhere = {});

} // namespace exaconstit::periodic
