#pragma once

#include "mfem.hpp"

#include <array>
#include <vector>

#include "periodic_bcs/periodic_box.hpp"
#include "periodic_bcs/periodic_surface.hpp"

/**
 * @file mortar_pairing.hpp
 * @brief Find, for every non-mortar surface element, the mortar elements it overlaps across the
 *        periodic map, and bring copies of them to the non-mortar element's rank
 *
 * The coupling matrix \f$A^m_{ik} = \int_{\Gamma^-} \mu_i (N^+_k \circ \Pi)\, d\Gamma\f$ (theory
 * manual `doc/periodic_bcs_theory.md`, (6.3)) needs, on the rank that owns a non-mortar element,
 * the mortar elements whose periodic image overlaps it. Those can live on any rank. Opposite faces
 * of an axis-aligned box differ only by the translation \f$\Pi\f$ along the face normal, so after
 * dropping the normal coordinate both faces live in the same plane, and the search is a 2D overlap
 * search between two sets of polygons (1D intervals for the box edges).
 *
 * The search is a rendezvous, done once at setup:
 * 1. Each pairing problem (3 face pairs, and 3 non-mortar edges against the reference edge for each
 *    of the 3 edge directions) covers its plane with a grid of tiles, about DEFAULT_TILE_ELEMENTS
 *    elements of the larger side (non-mortar or mortar) per tile, the tiles about square. Every
 * tile is assigned to a rank by a hash, so the work spreads over all ranks.
 * 2. Each rank sends a copy of each of its surface elements to the owners of the tiles its bounding
 *    box touches (SparseExchange, so only the ranks that actually exchange data talk).
 * 3. A tile owner tests every non-mortar copy against every mortar copy of the tile. A pair is
 *    handled by exactly one tile: the one containing the lower corner of the intersection of the
 * two bounding boxes, which both elements were sent to. Pairs whose clipped overlap (faces) or
 *    overlapping length (edges) is positive are sent back to the non-mortar element's rank.
 * The tiles are the spatial index: with a bounded number of elements per tile, testing all pairs of
 * a tile costs O(DEFAULT_TILE_ELEMENTS^2), and no tree is needed.
 *
 * Why every overlapping pair is found exactly once: the tile index is a non-decreasing function of
 * the coordinate, and each element is sent to every tile its bounding box touches. For a pair with
 * overlapping boxes, the lower corner of the box intersection lies inside both boxes, so both
 * elements reach the tile containing that corner, and that is the only tile that keeps the pair.
 *
 * Limits: the tiles are uniform. On a boundary mesh that is strongly graded or clustered, a few
 * tiles can hold many more elements than the target; MortarPairing::max_tile_elements reports the
 * largest tile so this shows up in the setup summary.
 *
 * The face partners are linear elements (at order p >= 2 the LOR elements), but the coupling
 * integrates the shape functions of their order-p elements (theory manual §9.7), so the velocity
 * true DOFs of those elements are listed once per element (MortarPairing::mortar_parents). At order
 * 1 the partner is its own order-p element and the list is filled locally; at order p >= 2 a second
 * exchange brings them from their ranks.
 *
 * Memory per rank is proportional to the elements of the tiles it owns plus its own elements and
 * their partners, so about (boundary elements) / P plus this rank's share. The partner copies are
 * needed only while the constraints are assembled.
 */

namespace exaconstit::periodic {

/// Default target number of elements (of the larger side) per rendezvous tile
constexpr int DEFAULT_TILE_ELEMENTS = 64;

/**
 * @brief Copy of one mortar-side element, as the non-mortar element's rank needs it
 *
 * Plane coordinates: for a face pair along `axis`, the two reference coordinates of the other axes
 * (b, c) = PeriodicBox::OtherAxes(axis), which the periodic map leaves unchanged. For a box edge
 * along `axis`, the coordinate along that axis (second entry 0).
 */
struct MortarPartner {
    /// mfem::Geometry::TRIANGLE, SQUARE or SEGMENT
    mfem::Geometry::Type geom = mfem::Geometry::INVALID;
    /// Plane coordinates of the vertices, in MFEM's vertex order of the geometry
    std::array<std::array<double, 2>, 4> plane_coords{};
    /// Velocity global true DOF of each vertex (first index) and component (second index)
    std::array<std::array<HYPRE_BigInt, 3>, 4> velocity_tdofs{};
    /// Face elements: rank and index (PeriodicSurface::GetFaceParents()) of the order-p element
    /// this linear element is part of, and the position of each vertex in that element's nodes
    int parent_rank = -1;
    /// Index of the parent in its rank's PeriodicSurface::GetFaceParents()
    int parent_index = -1;
    /// Position of each vertex among the parent's nodes (SurfaceParent::nodes)
    std::array<int, 4> parent_local = {-1, -1, -1, -1};
    /// Face elements: index of the parent's copy in MortarPairing::mortar_parents (set on the
    /// receiving rank)
    int parent_copy = -1;
};

/// Copy of the order-p element of mortar partners, as the non-mortar rank needs it
struct MortarParentCopy {
    /// mfem::Geometry::TRIANGLE or SQUARE
    mfem::Geometry::Type geom = mfem::Geometry::INVALID;
    /// Velocity global true DOFs of its nodes (SurfaceParent::nodes order), per component
    std::vector<std::array<HYPRE_BigInt, 3>> velocity_tdofs;
};

/// Mortar partners of this rank's non-mortar elements
struct MortarPairing {
    /// face_partners[i]: partners of PeriodicSurface::GetFaceElements()[i] if it is a non-mortar
    /// (minimum side) face element; empty for mortar-side elements
    std::vector<std::vector<MortarPartner>> face_partners;
    /// edge_partners[i]: partners of PeriodicSurface::GetEdgeSegments()[i] if it lies on a
    /// non-mortar box edge; empty for segments of the reference edges
    std::vector<std::vector<MortarPartner>> edge_partners;
    /// The order-p elements of the face partners (MortarPartner::parent_copy), each once
    std::vector<MortarParentCopy> mortar_parents;
    /// Largest number of elements (both sides) in one rendezvous tile, over all ranks
    long long max_tile_elements = 0;
    /// Element copies this rank sent to tile owners
    long long copies_sent = 0;
};

/**
 * @brief Plane coordinates of a reference point for a face pair or a box edge (see MortarPartner)
 *
 * @param entity_is_edge true for a box edge, false for a face
 * @param axis           Face normal axis, or the axis the box edge runs along
 */
std::array<double, 2> PlaneCoordinates(const double* X, bool entity_is_edge, int axis);

/**
 * @brief Pair every non-mortar surface element with the mortar elements it overlaps (collective)
 *
 * @param box     Box geometry
 * @param surface This rank's surface elements and nodes
 * @param comm    The mesh's communicator (each exchange duplicates it)
 * @param tile_elements Target elements per tile (tests use small values to exercise many tiles)
 * @return The partners of each non-mortar element of this rank
 */
MortarPairing PairMortarElements(const PeriodicBox& box,
                                 const PeriodicSurface& surface,
                                 MPI_Comm comm,
                                 int tile_elements = DEFAULT_TILE_ELEMENTS);

} // namespace exaconstit::periodic
