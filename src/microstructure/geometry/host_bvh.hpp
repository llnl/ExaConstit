#pragma once

#include "axom/core/Array.hpp"
#include "axom/core/ArrayView.hpp"
#include "axom/primal/geometry/BoundingBox.hpp"
#include "axom/primal/geometry/Point.hpp"
#include "axom/spin/BVH.hpp"

/**
 * @file host_bvh.hpp
 * @brief The host (axom::SEQ_EXEC) BVH of the generator, built and queried only through the
 * functions below, which are compiled in exactly one translation unit (host_bvh.cpp).
 *
 * A BVH (bounding volume hierarchy) is a tree of nested bounding boxes that lets a search skip
 * boxes that are provably too far away. Several parts of the generator need one on the host: the
 * element boxes of MaterialPointLocator, the triangle boxes of BoundaryClearance, the searches of
 * seed_element_locator.cpp, and the per-bin seed trees of SeedIndex<axom::SEQ_EXEC, ...>.
 *
 * **Why one translation unit.** In a CUDA/HIP build every generator source is compiled as device
 * code, so Axom's AXOM_LAMBDA loops inside BVH::initialize, findPoints and findBoundingBoxes are
 * nvcc "extended" __host__ __device__ lambdas. nvcc calls such a lambda on the host through a
 * wrapper whose function pointers live in per-file (anonymous namespace) variables, while the
 * template functions around it are shared between files and the linker keeps one copy of each.
 * When two files instantiate the same Axom template and inline it differently, the linker can
 * combine pieces from both files: the wrapper is filled in through one file's variables and
 * called through the other's, which are still null, and the program crashes on the host even
 * with exec = "cpu" (seen as a null call in LinearBVH::findCandidatesImpl). Instantiating the
 * host BVH operations in a single file removes the possibility. New host BVH code must therefore
 * call these functions instead of BVH::initialize / findPoints / findBoundingBoxes.
 *
 * Box and point arrays are host pointers. All functions run on the host and are not collective.
 */

namespace exaconstit::microstructure {

/** @brief The host BVH type (3D, sequential, double precision). */
using HostBvh = axom::spin::BVH<3, axom::SEQ_EXEC, double>;
/** @brief A 3D point of the host BVH queries. */
using HostBvhPoint = axom::primal::Point<double, 3>;
/** @brief An axis-aligned 3D box of the host BVH. */
using HostBvhBox = axom::primal::BoundingBox<double, 3>;

/**
 * @brief Builds `bvh` over `num_boxes` boxes (BVH::initialize; the leaves are numbered by the box
 * index 0..num_boxes-1). Uses the BVH's allocator id as set by the caller.
 *
 * @param bvh       the tree to (re)build.
 * @param boxes     host array of num_boxes boxes.
 * @param num_boxes number of boxes, >= 1 (Axom pads a single box with an invalid one).
 */
void HostBvhInitialize(HostBvh& bvh, const HostBvhBox* boxes, axom::IndexType num_boxes);

/**
 * @brief Candidate boxes that contain each point (BVH::findPoints). Candidates of point j are
 * candidates[offsets[j] .. offsets[j] + counts[j]), as box indices.
 *
 * @param bvh        a tree built with HostBvhInitialize.
 * @param offsets    output, size num_points (host).
 * @param counts     output, size num_points (host).
 * @param candidates output, resized by Axom.
 * @param num_points number of query points.
 * @param points     host array of num_points points.
 */
void HostBvhFindPoints(const HostBvh& bvh,
                       axom::ArrayView<axom::IndexType> offsets,
                       axom::ArrayView<axom::IndexType> counts,
                       axom::Array<axom::IndexType>& candidates,
                       axom::IndexType num_points,
                       const HostBvhPoint* points);

/**
 * @brief Candidate boxes that overlap each query box (BVH::findBoundingBoxes). Same output
 * layout as HostBvhFindPoints.
 *
 * @param bvh         a tree built with HostBvhInitialize.
 * @param offsets     output, size num_queries (host).
 * @param counts      output, size num_queries (host).
 * @param candidates  output, resized by Axom.
 * @param num_queries number of query boxes.
 * @param queries     host array of num_queries boxes.
 */
void HostBvhFindBoundingBoxes(const HostBvh& bvh,
                              axom::ArrayView<axom::IndexType> offsets,
                              axom::ArrayView<axom::IndexType> counts,
                              axom::Array<axom::IndexType>& candidates,
                              axom::IndexType num_queries,
                              const HostBvhBox* queries);

} // namespace exaconstit::microstructure
