/*
 * Implementation of the host BVH functions (host_bvh.hpp). This is the only translation unit that
 * instantiates the host BVH's build and queries; the file comment of host_bvh.hpp explains why
 * that matters in CUDA/HIP builds.
 */
#include "microstructure/geometry/host_bvh.hpp"

namespace exaconstit::microstructure {

/*
 * HostBvhInitialize
 *
 * Forwards to BVH::initialize (spin/BVH.hpp:426) with a host pointer, the one box container type
 * every host caller uses, so a single instantiation of the build exists in the program.
 */
void HostBvhInitialize(HostBvh& bvh, const HostBvhBox* boxes, axom::IndexType num_boxes) {
    bvh.initialize(boxes, num_boxes);
}

/*
 * HostBvhFindPoints
 *
 * Forwards to BVH::findPoints (spin/BVH.hpp:482), the box-contains-point traversal.
 */
void HostBvhFindPoints(const HostBvh& bvh,
                       axom::ArrayView<axom::IndexType> offsets,
                       axom::ArrayView<axom::IndexType> counts,
                       axom::Array<axom::IndexType>& candidates,
                       axom::IndexType num_points,
                       const HostBvhPoint* points) {
    bvh.findPoints(offsets, counts, candidates, num_points, points);
}

/*
 * HostBvhFindBoundingBoxes
 *
 * Forwards to BVH::findBoundingBoxes (spin/BVH.hpp:542), the box-overlaps-box traversal.
 */
void HostBvhFindBoundingBoxes(const HostBvh& bvh,
                              axom::ArrayView<axom::IndexType> offsets,
                              axom::ArrayView<axom::IndexType> counts,
                              axom::Array<axom::IndexType>& candidates,
                              axom::IndexType num_queries,
                              const HostBvhBox* queries) {
    bvh.findBoundingBoxes(offsets, counts, candidates, num_queries, queries);
}

} // namespace exaconstit::microstructure
