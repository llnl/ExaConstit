#pragma once

#include <array>
#include <vector>

/**
 * @file plane_polygon.hpp
 * @brief Overlap of two convex polygons in the plane of a face pair
 *
 * The one place that clips a non-mortar element against a mortar element (Sutherland-Hodgman, via
 * `axom::primal::clip`). Axom's clipping tolerance is an absolute length (1e-10), so the polygons
 * are first translated to the non-mortar element's first vertex and scaled by its size: the
 * tolerance then becomes 1e-10 of the element size, whatever the length unit of the mesh. The
 * result is mapped back to the original coordinates. Both polygons are made counter-clockwise first
 * (opposite faces seen in one plane have opposite orientations).
 *
 * Needs ExaConstit built with Axom; without it, every function aborts.
 */

namespace exaconstit::periodic {

/// Plane coordinates of up to four polygon vertices
using PlanePoints = std::array<std::array<double, 2>, 4>;

/**
 * @brief Vertices of the overlap of two convex polygons, counter-clockwise (empty if they do not
 *        overlap)
 *
 * @param a  Vertices of the first polygon (the non-mortar element; it sets the length scale)
 * @param na Number of vertices of a (3 or 4)
 * @param b  Vertices of the second polygon
 * @param nb Number of vertices of b (3 or 4)
 */
std::vector<std::array<double, 2>>
OverlapPolygon(const PlanePoints& a, int na, const PlanePoints& b, int nb);

/// Area of a polygon given by its vertices (any orientation)
double PolygonArea(const std::vector<std::array<double, 2>>& polygon);

/// Area of a convex element given by up to four vertices (any orientation)
double ElementArea(const PlanePoints& a, int na);

} // namespace exaconstit::periodic
