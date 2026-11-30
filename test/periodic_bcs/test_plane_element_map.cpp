/**
 * @file test_plane_element_map.cpp
 * @brief Checks the inverse of the plane map of a mortar face element (plane_element_map.hpp)
 *
 * The mortar assembly finds the reference coordinates of every quadrature point of a clipped
 * element intersection. Unstructured tet meshes have skinny face triangles, where MFEM's Newton
 * inverse with a near machine precision tolerance reported no convergence and aborted the setup
 * (148,665-tet gmsh cube, 4 ranks). Checked here:
 * - triangles, from a well shaped one to an aspect ratio of 1e6, in units from 1e-6 to 1e6: the
 *   vertices, edge points and interior points map back to their reference coordinates to
 *   round-off, and points just outside the triangle (round-off of the clipped polygons) are
 *   accepted and stay affine;
 * - a general bilinear quadrilateral, at the origin and 1e4 element sizes away from it: interior
 *   and boundary points map back within the Newton tolerance (MFEM's physical tolerance is relative
 *   to the point's coordinates, so the map works relative to the element's first vertex);
 * - quadrilateral points just outside the element (round-off of the clipped polygons, which MFEM's
 *   Newton may report as outside) and points at or within 1e-12 of its first vertex (where the
 *   physical tolerance is about zero and only the reference-step test ends Newton) are accepted.
 */
#include <cmath>
#include <limits>
#include <vector>

#include "periodic_bcs/plane_element_map.hpp"
#include <gtest/gtest.h>

namespace {

using exaconstit::periodic::PlaneElementMap;
using Points = std::array<std::array<double, 2>, 4>;

/// Plane point of reference point (xi, eta), through the element's own forward map
std::array<double, 2> Forward(PlaneElementMap& map, double xi, double eta) {
    mfem::IntegrationPoint ip;
    ip.Set2(xi, eta);
    return map.PhysicalPoint(ip);
}

TEST(PlaneElementMap, SkinnyTrianglesInvertExactly) {
    // Reference points: vertices, edge points, interior, and just outside (by 1e-13)
    const double ref[][2] = {{0.0, 0.0},
                             {1.0, 0.0},
                             {0.0, 1.0},
                             {0.5, 0.0},
                             {0.5, 0.5},
                             {0.0, 0.25},
                             {1.0 / 3, 1.0 / 3},
                             {0.1, 0.7},
                             {-1e-13, 0.5},
                             {0.5, -1e-13},
                             {0.5 + 1e-13, 0.5}};
    for (double aspect : {1.0, 1e2, 1e4, 1e6}) {
        for (double unit : {1e-6, 1.0, 1e6}) {
            // A triangle with one short side (length 1 / aspect), rotated and shifted
            const double c = std::cos(0.7), s = std::sin(0.7);
            const double local[3][2] = {{0.0, 0.0}, {1.0, 0.0}, {0.3, 1.0 / aspect}};
            Points pts{};
            for (int k = 0; k < 3; k++) {
                pts[k] = {unit * (3.0 + c * local[k][0] - s * local[k][1]),
                          unit * (-2.0 + s * local[k][0] + c * local[k][1])};
            }
            PlaneElementMap map(mfem::Geometry::TRIANGLE, pts);
            for (const auto& r : ref) {
                const auto x = Forward(map, r[0], r[1]);
                const mfem::IntegrationPoint ip = map.ReferencePoint(x[0], x[1]);
                // Round-off of the physical coordinates (about 1e-16 of |x|, |x| ~ 4 unit)
                // grows by the inverse Jacobian, of norm ~ aspect / unit
                const double tol = 64.0 * 4.0 * aspect * std::numeric_limits<double>::epsilon();
                EXPECT_NEAR(ip.x, r[0], tol) << "aspect " << aspect << " unit " << unit;
                EXPECT_NEAR(ip.y, r[1], tol) << "aspect " << aspect << " unit " << unit;
            }
        }
    }
}

TEST(PlaneElementMap, BilinearQuadrilateralInvertsWithinTheTolerance) {
    // The offset puts the element far from the origin, 1e4 element sizes away: MFEM's physical
    // tolerance is relative to the point's coordinates, which the map makes element-relative
    for (double unit : {1e-6, 1.0, 1e6}) {
        for (double offset : {0.0, 1e4}) {
            const double o = unit * offset;
            const Points pts{{{o + unit * 0.0, o + unit * 0.0},
                              {o + unit * 2.0, o + unit * 0.3},
                              {o + unit * 2.4, o + unit * 1.9},
                              {o + unit * -0.2, o + unit * 1.2}}};
            PlaneElementMap map(mfem::Geometry::SQUARE, pts);
            for (double xi : {0.0, 0.1, 0.5, 0.93, 1.0}) {
                for (double eta : {0.0, 0.27, 0.6, 1.0}) {
                    const auto x = Forward(map, xi, eta);
                    const mfem::IntegrationPoint ip = map.ReferencePoint(x[0], x[1]);
                    EXPECT_NEAR(ip.x, xi, 1e-8) << "unit " << unit << " offset " << offset;
                    EXPECT_NEAR(ip.y, eta, 1e-8) << "unit " << unit << " offset " << offset;
                }
            }
        }
    }
}

TEST(PlaneElementMap, QuadrilateralRoundOffPointsAndTheFirstVertex) {
    for (double unit : {1e-6, 1.0, 1e6}) {
        const Points pts{{{unit * 0.0, unit * 0.0},
                          {unit * 2.0, unit * 0.3},
                          {unit * 2.4, unit * 1.9},
                          {unit * -0.2, unit * 1.2}}};
        PlaneElementMap map(mfem::Geometry::SQUARE, pts);
        // Edge points pushed outward by a few ulps of the element size
        const double eps = 1e-13;
        for (const auto& [xi, eta] : std::vector<std::array<double, 2>>{
                 {-eps, 0.4}, {1.0 + eps, 0.7}, {0.3, -eps}, {0.6, 1.0 + eps}, {-eps, -eps}}) {
            const auto x = Forward(map, xi, eta);
            const mfem::IntegrationPoint ip = map.ReferencePoint(x[0], x[1]);
            EXPECT_NEAR(ip.x, xi, 1e-8) << "unit " << unit;
            EXPECT_NEAR(ip.y, eta, 1e-8) << "unit " << unit;
        }
        // The first vertex itself and points within 1e-12 of it
        for (const auto& [xi, eta] : std::vector<std::array<double, 2>>{
                 {0.0, 0.0}, {1e-12, 0.0}, {0.0, 1e-12}, {1e-12, 1e-12}}) {
            const auto x = Forward(map, xi, eta);
            const mfem::IntegrationPoint ip = map.ReferencePoint(x[0], x[1]);
            EXPECT_NEAR(ip.x, xi, 1e-8) << "unit " << unit;
            EXPECT_NEAR(ip.y, eta, 1e-8) << "unit " << unit;
        }
    }
}

} // namespace
