#include "periodic_bcs/plane_polygon.hpp"

#include "mfem.hpp"

#if defined(EXACONSTIT_USE_AXOM)
#include "axom/primal.hpp"
#endif

#include <algorithm>
#include <cmath>

namespace exaconstit::periodic {

double PolygonArea(const std::vector<std::array<double, 2>>& polygon) {
    double twice = 0.0;
    const size_t n = polygon.size();
    for (size_t k = 0; k < n; k++) {
        const auto& p = polygon[k];
        const auto& q = polygon[(k + 1) % n];
        twice += p[0] * q[1] - q[0] * p[1];
    }
    return 0.5 * std::abs(twice);
}

double ElementArea(const PlanePoints& a, int na) {
    return PolygonArea(std::vector<std::array<double, 2>>(a.begin(), a.begin() + na));
}

std::vector<std::array<double, 2>>
OverlapPolygon(const PlanePoints& a, int na, const PlanePoints& b, int nb) {
#if defined(EXACONSTIT_USE_AXOM)
    using Polygon = axom::primal::Polygon<double, 2, axom::primal::PolygonArray::Static, 12>;
    // Length scale and origin of the non-mortar element
    const std::array<double, 2> origin = a[0];
    double scale = 0.0;
    for (int k = 1; k < na; k++) {
        scale = std::max(scale, std::hypot(a[k][0] - origin[0], a[k][1] - origin[1]));
    }
    MFEM_VERIFY(scale > 0.0, "Mortar overlap: degenerate non-mortar element");
    auto make = [&](const PlanePoints& pts, int n) {
        Polygon poly;
        for (int k = 0; k < n; k++) {
            poly.addVertex(axom::primal::Point<double, 2>{(pts[k][0] - origin[0]) / scale,
                                                          (pts[k][1] - origin[1]) / scale});
        }
        if (poly.signedArea() < 0.0) {
            poly.reverseOrientation();
        }
        return poly;
    };
    const Polygon overlap = axom::primal::clip(make(a, na), make(b, nb));
    std::vector<std::array<double, 2>> result;
    for (int k = 0; k < overlap.numVertices(); k++) {
        result.push_back({origin[0] + scale * overlap[k][0], origin[1] + scale * overlap[k][1]});
    }
    return result;
#else
    MFEM_ABORT("Periodic boundary conditions need ExaConstit built with Axom (AXOM_DIR)");
    return {};
#endif
}

} // namespace exaconstit::periodic
