#pragma once

#include "mfem.hpp"

#include <array>

/**
 * @file plane_element_map.hpp
 * @brief Map of a mortar face element in the plane of its face pair, and its inverse
 *
 * Used by the mortar assembly (mortar_assembly.cpp) to find the reference coordinates of the
 * quadrature points of the clipped element intersections.
 */

namespace exaconstit::periodic {

/// MFEM's linear element of a face geometry (shared, never modified)
inline const mfem::FiniteElement& LinearFaceElement(mfem::Geometry::Type geom) {
    static const mfem::Linear2DFiniteElement triangle;
    static const mfem::BiLinear2DFiniteElement square;
    MFEM_VERIFY(geom == mfem::Geometry::TRIANGLE || geom == mfem::Geometry::SQUARE,
                "Mortar assembly: unsupported face geometry " << geom);
    return geom == mfem::Geometry::TRIANGLE ? static_cast<const mfem::FiniteElement&>(triangle)
                                            : static_cast<const mfem::FiniteElement&>(square);
}

/**
 * @brief Map of a linear face element (triangle or quadrilateral) in the plane of its face pair,
 * with its inverse
 *
 * The map works in coordinates relative to the element's first vertex, so that its coordinates
 * are of the size of the element wherever the box lies.
 * - Triangles are affine and inverted exactly.
 * - Quadrilaterals (bilinear) use MFEM's Newton inverse (mfem::InverseElementTransformation).
 *   It stops when the physical residual is below NEWTON_TOLERANCE times the size of the point's
 *   coordinates (MFEM: phys_rtol * |pt|_inf), which the shift makes the point's distance from the
 *   element's first vertex, between 0 and the element diameter; near that vertex only the second
 *   test ends Newton: the reference-space Newton step below NEWTON_TOLERANCE. Newton converges
 *   quadratically, so the result is usually far more accurate than that. A tolerance near
 *   machine precision is below what round-off allows: the Newton inverse then reports no
 *   convergence.
 *
 * Points slightly outside the element (round-off of the clipped intersection polygons) are
 * accepted.
 */
class PlaneElementMap {
public:
    /// @param geom Triangle or square
    /// @param pts  Plane coordinates of the vertices, in MFEM's vertex order
    PlaneElementMap(mfem::Geometry::Type geom, const std::array<std::array<double, 2>, 4>& pts)
        : m_fe(LinearFaceElement(geom)), m_inverse(&m_trans), m_origin(pts[0]) {
        const int nv = m_fe.GetDof();
        mfem::DenseMatrix point_mat(2, nv);
        for (int k = 0; k < nv; k++) {
            point_mat(0, k) = pts[k][0] - m_origin[0];
            point_mat(1, k) = pts[k][1] - m_origin[1];
        }
        m_trans.SetFE(&m_fe);
        m_trans.SetPointMat(point_mat);
        m_inverse.SetPhysicalRelTol(NEWTON_TOLERANCE);
        m_inverse.SetReferenceTol(NEWTON_TOLERANCE);
        if (geom == mfem::Geometry::TRIANGLE) {
            // The linear triangle map is affine: x = p0 + [p1 - p0, p2 - p0] xi, inverted exactly
            m_affine = true;
            const double a = point_mat(0, 1), b = point_mat(0, 2);
            const double c = point_mat(1, 1), d = point_mat(1, 2);
            const double det = a * d - b * c;
            // Scale-free: det = |e1| |e2| sin(angle); a triangle whose sine is below 1e-14 is
            // degenerate to round-off (the tests use aspect ratios up to 1e6)
            MFEM_VERIFY(det * det > 1e-28 * (a * a + c * c) * (b * b + d * d),
                        "Mortar assembly: degenerate face triangle");
            m_inv = {d / det, -b / det, -c / det, a / det};
        }
    }

    /// Reference coordinates of a point of the plane
    mfem::IntegrationPoint ReferencePoint(double x, double y) {
        mfem::IntegrationPoint ip;
        const double dx = x - m_origin[0], dy = y - m_origin[1];
        if (m_affine) {
            ip.Set2(m_inv[0] * dx + m_inv[1] * dy, m_inv[2] * dx + m_inv[3] * dy);
            return ip;
        }
        mfem::Vector pt({dx, dy});
        const int result = m_inverse.Transform(pt, ip);
        MFEM_VERIFY(result != mfem::InverseElementTransformation::Unknown,
                    "Mortar assembly: could not invert a face element map");
        return ip;
    }

    /// Plane point of reference point ip (the forward map)
    std::array<double, 2> PhysicalPoint(const mfem::IntegrationPoint& ip) {
        mfem::Vector x(2);
        m_trans.Transform(ip, x);
        return {x(0) + m_origin[0], x(1) + m_origin[1]};
    }

    /// MFEM's linear element of the geometry (LinearFaceElement())
    const mfem::FiniteElement& Element() const {
        return m_fe;
    }

    /// The element's transformation, in coordinates relative to its first vertex (for Jacobians)
    mfem::IsoparametricTransformation& Transformation() {
        return m_trans;
    }

private:
    /// Newton tolerances of the bilinear inverse (relative physical residual, reference step)
    static constexpr double NEWTON_TOLERANCE = 1.0e-8;

    const mfem::FiniteElement& m_fe;
    /// The (bi)linear map, relative to m_origin
    mfem::IsoparametricTransformation m_trans;
    /// MFEM's Newton inverse of m_trans (quadrilaterals)
    mfem::InverseElementTransformation m_inverse;
    std::array<double, 2> m_origin;   ///< The first vertex; the map works relative to it
    bool m_affine = false;            ///< Triangle: exact affine inverse
    std::array<double, 4> m_inv = {}; ///< Inverse of the triangle's Jacobian, row major
};

} // namespace exaconstit::periodic
