#pragma once

#include "mfem.hpp"

#include <array>
#include <string>
#include <vector>

/**
 * @file periodic_box.hpp
 * @brief Geometry of an axis-aligned box RVE and the corner / edge / face hierarchy of its boundary
 *
 * Periodic boundary conditions tie opposite faces of the representative volume element (RVE).
 * ExaConstit supports an axis-aligned box \f$[X^{min}_0, X^{max}_0] \times [X^{min}_1, X^{max}_1]
 * \times [X^{min}_2, X^{max}_2]\f$ in the reference configuration (theory manual
 * `doc/periodic_bcs_theory.md`, §2.1). Its boundary splits into three levels of entities (§10.1,
 * the "wirebasket" hierarchy):
 * - 8 corners, pinned by essential conditions;
 * - 12 edges, tied in groups of 4 parallel edges by a 1D (edge) mortar;
 * - 6 faces, tied in pairs of opposite faces by a 2D (face) mortar.
 * Every boundary node is constrained once, at the lowest-dimensional entity it lies on: a corner
 * node by the corner condition, a node inside an edge by the edge mortar, a node inside a face by
 * the face mortar.
 *
 * Numbering used by all periodic BC code (`axis` is 0, 1, 2 for x, y, z; `side` is 0 for the
 * minimum and 1 for the maximum coordinate):
 * - face   = 2 * axis + side.
 *   The minimum face of each pair is the non-mortar side, where the Lagrange multipliers live
 *   (\f$\Gamma^-\f$ in the theory manual), and the maximum face is the mortar side
 *   (\f$\Gamma^+\f$). The periodic map translates the minimum face onto the maximum one:
 *   \f$\Pi(X) = X + L_{axis} \hat e_{axis}\f$ with \f$L_{axis}\f$ the box length (§1.3).
 * - edge   = 4 * axis + side_b + 2 * side_c, for the edge parallel to `axis`, where b < c are the
 *   two other axes. The edge with side_b = side_c = 0 is the reference (mortar) edge of its group;
 *   the other three are non-mortar edges tied to it.
 * - corner = side_x + 2 * side_y + 4 * side_z. Corner 0, at the minimum of every axis, is the
 *   anchor corner (§12.3).
 *
 * All geometry comes from the reference coordinates (SimulationState::GetRefCoords()), never from
 * the moving mesh: the constraints are built on the reference faces and stay fixed for the whole
 * run (§3.3–3.5). After a restart the mesh nodes hold the current configuration, so the mesh
 * vertices must not be used for this.
 */

namespace exaconstit::periodic {

/// Location of a point relative to the box: for each axis 0 (on the minimum face), 1 (on the
/// maximum face) or -1 (strictly between)
struct BoxLocation {
    /// side[axis]: 0, 1 or -1 as above
    std::array<int, 3> side = {-1, -1, -1};

    /// Number of box faces the point lies on: 0 inside, 1 on a face, 2 on an edge, 3 at a corner
    int NumFaces() const {
        return (side[0] >= 0) + (side[1] >= 0) + (side[2] >= 0);
    }
};

/// Face numbers of the box boundary attributes, or the reason they do not form a box
struct BoundaryAttributeFaces {
    /// face_of_attribute[a - 1] = box face (2 * axis + side) of boundary attribute a, or -1 if no
    /// boundary element carries the attribute
    std::vector<int> face_of_attribute;
    /// Empty when every boundary element lies on exactly one box face, each attribute on one face,
    /// and all six faces are present; otherwise a description of the first problem found
    std::string error;
};

/**
 * @brief Find which box face each boundary attribute covers (collective)
 *
 * A boundary element lies on face (axis, side) when all its nodes have reference coordinate
 * `axis` equal to the box bound of that side, within `tol`. Votes are summed over the ranks, so
 * every rank returns the same result.
 *
 * @param ref_coords Reference nodal coordinates (vector H1 space of the mesh)
 * @param lower      Box minimum per axis
 * @param upper      Box maximum per axis
 * @param tol        Absolute coordinate tolerance
 * @return The attribute to face table, with `error` set if the boundary is not an axis-aligned box
 *         with every attribute on a single face
 */
BoundaryAttributeFaces MapBoundaryAttributesToFaces(const mfem::ParGridFunction& ref_coords,
                                                    const std::array<double, 3>& lower,
                                                    const std::array<double, 3>& upper,
                                                    double tol);

/**
 * @brief Axis-aligned box RVE: its bounds, boundary attributes and entity numbering
 *
 * Built once at setup from the reference coordinates (collective: two `MPI_Allreduce` of the
 * bounds, one of the largest attribute, one of a table of size (number of boundary attributes) x 7
 * and one of a table of that size). Holds O(number of boundary attributes) data on every rank,
 * independent of the mesh size and of the number of ranks.
 */
class PeriodicBox {
public:
    /**
     * @brief Measure the box and match boundary attributes to its faces (collective)
     *
     * Aborts if the boundary is not an axis-aligned box whose boundary attributes each cover part
     * of one face (MapBoundaryAttributesToFaces()).
     *
     * @param ref_coords Reference nodal coordinates (SimulationState::GetRefCoords())
     * @param relative_tolerance Tolerance for "on a face / edge / corner", relative to the box
     *        diagonal (`[Mesh] periodic_tolerance`)
     */
    explicit PeriodicBox(const mfem::ParGridFunction& ref_coords,
                         double relative_tolerance = 1.0e-10);

    /// Minimum reference coordinate along an axis
    double GetLower(int axis) const {
        return m_lower[axis];
    }

    /// Maximum reference coordinate along an axis
    double GetUpper(int axis) const {
        return m_upper[axis];
    }

    /// Box length \f$L_{axis}\f$ along an axis
    double GetLength(int axis) const {
        return m_upper[axis] - m_lower[axis];
    }

    /// Absolute tolerance used to decide whether a coordinate is on a box face
    double GetTolerance() const {
        return m_tol;
    }

    /// Box face (2 * axis + side) covered by boundary attribute `attr` (1-based), -1 if no boundary
    /// element carries the attribute or the attribute is out of range
    int GetFaceOfAttribute(int attr) const {
        if (attr < 1 || attr > static_cast<int>(m_face_of_attribute.size())) {
            return -1;
        }
        return m_face_of_attribute[attr - 1];
    }

    /// Which faces a reference point lies on
    BoxLocation Locate(const double* X) const;

    /// Face number of (axis, side)
    static int FaceIndex(int axis, int side) {
        return 2 * axis + side;
    }

    /// Name of box face `face` for user messages, e.g. "x minimum" (face numbers are internal)
    static std::string FaceName(int face) {
        return std::string(1, "xyz"[face / 2]) + (face % 2 == 0 ? " minimum" : " maximum");
    }

    /// Edge number of the edge parallel to `axis` at the given sides of the two other axes (b < c)
    static int EdgeIndex(int axis, int side_b, int side_c) {
        return 4 * axis + side_b + 2 * side_c;
    }

    /// Corner number of the corner at the given side of every axis
    static int CornerIndex(int side_x, int side_y, int side_z) {
        return side_x + 2 * side_y + 4 * side_z;
    }

    /// The two axes other than `axis`, in increasing order
    static std::array<int, 2> OtherAxes(int axis) {
        return axis == 0 ? std::array<int, 2>{1, 2}
                         : (axis == 1 ? std::array<int, 2>{0, 2} : std::array<int, 2>{0, 1});
    }

private:
    /// Box minimum per axis
    std::array<double, 3> m_lower;
    /// Box maximum per axis
    std::array<double, 3> m_upper;
    /// Absolute coordinate tolerance: relative_tolerance x the box diagonal
    double m_tol;
    /// Box face of each boundary attribute (index attribute - 1), size = largest attribute
    std::vector<int> m_face_of_attribute;
};

} // namespace exaconstit::periodic
