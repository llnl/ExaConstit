#pragma once

#include <array>

#include "periodic_bcs/periodic_box.hpp"

/**
 * @file periodicity_mask.hpp
 * @brief Which periodic ties are active, per face pair and velocity component (§12)
 *
 * Full periodicity ties all three face pairs in all three velocity components. Partial periodicity
 * (§12.1: uniaxial tests with free lateral contraction, laminates, ...) ties fewer. The user gives
 * a component code for each face pair (`essential_comps` of `[[BCs.periodic_bcs]]`, decoded like
 * every ExaConstit essential BC: 1 X, 2 Y, 3 Z, 4 XY, 5 YZ, 6 XZ, 7 XYZ, 0 none). Everything else
 * follows from it, by the rules of §12.2–12.3:
 * - face pair `axis` ties component c when its code contains c;
 * - the 4 box edges parallel to `axis` are tied in component c when both perpendicular face pairs
 *   tie c (the edge mortar assumes both directions are periodic);
 * - the anchor corner (corner 0, at the minimum of every axis) is pinned in every component, so
 *   rigid translation is always removed; the other corners are pinned in component c when any face
 *   pair ties c (each corner touches one face of every pair).
 * A node keeps its multiplier on an element unless the same component is tied at a lower level of
 * the hierarchy (DropsMultiplier()). So when the box edges are not tied, the face mortar ties the
 * face perimeter itself; with full periodicity this is the usual "edges and corners are dropped".
 */

namespace exaconstit::periodic {

/// Active face pairs and components of the periodic constraint, with the rules derived from them
/// (see the file documentation)
struct PeriodicityMask {
    /// face_pair[axis][c]: face pair normal to `axis` ties velocity component c
    std::array<std::array<bool, 3>, 3> face_pair = {
        {{true, true, true}, {true, true, true}, {true, true, true}}};

    /// Full periodicity (the default)
    static PeriodicityMask Full() {
        return PeriodicityMask{};
    }

    /// The 4 box edges parallel to `axis` tie component c
    bool EdgeGroupTies(int axis, int c) const {
        const auto other = PeriodicBox::OtherAxes(axis);
        return face_pair[other[0]][c] && face_pair[other[1]][c];
    }

    /// Corner `corner` (PeriodicBox::CornerIndex) is pinned in component c
    bool CornerPinned(int corner, int c) const {
        return corner == 0 || face_pair[0][c] || face_pair[1][c] || face_pair[2][c];
    }

    /**
     * @brief Whether a node at `location` loses its multiplier for component c because a lower
     *        level of the hierarchy already constrains that component there
     *
     * For a face element: true at a pinned corner, or on a box edge whose group ties c. For a box
     * edge segment: true at a pinned corner.
     */
    bool DropsMultiplier(const BoxLocation& location, int c) const {
        const int num_faces = location.NumFaces();
        if (num_faces == 3) {
            const auto& s = location.side;
            return CornerPinned(PeriodicBox::CornerIndex(s[0], s[1], s[2]), c);
        }
        if (num_faces == 2) {
            for (int axis = 0; axis < 3; axis++) {
                if (location.side[axis] < 0) { // the edge runs along this axis
                    return EdgeGroupTies(axis, c);
                }
            }
        }
        return false;
    }
};

} // namespace exaconstit::periodic
