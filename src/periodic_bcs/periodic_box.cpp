#include "periodic_bcs/periodic_box.hpp"

#include "utilities/mechanics_log.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace exaconstit::periodic {

namespace {

/// Number of vote columns per attribute: the six faces and "on no single face"
constexpr int NUM_VOTES = 7;
constexpr int NOT_ON_A_FACE = 6;

/// Value of component `comp` of node `node` of the vector grid function, for either ordering
double NodeCoordinate(const mfem::ParGridFunction& coords, int node, int comp) {
    return coords(coords.ParFESpace()->DofToVDof(node, comp));
}

/// The single test of "this coordinate is on that box bound", shared by every classification
bool OnBound(double x, double bound, double tol) {
    return std::abs(x - bound) <= tol;
}

} // namespace

BoundaryAttributeFaces MapBoundaryAttributesToFaces(const mfem::ParGridFunction& ref_coords,
                                                    const std::array<double, 3>& lower,
                                                    const std::array<double, 3>& upper,
                                                    double tol) {
    const mfem::ParFiniteElementSpace& fes = *ref_coords.ParFESpace();
    const mfem::ParMesh& mesh = *fes.GetParMesh();
    MPI_Comm comm = fes.GetComm();
    ref_coords.HostRead();

    int max_attr = mesh.bdr_attributes.Size() ? mesh.bdr_attributes.Max() : 0;
    MPI_Allreduce(MPI_IN_PLACE, &max_attr, 1, MPI_INT, MPI_MAX, comm);

    // votes[(attr - 1) * NUM_VOTES + face]: boundary elements of attr lying on that face
    std::vector<long long> votes(static_cast<size_t>(max_attr) * NUM_VOTES, 0);
    // For elements off every face: the smallest distance of the element from a box face plane
    // (the largest node deviation from the closest bound), largest such value per attribute
    std::vector<double> off_face_distance(max_attr, 0.0);
    mfem::Array<int> dofs;
    for (int be = 0; be < mesh.GetNBE(); be++) {
        fes.GetBdrElementDofs(be, dofs);
        // The face an element lies on: some axis along which every node sits at one bound.
        int face = NOT_ON_A_FACE;
        double closest = std::numeric_limits<double>::max();
        for (int axis = 0; axis < 3 && face == NOT_ON_A_FACE; axis++) {
            for (int side = 0; side < 2; side++) {
                const double bound = side == 0 ? lower[axis] : upper[axis];
                double deviation = 0.0;
                for (int k = 0; k < dofs.Size(); k++) {
                    deviation = std::max(
                        deviation, std::abs(NodeCoordinate(ref_coords, dofs[k], axis) - bound));
                }
                closest = std::min(closest, deviation);
                // Same test as OnBound() for every node: all |x_k - bound| <= tol
                if (dofs.Size() > 0 && deviation <= tol) {
                    face = PeriodicBox::FaceIndex(axis, side);
                    break;
                }
            }
        }
        const int a = mesh.GetBdrAttribute(be) - 1;
        votes[static_cast<size_t>(a) * NUM_VOTES + face]++;
        if (face == NOT_ON_A_FACE) {
            off_face_distance[a] = std::max(off_face_distance[a], closest);
        }
    }
    MPI_Allreduce(
        MPI_IN_PLACE, votes.data(), static_cast<int>(votes.size()), MPI_LONG_LONG, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, off_face_distance.data(), max_attr, MPI_DOUBLE, MPI_MAX, comm);

    BoundaryAttributeFaces result;
    result.face_of_attribute.assign(max_attr, -1);
    std::array<bool, 6> face_present = {false, false, false, false, false, false};
    std::ostringstream error;
    for (int a = 0; a < max_attr && error.str().empty(); a++) {
        const long long* v = &votes[static_cast<size_t>(a) * NUM_VOTES];
        if (v[NOT_ON_A_FACE] > 0) {
            error << "boundary attribute " << a + 1 << " has " << v[NOT_ON_A_FACE]
                  << " boundary elements that do not lie on a face of the axis-aligned box "
                  << "(largest distance of such an element from the closest face plane: "
                  << off_face_distance[a] << ", tolerance " << tol << ")";
            break;
        }
        for (int f = 0; f < 6; f++) {
            if (v[f] == 0) {
                continue;
            }
            if (result.face_of_attribute[a] >= 0) {
                error << "boundary attribute " << a + 1 << " covers more than one box face (the "
                      << PeriodicBox::FaceName(result.face_of_attribute[a]) << " and the "
                      << PeriodicBox::FaceName(f)
                      << " faces); each attribute must lie on a single face";
                break;
            }
            result.face_of_attribute[a] = f;
            face_present[f] = true;
        }
    }
    for (int f = 0; f < 6 && error.str().empty(); f++) {
        if (!face_present[f]) {
            error << "no boundary element lies on the " << PeriodicBox::FaceName(f)
                  << " face of the box";
        }
    }
    result.error = error.str();
    return result;
}

PeriodicBox::PeriodicBox(const mfem::ParGridFunction& ref_coords, double relative_tolerance) {
    CALI_CXX_MARK_SCOPE("periodic_box_setup");
    const mfem::ParFiniteElementSpace& fes = *ref_coords.ParFESpace();
    MFEM_VERIFY(fes.GetVDim() == 3 && fes.GetParMesh()->Dimension() == 3,
                "Periodic boundary conditions need a 3D mesh and 3D reference coordinates");
    MPI_Comm comm = fes.GetComm();
    ref_coords.HostRead();

    for (int axis = 0; axis < 3; axis++) {
        m_lower[axis] = std::numeric_limits<double>::max();
        m_upper[axis] = std::numeric_limits<double>::lowest();
    }
    for (int node = 0; node < fes.GetNDofs(); node++) {
        for (int axis = 0; axis < 3; axis++) {
            const double x = NodeCoordinate(ref_coords, node, axis);
            m_lower[axis] = std::min(m_lower[axis], x);
            m_upper[axis] = std::max(m_upper[axis], x);
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, m_lower.data(), 3, MPI_DOUBLE, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, m_upper.data(), 3, MPI_DOUBLE, MPI_MAX, comm);

    double diagonal = 0.0;
    for (int axis = 0; axis < 3; axis++) {
        MFEM_VERIFY(m_upper[axis] > m_lower[axis],
                    "Periodic box has zero length along " << "xyz"[axis]);
        diagonal += GetLength(axis) * GetLength(axis);
    }
    m_tol = relative_tolerance * std::sqrt(diagonal);

    BoundaryAttributeFaces faces = MapBoundaryAttributesToFaces(
        ref_coords, m_lower, m_upper, m_tol);
    MFEM_VERIFY(faces.error.empty(),
                "Periodic boundary conditions need an axis-aligned box RVE: " << faces.error);
    m_face_of_attribute = std::move(faces.face_of_attribute);
}

BoxLocation PeriodicBox::Locate(const double* X) const {
    BoxLocation location;
    for (int axis = 0; axis < 3; axis++) {
        if (OnBound(X[axis], m_lower[axis], m_tol)) {
            location.side[axis] = 0;
        } else if (OnBound(X[axis], m_upper[axis], m_tol)) {
            location.side[axis] = 1;
        }
    }
    return location;
}

} // namespace exaconstit::periodic
