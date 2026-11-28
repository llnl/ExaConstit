/**
 * @file test_periodic_box.cpp
 * @brief Checks the box geometry and boundary hierarchy used by the periodic boundary conditions
 *
 * PeriodicBox (src/periodic_bcs/periodic_box.hpp) reads the box bounds from the reference
 * coordinates, matches every boundary attribute to one box face, and locates points on the faces,
 * edges and corners of the box. The checks, on hex and tet meshes of order 1 and 2 of a box that is
 * neither unit-sized nor at the origin:
 * - bounds and lengths;
 * - attribute to face matching for MFEM's default attributes, for permuted attributes, and with
 *   each face split over two attributes;
 * - the problems MapBoundaryAttributesToFaces() must report: an attribute covering two faces and a
 *   boundary element off the box faces;
 * - node classification: the number of distinct nodes on corners, edge interiors, face interiors
 *   and inside the box, counted over all ranks once each (owned true DOFs), for 2^3, 3^3 and 5^3
 *   meshes in both DOF orderings, and on a perturbed (off-lattice) mesh with flat faces;
 * - a rank that holds no boundary element (explicit partition, runs with 2 ranks or more);
 * - the face, edge and corner numbering is one-to-one.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 2 exaconstit_tests --gtest_filter='PeriodicBox*'
 */
#include "mfem.hpp"

#include <cmath>
#include <functional>
#include <memory>
#include <set>
#include <tuple>
#include <vector>

#include "periodic_bcs/periodic_box.hpp"
#include <gtest/gtest.h>

namespace {

using exaconstit::periodic::BoundaryAttributeFaces;
using exaconstit::periodic::MapBoundaryAttributesToFaces;
using exaconstit::periodic::PeriodicBox;

/// Box used by the tests: [1, 3] x [-1, 0.5] x [0, 2], n cells per direction
constexpr double LOWER[3] = {1.0, -1.0, 0.0};
constexpr double UPPER[3] = {3.0, 0.5, 2.0};

struct BoxMesh {
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<mfem::ParGridFunction> ref_coords;
};

/// A box mesh with vector H1 reference coordinates of the given order. `edit` may change the
/// serial mesh (attributes, vertex positions) before it is distributed.
BoxMesh MakeBoxMesh(mfem::Element::Type type,
                    int order,
                    int n,
                    const std::function<void(mfem::Mesh&)>& edit = nullptr,
                    mfem::Ordering::Type ordering = mfem::Ordering::byNODES,
                    int* partitioning = nullptr) {
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(n, n, n, type, 1.0, 1.0, 1.0);
    serial.Transform([](const mfem::Vector& x, mfem::Vector& y) {
        y.SetSize(3);
        for (int d = 0; d < 3; d++) {
            y(d) = LOWER[d] + (UPPER[d] - LOWER[d]) * x(d);
        }
    });
    if (edit) {
        edit(serial);
    }
    BoxMesh box;
    box.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial, partitioning);
    box.mesh->SetCurvature(order, false, 3, ordering);
    box.fec = std::make_unique<mfem::H1_FECollection>(order, 3);
    box.fes = std::make_unique<mfem::ParFiniteElementSpace>(
        box.mesh.get(), box.fec.get(), 3, ordering);
    box.ref_coords = std::make_unique<mfem::ParGridFunction>(box.fes.get());
    box.mesh->GetNodes(*box.ref_coords);
    return box;
}

/// Box face of (axis, side) under MFEM's MakeCartesian3D boundary attributes:
/// 1 z-min, 2 y-min, 3 x-max, 4 y-max, 5 x-min, 6 z-max
int CartesianAttributeFace(int attr) {
    const int faces[6] = {
        PeriodicBox::FaceIndex(2, 0),
        PeriodicBox::FaceIndex(1, 0),
        PeriodicBox::FaceIndex(0, 1),
        PeriodicBox::FaceIndex(1, 1),
        PeriodicBox::FaceIndex(0, 0),
        PeriodicBox::FaceIndex(2, 1),
    };
    return faces[attr - 1];
}

class PeriodicBoxTest : public ::testing::TestWithParam<std::tuple<mfem::Element::Type, int>> {};

TEST_P(PeriodicBoxTest, BoundsAndDefaultAttributes) {
    const auto [type, order] = GetParam();
    BoxMesh box = MakeBoxMesh(type, order, 3);
    PeriodicBox pbox(*box.ref_coords);
    for (int axis = 0; axis < 3; axis++) {
        EXPECT_DOUBLE_EQ(pbox.GetLower(axis), LOWER[axis]);
        EXPECT_DOUBLE_EQ(pbox.GetUpper(axis), UPPER[axis]);
        EXPECT_DOUBLE_EQ(pbox.GetLength(axis), UPPER[axis] - LOWER[axis]);
    }
    for (int attr = 1; attr <= 6; attr++) {
        EXPECT_EQ(pbox.GetFaceOfAttribute(attr), CartesianAttributeFace(attr)) << "attr " << attr;
    }
}

TEST_P(PeriodicBoxTest, PermutedAttributes) {
    const auto [type, order] = GetParam();
    // New attribute of each default attribute: a permutation, so the map cannot rely on order
    const int new_attr[6] = {4, 6, 1, 5, 3, 2};
    BoxMesh box = MakeBoxMesh(type, order, 3, [&](mfem::Mesh& m) {
        for (int be = 0; be < m.GetNBE(); be++) {
            m.SetBdrAttribute(be, new_attr[m.GetBdrAttribute(be) - 1]);
        }
        m.SetAttributes();
    });
    PeriodicBox pbox(*box.ref_coords);
    for (int attr = 1; attr <= 6; attr++) {
        EXPECT_EQ(pbox.GetFaceOfAttribute(new_attr[attr - 1]), CartesianAttributeFace(attr));
    }
}

TEST_P(PeriodicBoxTest, FacesSplitOverTwoAttributes) {
    const auto [type, order] = GetParam();
    // Attribute a + 6 for the boundary elements of attribute a whose first vertex has x < 2
    BoxMesh box = MakeBoxMesh(type, order, 4, [&](mfem::Mesh& m) {
        mfem::Array<int> v;
        for (int be = 0; be < m.GetNBE(); be++) {
            m.GetBdrElementVertices(be, v);
            mfem::Vector c(3);
            c = 0.0;
            for (int k = 0; k < v.Size(); k++) {
                for (int d = 0; d < 3; d++) {
                    c(d) += m.GetVertex(v[k])[d] / v.Size();
                }
            }
            if (c(0) < 2.0) {
                m.SetBdrAttribute(be, m.GetBdrAttribute(be) + 6);
            }
        }
        m.SetAttributes();
    });
    PeriodicBox pbox(*box.ref_coords);
    for (int attr = 1; attr <= 6; attr++) {
        const int face = CartesianAttributeFace(attr);
        // The x-max face (attribute 3) has no element with x < 2, so attribute 9 does not exist.
        if (face != PeriodicBox::FaceIndex(0, 1)) {
            EXPECT_EQ(pbox.GetFaceOfAttribute(attr + 6), face) << "attr " << attr + 6;
        }
        // The x-min face (attribute 5) has every element at x < 2, so attribute 5 is unused.
        if (face != PeriodicBox::FaceIndex(0, 0)) {
            EXPECT_EQ(pbox.GetFaceOfAttribute(attr), face) << "attr " << attr;
        }
    }
    EXPECT_EQ(pbox.GetFaceOfAttribute(5), -1);
    EXPECT_EQ(pbox.GetFaceOfAttribute(9), -1);
}

TEST_P(PeriodicBoxTest, ReportsAttributeOnTwoFaces) {
    const auto [type, order] = GetParam();
    BoxMesh box = MakeBoxMesh(type, order, 3, [](mfem::Mesh& m) {
        for (int be = 0; be < m.GetNBE(); be++) {
            if (m.GetBdrAttribute(be) == 2) {
                m.SetBdrAttribute(be, 1);
            }
        }
        m.SetAttributes();
    });
    const std::array<double, 3> lo = {LOWER[0], LOWER[1], LOWER[2]};
    const std::array<double, 3> hi = {UPPER[0], UPPER[1], UPPER[2]};
    BoundaryAttributeFaces faces = MapBoundaryAttributesToFaces(*box.ref_coords, lo, hi, 1e-10);
    EXPECT_NE(faces.error.find("more than one box face"), std::string::npos) << faces.error;
}

TEST_P(PeriodicBoxTest, ReportsElementOffTheFaces) {
    const auto [type, order] = GetParam();
    // Move one vertex in the middle of the x-max face outward: its boundary elements are no
    // longer on the face.
    BoxMesh box = MakeBoxMesh(type, order, 2, [](mfem::Mesh& m) {
        for (int v = 0; v < m.GetNV(); v++) {
            double* x = m.GetVertex(v);
            if (std::abs(x[0] - UPPER[0]) < 1e-12 &&
                std::abs(x[1] - 0.5 * (LOWER[1] + UPPER[1])) < 1e-12 &&
                std::abs(x[2] - 0.5 * (LOWER[2] + UPPER[2])) < 1e-12) {
                x[0] += 0.1;
            }
        }
    });
    const std::array<double, 3> lo = {LOWER[0], LOWER[1], LOWER[2]};
    const std::array<double, 3> hi = {UPPER[0], UPPER[1], UPPER[2]};
    BoundaryAttributeFaces faces = MapBoundaryAttributesToFaces(*box.ref_coords, lo, hi, 1e-10);
    EXPECT_NE(faces.error.find("do not lie on a face"), std::string::npos) << faces.error;
}

/// Owned nodes on 0, 1, 2 and 3 box faces (interior, face, edge, corner), summed over all ranks
std::array<long long, 4> CountNodeLocations(const BoxMesh& box, const PeriodicBox& pbox) {
    std::array<long long, 4> counts = {0, 0, 0, 0};
    const mfem::ParFiniteElementSpace& fes = *box.fes;
    box.ref_coords->HostRead();
    for (int node = 0; node < fes.GetNDofs(); node++) {
        if (fes.GetLocalTDofNumber(fes.DofToVDof(node, 0)) < 0) {
            continue; // counted by its owner
        }
        double X[3];
        for (int d = 0; d < 3; d++) {
            X[d] = (*box.ref_coords)(fes.DofToVDof(node, d));
        }
        counts[pbox.Locate(X).NumFaces()]++;
    }
    MPI_Allreduce(MPI_IN_PLACE, counts.data(), 4, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return counts;
}

/// Expected counts for the (p n + 1)^3 node lattice of these meshes (tets subdivide the cubes)
std::array<long long, 4> LatticeCounts(int order, int n) {
    const long long m = order * n - 1; // lattice points strictly inside, per direction
    return {m * m * m, 6 * m * m, 12 * m, 8};
}

TEST_P(PeriodicBoxTest, NodeClassificationCounts) {
    const auto [type, order] = GetParam();
    for (int n : {2, 3, 5}) {
        for (auto ordering : {mfem::Ordering::byNODES, mfem::Ordering::byVDIM}) {
            BoxMesh box = MakeBoxMesh(type, order, n, nullptr, ordering);
            PeriodicBox pbox(*box.ref_coords);
            EXPECT_EQ(CountNodeLocations(box, pbox), LatticeCounts(order, n))
                << "n " << n << " ordering " << ordering;
        }
    }
}

TEST_P(PeriodicBoxTest, PerturbedMeshCounts) {
    // Off-lattice mesh with flat faces: interior vertices moved in 3D, face vertices in their face
    // plane, edge vertices along their edge. The classification must not change.
    const auto [type, order] = GetParam();
    const int n = 4;
    BoxMesh box = MakeBoxMesh(type, order, n, [n](mfem::Mesh& m) {
        for (int v = 0; v < m.GetNV(); v++) {
            double* x = m.GetVertex(v);
            for (int d = 0; d < 3; d++) {
                const bool on_bound = std::abs(x[d] - LOWER[d]) < 1e-12 ||
                                      std::abs(x[d] - UPPER[d]) < 1e-12;
                if (!on_bound) {
                    const double h = (UPPER[d] - LOWER[d]) / n;
                    x[d] += 0.2 * h * std::sin(7.0 * x[0] + 3.0 * x[1] + 5.0 * x[2] + d);
                }
            }
        }
    });
    PeriodicBox pbox(*box.ref_coords);
    EXPECT_EQ(CountNodeLocations(box, pbox), LatticeCounts(order, n));
    for (int attr = 1; attr <= 6; attr++) {
        EXPECT_EQ(pbox.GetFaceOfAttribute(attr), CartesianAttributeFace(attr));
    }
}

TEST_P(PeriodicBoxTest, RankWithoutBoundary) {
    // The centre element of a 3^3 box (hex) or its 6 tets on rank 0 alone, all else on rank 1:
    // rank 0 holds no boundary element and must still take part correctly.
    int nranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (nranks < 2) {
        GTEST_SKIP() << "needs at least 2 ranks";
    }
    const auto [type, order] = GetParam();
    const int n = 3;
    mfem::Mesh probe = mfem::Mesh::MakeCartesian3D(n, n, n, type, 1.0, 1.0, 1.0);
    std::vector<int> partitioning(probe.GetNE());
    for (int e = 0; e < probe.GetNE(); e++) {
        mfem::Vector c;
        probe.GetElementCenter(e, c);
        const bool centre = std::abs(c(0) - 0.5) < 1.0 / 6 && std::abs(c(1) - 0.5) < 1.0 / 6 &&
                            std::abs(c(2) - 0.5) < 1.0 / 6;
        partitioning[e] = centre ? 0 : 1 + e % (nranks - 1);
    }
    BoxMesh box = MakeBoxMesh(
        type, order, n, nullptr, mfem::Ordering::byNODES, partitioning.data());
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0) {
        EXPECT_EQ(box.mesh->GetNBE(), 0);
    }
    PeriodicBox pbox(*box.ref_coords);
    for (int attr = 1; attr <= 6; attr++) {
        EXPECT_EQ(pbox.GetFaceOfAttribute(attr), CartesianAttributeFace(attr));
    }
    for (int axis = 0; axis < 3; axis++) {
        EXPECT_DOUBLE_EQ(pbox.GetLower(axis), LOWER[axis]);
        EXPECT_DOUBLE_EQ(pbox.GetUpper(axis), UPPER[axis]);
    }
    EXPECT_EQ(CountNodeLocations(box, pbox), LatticeCounts(order, n));
}

INSTANTIATE_TEST_SUITE_P(HexAndTet,
                         PeriodicBoxTest,
                         ::testing::Combine(::testing::Values(mfem::Element::HEXAHEDRON,
                                                              mfem::Element::TETRAHEDRON),
                                            ::testing::Values(1, 2)));

TEST(PeriodicBoxNumbering, EntityNumbersAreOneToOne) {
    std::set<int> faces, edges, corners;
    for (int axis = 0; axis < 3; axis++) {
        for (int s = 0; s < 2; s++) {
            faces.insert(PeriodicBox::FaceIndex(axis, s));
            for (int t = 0; t < 2; t++) {
                edges.insert(PeriodicBox::EdgeIndex(axis, s, t));
            }
        }
        const auto other = PeriodicBox::OtherAxes(axis);
        EXPECT_NE(other[0], axis);
        EXPECT_NE(other[1], axis);
        EXPECT_LT(other[0], other[1]);
    }
    for (int sx = 0; sx < 2; sx++) {
        for (int sy = 0; sy < 2; sy++) {
            for (int sz = 0; sz < 2; sz++) {
                corners.insert(PeriodicBox::CornerIndex(sx, sy, sz));
            }
        }
    }
    EXPECT_EQ(faces.size(), 6u);
    EXPECT_EQ(*faces.rbegin(), 5);
    EXPECT_EQ(edges.size(), 12u);
    EXPECT_EQ(*edges.rbegin(), 11);
    EXPECT_EQ(corners.size(), 8u);
    EXPECT_EQ(*corners.rbegin(), 7);
    EXPECT_EQ(PeriodicBox::CornerIndex(0, 0, 0), 0);
}

} // namespace
