/**
 * @file test_mortar_pairing.cpp
 * @brief Checks the periodic surface (PeriodicSurface) and the mortar pairing rendezvous
 *        (PairMortarElements)
 *
 * Meshes: box [0, 2] x [0, 1] x [0, 1.5], hex and tet, order 1 and 2, both DOF orderings, matching
 * (conforming) or with the y-max and z-max faces perturbed in plane so that opposite faces, and the
 * box edges on them, no longer match.
 *
 * PeriodicSurface:
 * - number of linear face elements per box face over all ranks (n^2 p^2 quads or 2 n^2 p^2
 *   triangles), and every element lies on the face it is tagged with;
 * - box-edge segments: each box edge is covered exactly once over all ranks (summed lengths equal
 *   the edge length, n p segments per edge on matching meshes);
 * - vertices flagged as on a lower entity are exactly those on a box edge (face elements) or
 *   corner (segments).
 * PairMortarElements:
 * - every non-mortar face element is covered exactly by its partners: the clipped overlap areas sum
 *   to the element's area; mortar-side elements have no partners;
 * - every non-mortar edge segment is covered exactly: overlap lengths sum to its length;
 * - on matching meshes each non-mortar element has exactly one partner with the same plane
 *   coordinates (vertex sets equal);
 * - over all ranks, the number of pairs and the paired area do not depend on the number of ranks
 *   (the registered runs use 1, 2, 3 and 4 ranks and compare against closed-form totals).
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 3 exaconstit_tests --gtest_filter='*MortarPairing*'
 *
 * Also: tiles of 2 elements (many tiles, pairs across tile borders), the partners' velocity true
 * DOFs against the reference coordinates (1 rank), and a rank without any boundary (2+ ranks).
 */
#include "mfem.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

#include "periodic_bcs/mortar_pairing.hpp"
#include "periodic_bcs/periodic_box.hpp"
#include "periodic_bcs/periodic_surface.hpp"
#include "periodic_bcs/plane_polygon.hpp"
#include <gtest/gtest.h>

namespace {

using namespace exaconstit::periodic;

constexpr double LENGTH[3] = {2.0, 1.0, 1.5};
constexpr int CELLS = 3;
constexpr double AMPLITUDE = 0.05;

struct TestMesh {
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<mfem::ParGridFunction> ref_coords;
};

/// Box mesh; `perturb` moves the nodes of the y-max face in x and of the z-max face in y, by
/// AMPLITUDE * sin(pi x / L) style shifts that vanish on the face boundaries' fixed coordinates.
TestMesh MakeMesh(mfem::Element::Type type,
                  int order,
                  bool perturb,
                  mfem::Ordering::Type ordering,
                  int* partitioning = nullptr) {
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
        CELLS, CELLS, CELLS, type, LENGTH[0], LENGTH[1], LENGTH[2]);
    if (perturb) {
        for (int v = 0; v < serial.GetNV(); v++) {
            double* x = serial.GetVertex(v);
            if (std::abs(x[1] - LENGTH[1]) < 1e-12) {
                x[0] += AMPLITUDE * std::sin(M_PI * x[0] / LENGTH[0]);
            }
            if (std::abs(x[2] - LENGTH[2]) < 1e-12) {
                x[1] += AMPLITUDE * std::sin(M_PI * x[1] / LENGTH[1]);
            }
        }
    }
    TestMesh m;
    m.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial, partitioning);
    m.mesh->SetCurvature(order, false, 3, ordering);
    m.fec = std::make_unique<mfem::H1_FECollection>(order, 3);
    m.fes = std::make_unique<mfem::ParFiniteElementSpace>(m.mesh.get(), m.fec.get(), 3, ordering);
    m.ref_coords = std::make_unique<mfem::ParGridFunction>(m.fes.get());
    m.mesh->GetNodes(*m.ref_coords);
    return m;
}

long long GlobalSum(long long x) {
    MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return x;
}

double GlobalSum(double x) {
    MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    return x;
}

class MortarPairingTest : public ::testing::TestWithParam<
                              std::tuple<mfem::Element::Type, int, bool, mfem::Ordering::Type>> {};

TEST_P(MortarPairingTest, SurfaceElementsAndSegments) {
    const auto [type, order, perturb, ordering] = GetParam();
    TestMesh m = MakeMesh(type, order, perturb, ordering);
    PeriodicBox box(*m.ref_coords);
    PeriodicSurface surface(box, *m.fes, *m.ref_coords);

    // Face elements per face, and each element's vertices on its face
    long long per_face[6] = {0, 0, 0, 0, 0, 0};
    for (const SurfaceElement& e : surface.GetFaceElements()) {
        per_face[e.entity]++;
        const int axis = e.entity / 2, side = e.entity % 2;
        for (int k = 0; k < mfem::Geometry::NumVerts[e.geom]; k++) {
            const BoxLocation& loc = surface.GetNodeLocation(e.nodes[k]);
            EXPECT_EQ(loc.side[axis], side);
            EXPECT_EQ(e.on_lower_entity[k], loc.NumFaces() >= 2);
        }
    }
    const long long per_cube_face = (type == mfem::Element::HEXAHEDRON ? 1 : 2);
    for (int f = 0; f < 6; f++) {
        EXPECT_EQ(GlobalSum(per_face[f]), per_cube_face * CELLS * CELLS * order * order)
            << "face " << f;
    }

    // Box-edge segments: each box edge covered exactly once
    double edge_length[12] = {};
    long long edge_count[12] = {};
    for (const SurfaceElement& s : surface.GetEdgeSegments()) {
        const int axis = s.entity / 4;
        const double* a = surface.GetNodeCoordinates(s.nodes[0]);
        const double* b = surface.GetNodeCoordinates(s.nodes[1]);
        edge_length[s.entity] += std::abs(a[axis] - b[axis]);
        edge_count[s.entity]++;
        for (int k = 0; k < 2; k++) {
            EXPECT_EQ(s.on_lower_entity[k], surface.GetNodeLocation(s.nodes[k]).NumFaces() == 3);
        }
    }
    for (int e = 0; e < 12; e++) {
        EXPECT_NEAR(GlobalSum(edge_length[e]), LENGTH[e / 4], 1e-12) << "edge " << e;
        EXPECT_EQ(GlobalSum(edge_count[e]), CELLS * order) << "edge " << e;
    }
}

#if defined(EXACONSTIT_USE_AXOM)
/// Coverage checks of the pairing for one mesh and tile size
void CheckPairing(TestMesh& m, bool perturb, int tile_elements) {
    PeriodicBox box(*m.ref_coords);
    PeriodicSurface surface(box, *m.fes, *m.ref_coords);
    const MortarPairing pairing = PairMortarElements(box, surface, MPI_COMM_WORLD, tile_elements);

    const auto& faces = surface.GetFaceElements();
    ASSERT_EQ(pairing.face_partners.size(), faces.size());
    long long num_pairs = 0, num_nonmortar = 0;
    double paired_area = 0.0;
    for (size_t i = 0; i < faces.size(); i++) {
        const SurfaceElement& e = faces[i];
        const int axis = e.entity / 2;
        const auto& partners = pairing.face_partners[i];
        if (e.entity % 2 == 1) {
            EXPECT_TRUE(partners.empty());
            continue;
        }
        num_nonmortar++;
        const int nv = mfem::Geometry::NumVerts[e.geom];
        std::array<std::array<double, 2>, 4> pts{};
        for (int k = 0; k < nv; k++) {
            pts[k] = PlaneCoordinates(surface.GetNodeCoordinates(e.nodes[k]), false, axis);
        }
        const double area = ElementArea(pts, nv);
        double covered = 0.0;
        for (const MortarPartner& p : partners) {
            covered += PolygonArea(
                OverlapPolygon(pts, nv, p.plane_coords, mfem::Geometry::NumVerts[p.geom]));
        }
        EXPECT_NEAR(covered, area, 1e-12 * area) << "element " << i << " tiles " << tile_elements;
        paired_area += covered;
        num_pairs += partners.size();
        if (!perturb) {
            ASSERT_EQ(partners.size(), 1u);
            // Same vertex set: every vertex has a partner vertex at the same point (a sort would
            // be fooled by coordinates that differ in the last bit).
            for (int k = 0; k < nv; k++) {
                double nearest = 1e300;
                for (int l = 0; l < nv; l++) {
                    nearest = std::min(nearest,
                                       std::hypot(pts[k][0] - partners[0].plane_coords[l][0],
                                                  pts[k][1] - partners[0].plane_coords[l][1]));
                }
                EXPECT_LT(nearest, 1e-12) << "element " << i << " vertex " << k;
            }
        }
    }
    // Totals over all ranks: the three non-mortar faces are covered once each
    const double face_area = LENGTH[1] * LENGTH[2] + LENGTH[0] * LENGTH[2] + LENGTH[0] * LENGTH[1];
    EXPECT_NEAR(GlobalSum(paired_area), face_area, 1e-11);
    if (!perturb) {
        EXPECT_EQ(GlobalSum(num_pairs), GlobalSum(num_nonmortar));
    } else {
        EXPECT_GT(GlobalSum(num_pairs), GlobalSum(num_nonmortar));
    }

    // Edges: each non-mortar segment covered exactly by its partners
    const auto& segments = surface.GetEdgeSegments();
    ASSERT_EQ(pairing.edge_partners.size(), segments.size());
    double paired_length = 0.0;
    for (size_t i = 0; i < segments.size(); i++) {
        const SurfaceElement& s = segments[i];
        const int axis = s.entity / 4;
        const auto& partners = pairing.edge_partners[i];
        if (s.entity % 4 == 0) {
            EXPECT_TRUE(partners.empty());
            continue;
        }
        const double a0 = surface.GetNodeCoordinate(s.nodes[0], axis);
        const double a1 = surface.GetNodeCoordinate(s.nodes[1], axis);
        double covered = 0.0;
        for (const MortarPartner& p : partners) {
            const double b0 = std::min(p.plane_coords[0][0], p.plane_coords[1][0]);
            const double b1 = std::max(p.plane_coords[0][0], p.plane_coords[1][0]);
            covered += std::max(0.0,
                                std::min(std::max(a0, a1), b1) - std::max(std::min(a0, a1), b0));
        }
        EXPECT_NEAR(covered, std::abs(a1 - a0), 1e-12) << "segment " << i;
        paired_length += covered;
    }
    // 3 non-mortar edges per axis
    EXPECT_NEAR(GlobalSum(paired_length), 3.0 * (LENGTH[0] + LENGTH[1] + LENGTH[2]), 1e-11);
    EXPECT_GT(pairing.max_tile_elements, 0);
    if (tile_elements <= 4) {
        // Many tiles: no tile may hold both whole faces of a pair (the elements of one face, x 2)
        long long x_min_face = 0;
        for (const SurfaceElement& e : surface.GetFaceElements()) {
            x_min_face += (e.entity == 0);
        }
        EXPECT_LT(pairing.max_tile_elements, 2 * GlobalSum(x_min_face))
            << "tiles " << tile_elements;
    }
}

TEST_P(MortarPairingTest, PartnersCoverEveryNonmortarElement) {
    const auto [type, order, perturb, ordering] = GetParam();
    TestMesh m = MakeMesh(type, order, perturb, ordering);
    // Default tiles (one or few tiles here) and 2 elements per tile (many tiles, elements spread
    // over several tiles, pairs found across tile borders)
    for (int tile_elements : {DEFAULT_TILE_ELEMENTS, 2}) {
        CheckPairing(m, perturb, tile_elements);
    }
}

TEST_P(MortarPairingTest, PartnerVelocityTrueDofs) {
    // At one rank the global true DOFs are local indices: every partner vertex's true DOFs must
    // hold that vertex's reference coordinates (in the face plane, and the mortar face's coordinate
    // along the normal).
    int nranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (nranks != 1) {
        GTEST_SKIP() << "global = local true DOFs only on one rank";
    }
    const auto [type, order, perturb, ordering] = GetParam();
    TestMesh m = MakeMesh(type, order, perturb, ordering);
    PeriodicBox box(*m.ref_coords);
    PeriodicSurface surface(box, *m.fes, *m.ref_coords);
    const MortarPairing pairing = PairMortarElements(box, surface, MPI_COMM_WORLD, 2);
    mfem::Vector X(m.fes->GetTrueVSize());
    m.ref_coords->GetTrueDofs(X);
    X.HostRead();
    auto check = [&](const MortarPartner& p, bool is_edge, int axis) {
        for (int k = 0; k < mfem::Geometry::NumVerts[p.geom]; k++) {
            double Xk[3];
            for (int c = 0; c < 3; c++) {
                Xk[c] = X(static_cast<int>(p.velocity_tdofs[k][c]));
            }
            const auto plane = PlaneCoordinates(Xk, is_edge, axis);
            EXPECT_NEAR(plane[0], p.plane_coords[k][0], 1e-13);
            EXPECT_NEAR(plane[1], p.plane_coords[k][1], 1e-13);
            if (!is_edge) {
                EXPECT_NEAR(Xk[axis], box.GetUpper(axis), 1e-13) << "mortar vertex not on max face";
            }
        }
    };
    for (size_t i = 0; i < pairing.face_partners.size(); i++) {
        for (const auto& p : pairing.face_partners[i]) {
            check(p, false, surface.GetFaceElements()[i].entity / 2);
        }
    }
    for (size_t i = 0; i < pairing.edge_partners.size(); i++) {
        for (const auto& p : pairing.edge_partners[i]) {
            check(p, true, surface.GetEdgeSegments()[i].entity / 4);
        }
    }
}

TEST(MortarPairingRanks, RankWithoutBoundary) {
    // The centre element(s) of the 3^3 box alone on rank 0, everything else on the other ranks:
    // rank 0 has no surface at all but takes part in every exchange.
    int nranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (nranks < 2) {
        GTEST_SKIP() << "needs at least 2 ranks";
    }
    for (auto type : {mfem::Element::HEXAHEDRON, mfem::Element::TETRAHEDRON}) {
        mfem::Mesh probe = mfem::Mesh::MakeCartesian3D(
            CELLS, CELLS, CELLS, type, LENGTH[0], LENGTH[1], LENGTH[2]);
        std::vector<int> partitioning(probe.GetNE());
        for (int e = 0; e < probe.GetNE(); e++) {
            mfem::Vector c;
            probe.GetElementCenter(e, c);
            bool centre = true;
            for (int d = 0; d < 3; d++) {
                centre = centre && std::abs(c(d) - 0.5 * LENGTH[d]) < LENGTH[d] / 6;
            }
            partitioning[e] = centre ? 0 : 1 + e % (nranks - 1);
        }
        for (int order : {1, 2}) {
            TestMesh m = MakeMesh(type, order, true, mfem::Ordering::byNODES, partitioning.data());
            CheckPairing(m, true, 4);
        }
    }
}

#endif

INSTANTIATE_TEST_SUITE_P(
    Meshes,
    MortarPairingTest,
    ::testing::Combine(::testing::Values(mfem::Element::HEXAHEDRON, mfem::Element::TETRAHEDRON),
                       ::testing::Values(1, 2),
                       ::testing::Bool(),
                       ::testing::Values(mfem::Ordering::byNODES, mfem::Ordering::byVDIM)));

} // namespace
