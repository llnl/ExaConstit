/**
 * @file test_periodic_constraints.cpp
 * @brief Checks PeriodicConstraints: corner pins, constraint rows, right-hand side and F_bar
 *
 * Meshes as in test_mortar_assembly.cpp (box [0, 2] x [0, 1] x [0, 1.5], hex / tet, order 1 / 2,
 * matching or perturbed, both orderings). Checks, at 1–4 ranks:
 * - corner pins: 24 true DOFs for full periodicity; anchor + one component for an x-only mask with
 *   the x component; anchor + two components for an xy mask (§12.3);
 * - every constraint row has a positive multiplier integral (no empty rows reach the solver);
 * - the right-hand side: for an affine velocity v = Lbar (X - X0) + v0 at the reference
 *   configuration (F_bar = I, so F_bar_dot = Lbar), C v = g exactly, while the Jacobian block
 *   alone (corner columns removed) does not reproduce it when corners carry non-zero velocity;
 * - F_bar from the corners: for current coordinates x = F X + t, MacroscopicDeformationGradient
 *   returns F exactly;
 * - SetMask round trip: full -> x-only -> full gives back the same rows and products.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 3 exaconstit_tests --gtest_filter='*PeriodicConstraints*'
 */
#include "mfem.hpp"

#include <cmath>
#include <memory>
#include <tuple>
#include <utility>

#include "periodic_bcs/periodic_constraints.hpp"
#include <gtest/gtest.h>

namespace {

using namespace exaconstit::periodic;

constexpr double LENGTH[3] = {2.0, 1.0, 1.5};
constexpr int CELLS = 3;

struct ConstraintCase {
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<mfem::ParGridFunction> ref_coords;
};

ConstraintCase
MakeCase(mfem::Element::Type type, int order, bool perturb, mfem::Ordering::Type ordering) {
    mfem::Mesh serial = mfem::Mesh::MakeCartesian3D(
        CELLS, CELLS, CELLS, type, LENGTH[0], LENGTH[1], LENGTH[2]);
    if (perturb) {
        for (int v = 0; v < serial.GetNV(); v++) {
            double* x = serial.GetVertex(v);
            if (std::abs(x[1] - LENGTH[1]) < 1e-12) {
                x[0] += 0.05 * std::sin(M_PI * x[0] / LENGTH[0]);
            }
            if (std::abs(x[2] - LENGTH[2]) < 1e-12) {
                x[1] += 0.05 * std::sin(M_PI * x[1] / LENGTH[1]);
            }
        }
    }
    ConstraintCase s;
    s.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
    s.mesh->SetCurvature(order, false, 3, ordering);
    s.fec = std::make_unique<mfem::H1_FECollection>(order, 3);
    s.fes = std::make_unique<mfem::ParFiniteElementSpace>(s.mesh.get(), s.fec.get(), 3, ordering);
    s.ref_coords = std::make_unique<mfem::ParGridFunction>(s.fes.get());
    s.mesh->GetNodes(*s.ref_coords);
    return s;
}

long long GlobalCount(long long n) {
    MPI_Allreduce(MPI_IN_PLACE, &n, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    return n;
}

double GlobalMax(double x) {
    MPI_Allreduce(MPI_IN_PLACE, &x, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    return x;
}

/// v(X) = Lbar (X - X0) + v0 as a true-DOF vector
mfem::Vector AffineVelocity(ConstraintCase& s, const double Lbar[3][3]) {
    const double X0[3] = {0.3, -0.2, 0.1}, v0[3] = {0.5, -1.0, 0.25};
    mfem::VectorFunctionCoefficient coef(3, [&](const mfem::Vector& X, mfem::Vector& v) {
        for (int i = 0; i < 3; i++) {
            v(i) = v0[i];
            for (int k = 0; k < 3; k++) {
                v(i) += Lbar[i][k] * (X(k) - X0[k]);
            }
        }
    });
    mfem::ParGridFunction gf(s.fes.get());
    gf.ProjectCoefficient(coef);
    mfem::Vector t(s.fes->GetTrueVSize());
    gf.GetTrueDofs(t);
    return t;
}

class PeriodicConstraintsTest
    : public ::testing::TestWithParam<
          std::tuple<mfem::Element::Type, int, bool, mfem::Ordering::Type>> {};

TEST_P(PeriodicConstraintsTest, CornersRowsRightHandSideAndFbar) {
    const auto [type, order, perturb, ordering] = GetParam();
    ConstraintCase s = MakeCase(type, order, perturb, ordering);
    PeriodicConstraints pc(*s.fes, *s.ref_coords);

    EXPECT_EQ(GlobalCount(pc.GetCornerTrueDofs().Size()), 24);
    const mfem::Vector& W = pc.GetRowIntegrals();
    W.HostRead();
    for (int r = 0; r < W.Size(); r++) {
        EXPECT_GT(W(r), 0.0) << "row " << r;
    }
    EXPECT_GT(GlobalCount(pc.NumRows()), 0);
    EXPECT_EQ(pc.NumElementsWithoutMultiplier(), 0);
    if (type == mfem::Element::HEXAHEDRON) {
        EXPECT_EQ(pc.NumExtendedElements(), 0);
    }

    // The Jacobian block has no entries in the corner columns: C_e applied to a vector that is
    // non-zero only at the pinned corners gives zero
    {
        mfem::Vector corners_only(s.fes->GetTrueVSize()), out(pc.NumRows());
        corners_only = 0.0;
        for (int t : pc.GetCornerTrueDofs()) {
            corners_only(t) = 1.0 + t % 7;
        }
        pc.GetJacobianBlock().Mult(corners_only, out);
        EXPECT_EQ(GlobalMax(out.Normlinf()), 0.0) << "corner columns left in C_e";
        pc.Mult(corners_only, out);
        EXPECT_GT(GlobalMax(out.Normlinf()), 0.0) << "corners must enter C v through C_c";
    }

    // Right-hand side for an affine velocity at the reference configuration
    const double Lbar[3][3] = {{0.1, 0.02, -0.03}, {0.04, -0.05, 0.06}, {0.0, 0.07, -0.05}};
    const mfem::Vector v = AffineVelocity(s, Lbar);
    mfem::DenseMatrix Fdot(3);
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
            Fdot(i, k) = Lbar[i][k];
        }
    }
    mfem::Vector Cv(pc.NumRows()), g(pc.NumRows()), Ce_v(pc.NumRows());
    pc.Mult(v, Cv);
    pc.RightHandSide(Fdot, g);
    double scale = GlobalMax(g.Normlinf());
    Cv -= g;
    EXPECT_LT(GlobalMax(Cv.Normlinf()), 1e-12 * std::max(scale, 1.0)) << "C v = g for affine v";
    pc.GetJacobianBlock().Mult(v, Ce_v);
    Ce_v -= g;
    EXPECT_GT(GlobalMax(Ce_v.Normlinf()), 1e-6 * scale) << "corner columns must matter";

    // F_bar from the corners of an affinely moved mesh x = F X + t
    const double F[3][3] = {{1.1, 0.05, 0.0}, {-0.02, 0.95, 0.03}, {0.01, 0.0, 1.02}};
    mfem::ParGridFunction x(s.fes.get());
    mfem::VectorFunctionCoefficient move(3, [&](const mfem::Vector& X, mfem::Vector& y) {
        for (int i = 0; i < 3; i++) {
            y(i) = 0.3 * (i + 1);
            for (int k = 0; k < 3; k++) {
                y(i) += F[i][k] * X(k);
            }
        }
    });
    x.ProjectCoefficient(move);
    mfem::DenseMatrix F_bar;
    pc.MacroscopicDeformationGradient(x, F_bar);
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < 3; k++) {
            EXPECT_NEAR(F_bar(i, k), F[i][k], 1e-13);
        }
    }
}

TEST_P(PeriodicConstraintsTest, MasksAndRoundTrip) {
    const auto [type, order, perturb, ordering] = GetParam();
    ConstraintCase s = MakeCase(type, order, perturb, ordering);
    PeriodicConstraints pc(*s.fes, *s.ref_coords);
    const long long full_rows = GlobalCount(pc.NumRows());
    const double Lbar[3][3] = {{0.1, 0.0, 0.0}, {0.0, -0.03, 0.0}, {0.0, 0.0, -0.03}};
    const mfem::Vector v = AffineVelocity(s, Lbar);
    mfem::Vector Cv_full(pc.NumRows());
    pc.Mult(v, Cv_full);

    PeriodicityMask x_only;
    x_only.face_pair = {{{true, false, false}, {false, false, false}, {false, false, false}}};
    pc.SetMask(x_only);
    // Only v_x is periodic: the rotation about x (moving v_y, v_z) is held by nothing else, so
    // one extra pin (v_z at the corner +L_y from the anchor) removes it (theory manual §12.3)
    EXPECT_EQ(pc.NumRotationPins(), 1);
    EXPECT_EQ(GlobalCount(pc.GetCornerTrueDofs().Size()), 3 + 7 + 1)
        << "anchor + x of 7 corners + the rotation pin";
    for (int r = 0; r < pc.NumRows(); r++) {
        EXPECT_EQ(pc.GetRowComponents()[r], 0);
    }
    EXPECT_LT(GlobalCount(pc.NumRows()), full_rows);

    PeriodicityMask xy;
    xy.face_pair = {{{true, true, false}, {true, true, false}, {false, false, false}}};
    pc.SetMask(xy);
    EXPECT_EQ(pc.NumRotationPins(), 0) << "two periodic components block every rotation";
    EXPECT_EQ(GlobalCount(pc.GetCornerTrueDofs().Size()), 3 + 7 * 2);

    // x-only again, but an ordinary BC fixes v_y on the y faces: that blocks the rotation
    {
        mfem::Array<int> y_faces(s.mesh->bdr_attributes.Max());
        y_faces = 0;
        y_faces[1] = 1; // MakeCartesian3D: attribute 2 = y min, 4 = y max
        y_faces[3] = 1;
        mfem::Array<int> vy_tdofs;
        s.fes->GetEssentialTrueDofs(y_faces, vy_tdofs, 1);
        pc.SetMask(x_only);
        pc.SetOtherEssentialTrueDofs(vy_tdofs);
        EXPECT_EQ(pc.NumRotationPins(), 0) << "v_y fixed elsewhere holds the rotation about x";
        pc.SetOtherEssentialTrueDofs(mfem::Array<int>());
    }
    // v_y fixed only on z = z_min (through the anchor): the rotation about x does not move v_y
    // there, so it stays free and needs its pin; on z = z_max it is held
    for (const auto& [attribute, pins] : {std::pair<int, int>{1, 1}, std::pair<int, int>{6, 0}}) {
        mfem::Array<int> face(s.mesh->bdr_attributes.Max());
        face = 0;
        face[attribute - 1] = 1; // MakeCartesian3D: attribute 1 = z min, 6 = z max
        mfem::Array<int> vy_tdofs;
        s.fes->GetEssentialTrueDofs(face, vy_tdofs, 1);
        pc.SetMask(x_only);
        pc.SetOtherEssentialTrueDofs(vy_tdofs);
        EXPECT_EQ(pc.NumRotationPins(), pins) << "v_y fixed on boundary attribute " << attribute;
        pc.SetOtherEssentialTrueDofs(mfem::Array<int>());
    }

    // Component x periodic on every pair: still only v_x, still one free rotation (about x)
    PeriodicityMask x_component;
    x_component.face_pair = {{{true, false, false}, {true, false, false}, {true, false, false}}};
    pc.SetMask(x_component);
    EXPECT_EQ(pc.NumRotationPins(), 1);

    pc.SetMask(PeriodicityMask::Full());
    EXPECT_EQ(pc.NumRotationPins(), 0);
    ASSERT_EQ(GlobalCount(pc.NumRows()), full_rows);
    mfem::Vector Cv(pc.NumRows());
    pc.Mult(v, Cv);
    Cv -= Cv_full;
    EXPECT_LT(GlobalMax(Cv.Normlinf()), 1e-14 * std::max(1.0, GlobalMax(Cv_full.Normlinf())));
}

TEST_P(PeriodicConstraintsTest, OrdinaryBCsOnNonPeriodicFaces) {
    // y and z periodic, the x faces carry an ordinary BC on v_x (another BC table): nodes fixed by
    // it lose their multipliers, so no row couples known values only, and their columns leave C_e.
    const auto [type, order, perturb, ordering] = GetParam();
    ConstraintCase s = MakeCase(type, order, perturb, ordering);
    PeriodicityMask yz;
    yz.face_pair = {{{false, false, false}, {true, true, true}, {true, true, true}}};
    PeriodicConstraints pc(*s.fes, *s.ref_coords, yz);
    mfem::Array<int> x_faces(s.mesh->bdr_attributes.Max());
    x_faces = 0;
    x_faces[2] = 1; // MakeCartesian3D: attribute 3 = x max, 5 = x min
    x_faces[4] = 1;
    mfem::Array<int> vx_tdofs;
    s.fes->GetEssentialTrueDofs(x_faces, vx_tdofs, 0);
    pc.SetOtherEssentialTrueDofs(vx_tdofs);

    const mfem::Vector& W = pc.GetRowIntegrals();
    W.HostRead();
    for (int r = 0; r < W.Size(); r++) {
        EXPECT_GT(W(r), 0.0) << "row " << r;
    }
    mfem::Vector essential_only(s.fes->GetTrueVSize()), out(pc.NumRows());
    essential_only = 0.0;
    for (int t : pc.GetEssentialTrueDofs()) {
        essential_only(t) = 1.0 + t % 5;
    }
    pc.GetJacobianBlock().Mult(essential_only, out);
    EXPECT_EQ(GlobalMax(out.Normlinf()), 0.0) << "essential columns left in C_e";
    EXPECT_GT(GlobalCount(pc.NumRows()), 0);
}

INSTANTIATE_TEST_SUITE_P(
    Meshes,
    PeriodicConstraintsTest,
    ::testing::Combine(::testing::Values(mfem::Element::HEXAHEDRON, mfem::Element::TETRAHEDRON),
                       ::testing::Values(1, 2),
                       ::testing::Bool(),
                       ::testing::Values(mfem::Ordering::byNODES, mfem::Ordering::byVDIM)));

TEST(PeriodicConstraintsReport, ExtendedElements) {
    // How many tet face elements have every node on box edges or corners (covered by an extended
    // neighbouring multiplier); none may be left without a multiplier
    for (int order : {1, 2}) {
        ConstraintCase s = MakeCase(
            mfem::Element::TETRAHEDRON, order, false, mfem::Ordering::byNODES);
        PeriodicConstraints pc(*s.fes, *s.ref_coords);
        EXPECT_EQ(pc.NumElementsWithoutMultiplier(), 0);
        if (mfem::Mpi::Root()) {
            std::cout << "tet p" << order << " 3^3: non-mortar elements covered by an extended "
                      << "multiplier: " << pc.NumExtendedElements() << "\n";
        }
    }
}

} // namespace
