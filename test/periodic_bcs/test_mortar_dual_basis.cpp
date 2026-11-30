/**
 * @file test_mortar_dual_basis.cpp
 * @brief Checks the dual multiplier basis and its crosspoint modification
 *
 * The functions of src/periodic_bcs/mortar_dual_basis.hpp return, for a linear segment, triangle or
 * square, the coefficients A of the multipliers M = A N in the element's shape functions N. All
 * integrals are exact: MFEM shape functions, the element's own map (its Jacobian included), and a
 * quadrature rule of degree 8, more than every integrand here needs.
 * - Closed forms on the reference element (§7.2–7.4): 3N_i - 1 on segments, 4N_i - 1 on triangles,
 *   and the tensor product (2 - 3x)(2 - 3y), ... on the unit square, at points.
 * - Per-element coefficients A = diag(s) (M^E)^-1 on a reference element, a stretched triangle, a
 *   parallelogram, a trapezoid and a general quad: biorthogonality int M_i N_j = delta_ij int N_j
 *   over the physical element; agreement with the closed forms where the Jacobian is constant; and
 *   on the trapezoid, a check that the closed form is NOT biorthogonal (why per-element A exists).
 * - Every set of dropped nodes on every one of those elements: dropped rows are zero, the kept
 *   multipliers form a partition of unity, and they stay biorthogonal to the kept shape functions.
 * - Which kept nodes receive a dropped node's multiplier (edge neighbours, else all kept nodes), on
 *   quads with one vertex and with two diagonal vertices dropped.
 * - The modified forms of the theory: (10.1) for the segment, the §10.3 triangle form with b = 2,
 *   the tensor-product square at a box edge, and the constant 1 at a corner.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     exaconstit_tests --gtest_filter='MortarDualBasis.*'
 */
#include "mfem.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <vector>

#include "periodic_bcs/mortar_dual_basis.hpp"
#include <gtest/gtest.h>

namespace {

using exaconstit::periodic::DualBasisCoefficients;
using exaconstit::periodic::DualCoefficients;
using exaconstit::periodic::ElementDualBasisCoefficients;
using exaconstit::periodic::LinearElementEdges;
using exaconstit::periodic::MAX_DUAL_NODES;
using exaconstit::periodic::ModifiedCoefficients;
using exaconstit::periodic::ModifiedDualBasisCoefficients;
using exaconstit::periodic::NumDualNodes;

constexpr double TOL = 1e-12;

/// MFEM's linear element of a boundary geometry
std::unique_ptr<mfem::FiniteElement> LinearElement(mfem::Geometry::Type geom) {
    switch (geom) {
    case mfem::Geometry::SEGMENT:
        return std::make_unique<mfem::Linear1DFiniteElement>();
    case mfem::Geometry::TRIANGLE:
        return std::make_unique<mfem::Linear2DFiniteElement>();
    default:
        return std::make_unique<mfem::BiLinear2DFiniteElement>();
    }
}

/// A test element: geometry and vertex coordinates (1D or 2D), in MFEM vertex order
struct TestElement {
    const char* name;
    mfem::Geometry::Type geom;
    std::vector<std::vector<double>> vertices;
    bool constant_jacobian;
};

std::vector<TestElement> TestElements() {
    using G = mfem::Geometry;
    return {
        {"reference segment", G::SEGMENT, {{0.0}, {1.0}}, true},
        {"long segment", G::SEGMENT, {{0.3}, {2.1}}, true},
        {"reference triangle", G::TRIANGLE, {{0, 0}, {1, 0}, {0, 1}}, true},
        {"stretched triangle", G::TRIANGLE, {{0.2, 0.1}, {2.0, 0.4}, {0.5, 1.3}}, true},
        {"reference square", G::SQUARE, {{0, 0}, {1, 0}, {1, 1}, {0, 1}}, true},
        {"parallelogram", G::SQUARE, {{0, 0}, {2, 0}, {2.5, 1}, {0.5, 1}}, true},
        {"trapezoid", G::SQUARE, {{0, 0}, {1, 0}, {0.7, 1}, {0.3, 1}}, false},
        {"general quad", G::SQUARE, {{0, 0}, {1.1, -0.1}, {1.3, 0.9}, {-0.2, 1.2}}, false},
    };
}

/// Mass matrix and lumped mass over the physical element
void ElementIntegrals(const TestElement& te, mfem::DenseMatrix& mass, mfem::Vector& lumped) {
    auto fe = LinearElement(te.geom);
    const int n = fe->GetDof();
    const int dim = static_cast<int>(te.vertices[0].size());
    mfem::DenseMatrix point_mat(dim, n);
    for (int k = 0; k < n; k++) {
        for (int d = 0; d < dim; d++) {
            point_mat(d, k) = te.vertices[k][d];
        }
    }
    mfem::IsoparametricTransformation trans;
    trans.SetFE(fe.get());
    trans.SetPointMat(point_mat);
    mass.SetSize(n);
    mass = 0.0;
    lumped.SetSize(n);
    lumped = 0.0;
    mfem::Vector shape(n);
    const mfem::IntegrationRule& ir = mfem::IntRules.Get(te.geom, 8);
    for (int q = 0; q < ir.GetNPoints(); q++) {
        const mfem::IntegrationPoint& ip = ir.IntPoint(q);
        trans.SetIntPoint(&ip);
        const double w = ip.weight * std::abs(trans.Weight());
        fe->CalcShape(ip, shape);
        for (int k = 0; k < n; k++) {
            lumped(k) += w * shape(k);
            for (int j = 0; j < n; j++) {
                mass(k, j) += w * shape(k) * shape(j);
            }
        }
    }
}

/// G(i, j) = int M_i N_j = sum_k A(i, k) mass(k, j)
mfem::DenseMatrix Pairing(const DualCoefficients& A, const mfem::DenseMatrix& mass) {
    const int n = mass.Height();
    mfem::DenseMatrix G(n);
    G = 0.0;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                G(i, j) += A[i * MAX_DUAL_NODES + k] * mass(k, j);
            }
        }
    }
    return G;
}

/// Row i of A as a vector of n coefficients
std::vector<double> Row(const DualCoefficients& A, int i, int n) {
    return std::vector<double>(A.begin() + i * MAX_DUAL_NODES, A.begin() + i * MAX_DUAL_NODES + n);
}

TEST(MortarDualBasis, ReferenceClosedForms) {
    // Simplices: M_i = (d + 2) N_i - 1, so A_ii = d + 1 and A_ij = -1.
    for (auto geom : {mfem::Geometry::SEGMENT, mfem::Geometry::TRIANGLE}) {
        const int n = NumDualNodes(geom);
        const DualCoefficients A = DualBasisCoefficients(geom);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                EXPECT_DOUBLE_EQ(A[i * MAX_DUAL_NODES + j], i == j ? n : -1.0);
            }
        }
    }
    // Square: M_(p,q)(x, y) = m_p(x) m_q(y) with m_0 = 2 - 3x, m_1 = 3x - 1 (§7.4 on [0, 1]).
    auto fe = LinearElement(mfem::Geometry::SQUARE);
    const DualCoefficients A = DualBasisCoefficients(mfem::Geometry::SQUARE);
    const int p_of[4] = {0, 1, 1, 0};
    const int q_of[4] = {0, 0, 1, 1};
    auto m = [](int p, double t) {
        return p == 0 ? 2.0 - 3.0 * t : 3.0 * t - 1.0;
    };
    mfem::Vector shape(4);
    for (double x : {0.0, 0.13, 0.5, 0.77, 1.0}) {
        for (double y : {0.0, 0.31, 0.62, 1.0}) {
            mfem::IntegrationPoint ip;
            ip.Set2(x, y);
            fe->CalcShape(ip, shape);
            for (int i = 0; i < 4; i++) {
                double value = 0.0;
                for (int j = 0; j < 4; j++) {
                    value += A[i * MAX_DUAL_NODES + j] * shape(j);
                }
                EXPECT_NEAR(value, m(p_of[i], x) * m(q_of[i], y), TOL) << "node " << i;
            }
        }
    }
}

TEST(MortarDualBasis, ElementCoefficientsAreBiorthogonal) {
    for (const TestElement& te : TestElements()) {
        mfem::DenseMatrix mass;
        mfem::Vector lumped;
        ElementIntegrals(te, mass, lumped);
        const int n = mass.Height();
        const DualCoefficients A = ElementDualBasisCoefficients(mass, lumped);
        const mfem::DenseMatrix G = Pairing(A, mass);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                EXPECT_NEAR(G(i, j), i == j ? lumped(j) : 0.0, TOL * lumped(j))
                    << te.name << " i " << i << " j " << j;
            }
        }
        const DualCoefficients A_ref = DualBasisCoefficients(te.geom);
        if (te.constant_jacobian) {
            for (int k = 0; k < MAX_DUAL_NODES * MAX_DUAL_NODES; k++) {
                EXPECT_NEAR(A[k], A_ref[k], TOL) << te.name << " entry " << k;
            }
        } else {
            // The reference (closed form) coefficients leave D non-diagonal here.
            const mfem::DenseMatrix G_ref = Pairing(A_ref, mass);
            double max_off = 0.0;
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    if (i != j) {
                        max_off = std::max(max_off, std::abs(G_ref(i, j)) / lumped(j));
                    }
                }
            }
            EXPECT_GT(max_off, 1e-3) << te.name;
        }
    }
}

TEST(MortarDualBasis, EveryDropPatternKeepsPartitionOfUnityAndBiorthogonality) {
    for (const TestElement& te : TestElements()) {
        mfem::DenseMatrix mass;
        mfem::Vector lumped;
        ElementIntegrals(te, mass, lumped);
        const int n = mass.Height();
        const DualCoefficients A0 = ElementDualBasisCoefficients(mass, lumped);
        for (int pattern = 0; pattern < (1 << n); pattern++) {
            std::array<bool, MAX_DUAL_NODES> dropped = {false, false, false, false};
            int num_kept = 0;
            for (int k = 0; k < n; k++) {
                dropped[k] = (pattern >> k) & 1;
                num_kept += !dropped[k];
            }
            const DualCoefficients A = ModifiedDualBasisCoefficients(te.geom, A0, dropped);
            if (pattern == 0) {
                EXPECT_EQ(A, A0);
            }
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n && dropped[i]; j++) {
                    EXPECT_EQ(A[i * MAX_DUAL_NODES + j], 0.0);
                }
            }
            if (num_kept == 0) {
                continue;
            }
            // Partition of unity: sum_i M_i = 1  <=>  every column of A sums to 1 (the N_j are
            // independent and sum to 1).
            for (int j = 0; j < n; j++) {
                double column = 0.0;
                for (int i = 0; i < n; i++) {
                    column += A[i * MAX_DUAL_NODES + j];
                }
                EXPECT_NEAR(column, 1.0, TOL) << te.name << " pattern " << pattern;
            }
            const mfem::DenseMatrix G = Pairing(A, mass);
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    if (!dropped[i] && !dropped[j]) {
                        EXPECT_NEAR(G(i, j), i == j ? lumped(j) : 0.0, TOL * lumped(j))
                            << te.name << " pattern " << pattern << " i " << i << " j " << j;
                    }
                }
            }
        }
    }
}

TEST(MortarDualBasis, DroppedMultiplierGoesToEdgeNeighbours) {
    using G = mfem::Geometry;
    const DualCoefficients A = DualBasisCoefficients(G::SQUARE);
    auto expect_row = [&](const DualCoefficients& B, int i, const std::vector<double>& weights) {
        // Expected row i: A_i + sum_b weights[b] A_b
        for (int j = 0; j < 4; j++) {
            double e = A[i * MAX_DUAL_NODES + j];
            for (int b = 0; b < 4; b++) {
                e += weights[b] * A[b * MAX_DUAL_NODES + j];
            }
            EXPECT_NEAR(B[i * MAX_DUAL_NODES + j], e, TOL) << "row " << i << " col " << j;
        }
    };
    // One vertex (0) on a box edge: its edge neighbours 1 and 3 each get half, 2 nothing.
    {
        const auto B = ModifiedDualBasisCoefficients(G::SQUARE, A, {true, false, false, false});
        expect_row(B, 1, {0.5, 0, 0, 0});
        expect_row(B, 3, {0.5, 0, 0, 0});
        expect_row(B, 2, {0, 0, 0, 0});
    }
    // Two diagonal vertices (0, 2) dropped: 1 and 3 are edge neighbours of both.
    {
        const auto B = ModifiedDualBasisCoefficients(G::SQUARE, A, {true, false, true, false});
        expect_row(B, 1, {0.5, 0, 0.5, 0});
        expect_row(B, 3, {0.5, 0, 0.5, 0});
    }
    // Three dropped (0, 1, 3): 1 and 3 go to their edge neighbour 2, and 0, whose edge
    // neighbours are all dropped, to all kept nodes (only 2).
    {
        const auto B = ModifiedDualBasisCoefficients(G::SQUARE, A, {true, true, false, true});
        expect_row(B, 2, {1, 1, 0, 1});
    }
}

TEST(MortarDualBasis, ModifiedClosedFormsOfTheTheory) {
    using G = mfem::Geometry;
    // Segment, node 0 at a box corner: M_1 = 1 (10.1)
    {
        const auto A = ModifiedDualBasisCoefficients(
            G::SEGMENT, DualBasisCoefficients(G::SEGMENT), {true, false, false, false});
        EXPECT_EQ(Row(A, 1, 2), (std::vector<double>{1.0, 1.0}));
    }
    // Triangle, vertex 0 on a box edge: M_1 = 1/2 + 2 (N_1 - N_2), M_2 = 1/2 - 2 (N_1 - N_2)
    // (§10.3 with b = 2), written in the shape functions using 1 = N_0 + N_1 + N_2.
    {
        const auto A = ModifiedDualBasisCoefficients(
            G::TRIANGLE, DualBasisCoefficients(G::TRIANGLE), {true, false, false, false});
        const auto r1 = Row(A, 1, 3), r2 = Row(A, 2, 3);
        const double e1[3] = {0.5, 2.5, -1.5}, e2[3] = {0.5, -1.5, 2.5};
        for (int j = 0; j < 3; j++) {
            EXPECT_NEAR(r1[j], e1[j], TOL);
            EXPECT_NEAR(r2[j], e2[j], TOL);
        }
    }
    // Triangle, two vertices dropped (element at a face corner): the kept multiplier is 1
    {
        const auto A = ModifiedDualBasisCoefficients(
            G::TRIANGLE, DualBasisCoefficients(G::TRIANGLE), {true, true, false, false});
        for (double c : Row(A, 2, 3)) {
            EXPECT_NEAR(c, 1.0, TOL);
        }
    }
    // Square, nodes 0 and 1 (the y = 0 element edge) on a box edge: the tensor product of the
    // modified segment across (constant 1) and the plain dual along x: M_3 = m_0(x), M_2 = m_1(x),
    // with m_0 = 2 n_0 - n_1 and n_0(x) = N_0 + N_3, n_1(x) = N_1 + N_2.
    {
        const auto A = ModifiedDualBasisCoefficients(
            G::SQUARE, DualBasisCoefficients(G::SQUARE), {true, true, false, false});
        const auto r2 = Row(A, 2, 4), r3 = Row(A, 3, 4);
        const double e3[4] = {2.0, -1.0, -1.0, 2.0}, e2[4] = {-1.0, 2.0, 2.0, -1.0};
        for (int j = 0; j < 4; j++) {
            EXPECT_NEAR(r3[j], e3[j], TOL);
            EXPECT_NEAR(r2[j], e2[j], TOL);
        }
    }
    // Square at a face corner: nodes 0, 1, 3 dropped, the kept multiplier is 1
    {
        const auto A = ModifiedDualBasisCoefficients(
            G::SQUARE, DualBasisCoefficients(G::SQUARE), {true, true, false, true});
        for (double c : Row(A, 2, 4)) {
            EXPECT_NEAR(c, 1.0, TOL);
        }
    }
}

TEST(MortarDualBasis, ModifiedCoefficientsKeepThePartitionOfUnity) {
    // General crosspoint modification (theory manual §9.7) on an order-2-triangle-like element:
    // 6 nodes, vertices 0-2 outside the partition of unity (unity = false), mid-edge nodes 3-5 in
    // it, refined-element edges as in the LOR split of a tri-6. Coefficients A arbitrary (the rule
    // only moves rows). Dropping vertex 0 and mid-edge node 3 (a box edge through 0 and 3):
    // - vertex 0 hands nothing on; mid-edge node 3 goes to its kept unity neighbours 4 and 5
    //   (half each);
    // - so the unity rows still sum to the unmodified unity rows' sum (the constant).
    const int n = 6;
    std::vector<double> A(n * n);
    for (int i = 0; i < n * n; i++) {
        A[i] = std::sin(1.0 + i); // arbitrary
    }
    const std::vector<std::array<int, 2>> edges = {
        {0, 3}, {0, 5}, {3, 5}, {1, 3}, {1, 4}, {3, 4}, {2, 4}, {2, 5}, {4, 5}};
    const std::vector<bool> unity = {false, false, false, true, true, true};
    const std::vector<bool> dropped = {true, false, false, true, false, false};
    const std::vector<double> M = ModifiedCoefficients(n, edges, A, dropped, unity);
    for (int j = 0; j < n; j++) {
        EXPECT_EQ(M[0 * n + j], 0.0);
        EXPECT_EQ(M[3 * n + j], 0.0);
        EXPECT_NEAR(M[1 * n + j], A[1 * n + j], TOL); // kept vertices unchanged
        EXPECT_NEAR(M[2 * n + j], A[2 * n + j], TOL);
        EXPECT_NEAR(M[4 * n + j], A[4 * n + j] + 0.5 * A[3 * n + j], TOL);
        EXPECT_NEAR(M[5 * n + j], A[5 * n + j] + 0.5 * A[3 * n + j], TOL);
        const double unity_sum = A[3 * n + j] + A[4 * n + j] + A[5 * n + j];
        EXPECT_NEAR(M[4 * n + j] + M[5 * n + j], unity_sum, TOL);
    }
    // Every node in the partition of unity: the general rule is the linear one
    const DualCoefficients A4 = DualBasisCoefficients(mfem::Geometry::SQUARE);
    const std::array<bool, MAX_DUAL_NODES> dropped4 = {true, true, false, false};
    const DualCoefficients M4 = ModifiedDualBasisCoefficients(mfem::Geometry::SQUARE, A4, dropped4);
    std::vector<double> A4v(16);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            A4v[i * 4 + j] = A4[i * MAX_DUAL_NODES + j];
        }
    }
    const std::vector<double> M4v = ModifiedCoefficients(4,
                                                         LinearElementEdges(mfem::Geometry::SQUARE),
                                                         A4v,
                                                         {true, true, false, false},
                                                         {true, true, true, true});
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            EXPECT_EQ(M4v[i * 4 + j], M4[i * MAX_DUAL_NODES + j]);
        }
    }
}

} // namespace
