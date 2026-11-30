/**
 * @file test_mortar_dual_basis.cpp
 * @brief Checks the dual multiplier basis and its crosspoint modification
 *
 * The functions of src/periodic_bcs/mortar_dual_basis.hpp return the coefficients A of the
 * multipliers M = A phi of one element, biorthogonal to its shape functions N. All integrals are
 * exact: MFEM shape functions, the element's own map (its Jacobian included), and quadrature rules
 * of more than the degree every integrand here needs.
 * Linear elements (phi = N; segment, triangle, square):
 * - closed forms on the reference element (§7.2–7.4): 3N_i - 1 on segments, 4N_i - 1 on
 *   triangles, and the tensor product (2 - 3x)(2 - 3y), ... on the unit square, at points;
 * - per-element coefficients A = diag(s) (M^E)^-1 on a reference element, a stretched triangle, a
 *   parallelogram, a trapezoid and a general quad: biorthogonality int M_i N_j = delta_ij int N_j
 *   over the physical element; agreement with the closed forms where the Jacobian is constant; and
 *   on the trapezoid, a check that the closed form is NOT biorthogonal (why per-element A exists);
 * - every set of dropped nodes on every one of those elements: dropped rows are zero, the kept
 *   multipliers form a partition of unity, and they stay biorthogonal to the kept shape functions;
 * - which kept nodes receive a dropped node's multiplier (edge neighbours, else all kept nodes), on
 *   quads with one vertex and with two diagonal vertices dropped;
 * - the modified forms of the theory: (10.1) for the segment, the §10.3 triangle form with b = 2,
 *   the tensor-product square at a box edge, and the constant 1 at a corner.
 * Order 2 (theory manual §9.7; phi = the LOR hats of the 4 refined elements, N the order-2 shapes),
 * on a reference, a sliver and a stretched 6-node triangle and on a square, a 1:50 rectangle, a
 * trapezoid and a general convex 9-node quadrilateral (no mesh, no MPI):
 * - d > 0 on every node, and int N_j = 0 exactly at the triangle's vertices;
 * - biorthogonality int psi_i N_j = delta_ij d_j, and the unity multipliers sum to 1;
 * - the 9-node quad's int N_j = w_a w_b det J(node) (GLL weights 1/6, 2/3, 1/6), positive on every
 *   valid quad;
 * - the crosspoint rule with the unity flags keeps the unity sum.
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     exaconstit_tests --gtest_filter='MortarDualBasis.*'
 */
#include "mfem.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "periodic_bcs/mortar_dual_basis.hpp"
#include <gtest/gtest.h>

namespace {

using exaconstit::periodic::BiorthogonalCoefficients;
using exaconstit::periodic::LinearElementEdges;
using exaconstit::periodic::ModifiedCoefficients;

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

/// Number of vertices of a linear boundary element
int NumNodes(mfem::Geometry::Type geom) {
    return mfem::Geometry::NumVerts[geom];
}

/**
 * @brief The theory's closed-form dual coefficients of a linear element with a constant Jacobian
 *
 * Simplices: \f$A = (d + 2) I - \mathbf{1}\mathbf{1}^T\f$ with d the dimension (§7.2), so
 * \f$A_{ii} = n\f$, \f$A_{ij} = -1\f$. Square (parallelograms): the Kronecker product
 * \f$A_{(p,q),(p',q')} = a_{pp'} a_{qq'}\f$ of the segment matrix a = [[2, -1], [-1, 2]] (§7.4),
 * with (p, q) the x and y side of each MFEM vertex (0,0), (1,0), (1,1), (0,1).
 */
mfem::DenseMatrix ClosedFormCoefficients(mfem::Geometry::Type geom) {
    const int n = NumNodes(geom);
    mfem::DenseMatrix A(n);
    if (geom == mfem::Geometry::SQUARE) {
        const double a[2][2] = {{2.0, -1.0}, {-1.0, 2.0}};
        const int p_of[4] = {0, 1, 1, 0};
        const int q_of[4] = {0, 0, 1, 1};
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                A(i, j) = a[p_of[i]][p_of[j]] * a[q_of[i]][q_of[j]];
            }
        }
    } else {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                A(i, j) = i == j ? static_cast<double>(n) : -1.0;
            }
        }
    }
    return A;
}

/// Every node in the partition of unity (linear elements)
std::vector<bool> AllUnity(int n) {
    return std::vector<bool>(n, true);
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

/// The element's map (its vertices through the linear element)
void SetMap(const std::vector<std::vector<double>>& vertices,
            const mfem::FiniteElement& fe,
            mfem::IsoparametricTransformation& trans) {
    const int n = fe.GetDof();
    const int dim = static_cast<int>(vertices[0].size());
    mfem::DenseMatrix point_mat(dim, n);
    for (int k = 0; k < n; k++) {
        for (int d = 0; d < dim; d++) {
            point_mat(d, k) = vertices[k][d];
        }
    }
    trans.SetFE(&fe);
    trans.SetPointMat(point_mat);
}

/// Mass matrix and lumped mass over the physical element
void LinearIntegrals(const TestElement& te, mfem::DenseMatrix& mass, mfem::Vector& lumped) {
    auto fe = LinearElement(te.geom);
    const int n = fe->GetDof();
    mfem::IsoparametricTransformation trans;
    SetMap(te.vertices, *fe, trans);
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

/// G(i, j) = int M_i N_j = (A X)(i, j)
mfem::DenseMatrix Pairing(const mfem::DenseMatrix& A, const mfem::DenseMatrix& cross) {
    mfem::DenseMatrix G(A.Height(), cross.Width());
    mfem::Mult(A, cross, G);
    return G;
}

/// Row i of A
std::vector<double> Row(const mfem::DenseMatrix& A, int i) {
    std::vector<double> r(A.Width());
    for (int j = 0; j < A.Width(); j++) {
        r[j] = A(i, j);
    }
    return r;
}

/// Coefficients with only the given nodes dropped, every node in the partition of unity
mfem::DenseMatrix
Modified(mfem::Geometry::Type geom, const mfem::DenseMatrix& A, const std::vector<bool>& dropped) {
    return ModifiedCoefficients(LinearElementEdges(geom), A, dropped, AllUnity(A.Height()));
}

TEST(MortarDualBasis, ReferenceClosedForms) {
    // On the reference elements the per-element coefficients are the closed forms, and the square's
    // are M_(p,q)(x, y) = m_p(x) m_q(y) with m_0 = 2 - 3x, m_1 = 3x - 1 (§7.4 on [0, 1]).
    for (const TestElement& te : TestElements()) {
        if (std::string(te.name).find("reference") == std::string::npos) {
            continue;
        }
        mfem::DenseMatrix mass;
        mfem::Vector lumped;
        LinearIntegrals(te, mass, lumped);
        const mfem::DenseMatrix A = BiorthogonalCoefficients(mass, lumped);
        const mfem::DenseMatrix A_ref = ClosedFormCoefficients(te.geom);
        for (int i = 0; i < A.Height(); i++) {
            for (int j = 0; j < A.Width(); j++) {
                EXPECT_NEAR(A(i, j), A_ref(i, j), TOL) << te.name << " i " << i << " j " << j;
            }
        }
    }
    auto fe = LinearElement(mfem::Geometry::SQUARE);
    const mfem::DenseMatrix A = ClosedFormCoefficients(mfem::Geometry::SQUARE);
    const int p_of[4] = {0, 1, 1, 0};
    const int q_of[4] = {0, 0, 1, 1};
    auto m = [](int p, double t) {
        return p == 0 ? 2.0 - 3.0 * t : 3.0 * t - 1.0;
    };
    mfem::Vector shape(4), value(4);
    for (double x : {0.0, 0.13, 0.5, 0.77, 1.0}) {
        for (double y : {0.0, 0.31, 0.62, 1.0}) {
            mfem::IntegrationPoint ip;
            ip.Set2(x, y);
            fe->CalcShape(ip, shape);
            A.Mult(shape, value);
            for (int i = 0; i < 4; i++) {
                EXPECT_NEAR(value(i), m(p_of[i], x) * m(q_of[i], y), TOL) << "node " << i;
            }
        }
    }
}

TEST(MortarDualBasis, ElementCoefficientsAreBiorthogonal) {
    for (const TestElement& te : TestElements()) {
        mfem::DenseMatrix mass;
        mfem::Vector lumped;
        LinearIntegrals(te, mass, lumped);
        const int n = mass.Height();
        const mfem::DenseMatrix A = BiorthogonalCoefficients(mass, lumped);
        const mfem::DenseMatrix G = Pairing(A, mass);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                EXPECT_NEAR(G(i, j), i == j ? lumped(j) : 0.0, TOL * lumped(j))
                    << te.name << " i " << i << " j " << j;
            }
        }
        const mfem::DenseMatrix A_ref = ClosedFormCoefficients(te.geom);
        if (te.constant_jacobian) {
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    EXPECT_NEAR(A(i, j), A_ref(i, j), TOL) << te.name << " i " << i << " j " << j;
                }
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
        LinearIntegrals(te, mass, lumped);
        const int n = mass.Height();
        const mfem::DenseMatrix A0 = BiorthogonalCoefficients(mass, lumped);
        for (int pattern = 0; pattern < (1 << n); pattern++) {
            std::vector<bool> dropped(n);
            int num_kept = 0;
            for (int k = 0; k < n; k++) {
                dropped[k] = (pattern >> k) & 1;
                num_kept += !dropped[k];
            }
            const mfem::DenseMatrix A = Modified(te.geom, A0, dropped);
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < n; j++) {
                    if (dropped[i]) {
                        EXPECT_EQ(A(i, j), 0.0);
                    } else if (pattern == 0) {
                        EXPECT_EQ(A(i, j), A0(i, j));
                    }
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
                    column += A(i, j);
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
    const mfem::DenseMatrix A = ClosedFormCoefficients(G::SQUARE);
    auto expect_row = [&](const mfem::DenseMatrix& B, int i, const std::vector<double>& weights) {
        // Expected row i: A_i + sum_b weights[b] A_b
        for (int j = 0; j < 4; j++) {
            double e = A(i, j);
            for (int b = 0; b < 4; b++) {
                e += weights[b] * A(b, j);
            }
            EXPECT_NEAR(B(i, j), e, TOL) << "row " << i << " col " << j;
        }
    };
    // One vertex (0) on a box edge: its edge neighbours 1 and 3 each get half, 2 nothing.
    {
        const auto B = Modified(G::SQUARE, A, {true, false, false, false});
        expect_row(B, 1, {0.5, 0, 0, 0});
        expect_row(B, 3, {0.5, 0, 0, 0});
        expect_row(B, 2, {0, 0, 0, 0});
    }
    // Two diagonal vertices (0, 2) dropped: 1 and 3 are edge neighbours of both.
    {
        const auto B = Modified(G::SQUARE, A, {true, false, true, false});
        expect_row(B, 1, {0.5, 0, 0.5, 0});
        expect_row(B, 3, {0.5, 0, 0.5, 0});
    }
    // Three dropped (0, 1, 3): 1 and 3 go to their edge neighbour 2, and 0, whose edge
    // neighbours are all dropped, to all kept nodes (only 2).
    {
        const auto B = Modified(G::SQUARE, A, {true, true, false, true});
        expect_row(B, 2, {1, 1, 0, 1});
    }
}

TEST(MortarDualBasis, ModifiedClosedFormsOfTheTheory) {
    using G = mfem::Geometry;
    // Segment, node 0 at a box corner: M_1 = 1 (10.1)
    {
        const auto A = Modified(G::SEGMENT, ClosedFormCoefficients(G::SEGMENT), {true, false});
        EXPECT_EQ(Row(A, 1), (std::vector<double>{1.0, 1.0}));
    }
    // Triangle, vertex 0 on a box edge: M_1 = 1/2 + 2 (N_1 - N_2), M_2 = 1/2 - 2 (N_1 - N_2)
    // (§10.3 with b = 2), written in the shape functions using 1 = N_0 + N_1 + N_2.
    {
        const auto A = Modified(
            G::TRIANGLE, ClosedFormCoefficients(G::TRIANGLE), {true, false, false});
        const auto r1 = Row(A, 1), r2 = Row(A, 2);
        const double e1[3] = {0.5, 2.5, -1.5}, e2[3] = {0.5, -1.5, 2.5};
        for (int j = 0; j < 3; j++) {
            EXPECT_NEAR(r1[j], e1[j], TOL);
            EXPECT_NEAR(r2[j], e2[j], TOL);
        }
    }
    // Triangle, two vertices dropped (element at a face corner): the kept multiplier is 1
    {
        const auto A = Modified(
            G::TRIANGLE, ClosedFormCoefficients(G::TRIANGLE), {true, true, false});
        for (double c : Row(A, 2)) {
            EXPECT_NEAR(c, 1.0, TOL);
        }
    }
    // Square, nodes 0 and 1 (the y = 0 element edge) on a box edge: the tensor product of the
    // modified segment across (constant 1) and the plain dual along x: M_3 = m_0(x), M_2 = m_1(x),
    // with m_0 = 2 n_0 - n_1 and n_0(x) = N_0 + N_3, n_1(x) = N_1 + N_2.
    {
        const auto A = Modified(
            G::SQUARE, ClosedFormCoefficients(G::SQUARE), {true, true, false, false});
        const auto r2 = Row(A, 2), r3 = Row(A, 3);
        const double e3[4] = {2.0, -1.0, -1.0, 2.0}, e2[4] = {-1.0, 2.0, 2.0, -1.0};
        for (int j = 0; j < 4; j++) {
            EXPECT_NEAR(r3[j], e3[j], TOL);
            EXPECT_NEAR(r2[j], e2[j], TOL);
        }
    }
    // Square at a face corner: nodes 0, 1, 3 dropped, the kept multiplier is 1
    {
        const auto A = Modified(
            G::SQUARE, ClosedFormCoefficients(G::SQUARE), {true, true, false, true});
        for (double c : Row(A, 2)) {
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
    mfem::DenseMatrix A(n);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A(i, j) = std::sin(1.0 + i * n + j); // arbitrary
        }
    }
    const std::vector<std::array<int, 2>> edges = {
        {0, 3}, {0, 5}, {3, 5}, {1, 3}, {1, 4}, {3, 4}, {2, 4}, {2, 5}, {4, 5}};
    const std::vector<bool> unity = {false, false, false, true, true, true};
    const std::vector<bool> dropped = {true, false, false, true, false, false};
    const mfem::DenseMatrix M = ModifiedCoefficients(edges, A, dropped, unity);
    for (int j = 0; j < n; j++) {
        EXPECT_EQ(M(0, j), 0.0);
        EXPECT_EQ(M(3, j), 0.0);
        EXPECT_NEAR(M(1, j), A(1, j), TOL); // kept vertices unchanged
        EXPECT_NEAR(M(2, j), A(2, j), TOL);
        EXPECT_NEAR(M(4, j), A(4, j) + 0.5 * A(3, j), TOL);
        EXPECT_NEAR(M(5, j), A(5, j) + 0.5 * A(3, j), TOL);
        const double unity_sum = A(3, j) + A(4, j) + A(5, j);
        EXPECT_NEAR(M(4, j) + M(5, j), unity_sum, TOL);
    }
}

/// An order-2 parent: geometry and the physical positions of its vertices (straight-sided)
struct OrderTwoElement {
    const char* name;
    mfem::Geometry::Type geom;
    std::vector<std::vector<double>> vertices;
};

/**
 * @brief X, the phi and the shape integrals of an order-2 parent (theory manual (9.7a))
 *
 * phi_k: the LOR hats, linear on each of the 4 refined elements of the reference element (their
 * corners are order-2 nodes, found by their reference coordinates); N_j: MFEM's order-2 shapes.
 * The physical map is the (bi)linear map of the vertices, so a refined element is the image of its
 * reference sub-element, and every integral is taken in the parent's reference coordinates.
 */
void OrderTwoIntegrals(const OrderTwoElement& te,
                       mfem::DenseMatrix& cross,
                       mfem::Vector& phi_integrals,
                       mfem::Vector& shape_integrals,
                       std::vector<std::array<int, 2>>& edges) {
    const bool tri = te.geom == mfem::Geometry::TRIANGLE;
    mfem::H1_FECollection fec(2, 2);
    const mfem::FiniteElement& fe = *fec.FiniteElementForGeometry(te.geom);
    auto linear = LinearElement(te.geom);
    mfem::IsoparametricTransformation parent_map;
    SetMap(te.vertices, *linear, parent_map);
    const int n = fe.GetDof();
    auto node_at = [&](double x, double y) {
        for (int k = 0; k < n; k++) {
            const mfem::IntegrationPoint& ip = fe.GetNodes().IntPoint(k);
            if (std::abs(ip.x - x) < 1e-12 && std::abs(ip.y - y) < 1e-12) {
                return k;
            }
        }
        ADD_FAILURE() << "no order-2 node at " << x << ", " << y;
        return 0;
    };
    // Corners of the refined elements in reference coordinates, MFEM vertex order
    const std::vector<std::vector<std::array<double, 2>>> subs =
        tri ? std::vector<std::vector<std::array<double, 2>>>{{{0, 0}, {.5, 0}, {0, .5}},
                                                              {{.5, 0}, {1, 0}, {.5, .5}},
                                                              {{0, .5}, {.5, .5}, {0, 1}},
                                                              {{.5, .5}, {0, .5}, {.5, 0}}}
            : std::vector<std::vector<std::array<double, 2>>>{{{0, 0}, {.5, 0}, {.5, .5}, {0, .5}},
                                                              {{.5, 0}, {1, 0}, {1, .5}, {.5, .5}},
                                                              {{.5, .5}, {1, .5}, {1, 1}, {.5, 1}},
                                                              {{0, .5}, {.5, .5}, {.5, 1}, {0, 1}}};
    cross.SetSize(n);
    cross = 0.0;
    phi_integrals.SetSize(n);
    phi_integrals = 0.0;
    shape_integrals.SetSize(n);
    shape_integrals = 0.0;
    edges.clear();
    const int nv = NumNodes(te.geom);
    mfem::Vector phi(nv), N(n);
    const mfem::IntegrationRule& ir = mfem::IntRules.Get(te.geom, 8);
    for (const auto& sub : subs) {
        std::vector<std::vector<double>> corners;
        std::vector<int> local(nv);
        for (int v = 0; v < nv; v++) {
            corners.push_back({sub[v][0], sub[v][1]});
            local[v] = node_at(sub[v][0], sub[v][1]);
        }
        for (const auto& e : LinearElementEdges(te.geom)) {
            edges.push_back({local[e[0]], local[e[1]]});
        }
        mfem::IsoparametricTransformation sub_map; // sub-element -> parent reference
        SetMap(corners, *linear, sub_map);
        for (int q = 0; q < ir.GetNPoints(); q++) {
            const mfem::IntegrationPoint& ip = ir.IntPoint(q);
            sub_map.SetIntPoint(&ip);
            mfem::Vector xi(2);
            sub_map.Transform(ip, xi);
            mfem::IntegrationPoint parent_ip;
            parent_ip.Set2(xi(0), xi(1));
            parent_map.SetIntPoint(&parent_ip);
            const double w = ip.weight * std::abs(sub_map.Weight()) * std::abs(parent_map.Weight());
            linear->CalcShape(ip, phi);
            fe.CalcShape(parent_ip, N);
            for (int k = 0; k < nv; k++) {
                phi_integrals(local[k]) += w * phi(k);
                for (int j = 0; j < n; j++) {
                    cross(local[k], j) += w * phi(k) * N(j);
                }
            }
            for (int j = 0; j < n; j++) {
                shape_integrals(j) += w * N(j);
            }
        }
    }
}

TEST(MortarDualBasis, OrderTwoDualOnDistortedAndSkinnyElements) {
    using G = mfem::Geometry;
    const std::vector<OrderTwoElement> elements = {
        {"reference triangle", G::TRIANGLE, {{0, 0}, {1, 0}, {0, 1}}},
        {"sliver triangle", G::TRIANGLE, {{0, 0}, {1, 0}, {0.5, 0.01}}},
        {"stretched triangle", G::TRIANGLE, {{0.2, 0.1}, {2.0, 0.4}, {0.5, 1.3}}},
        {"square", G::SQUARE, {{0, 0}, {1, 0}, {1, 1}, {0, 1}}},
        {"1:50 rectangle", G::SQUARE, {{0, 0}, {1, 0}, {1, 0.02}, {0, 0.02}}},
        {"trapezoid", G::SQUARE, {{0, 0}, {1, 0}, {0.7, 1}, {0.3, 1}}},
        {"general convex quad", G::SQUARE, {{0, 0}, {1.1, -0.1}, {1.3, 0.9}, {-0.2, 1.2}}},
    };
    for (const OrderTwoElement& te : elements) {
        mfem::DenseMatrix X;
        mfem::Vector s_phi, s_N;
        std::vector<std::array<int, 2>> edges;
        OrderTwoIntegrals(te, X, s_phi, s_N, edges);
        const int n = X.Height();
        const double area = s_phi.Sum();
        // d (9.7b): the consistent load share where positive (unity nodes), else int phi
        std::vector<bool> unity(n);
        mfem::Vector d(n);
        for (int j = 0; j < n; j++) {
            unity[j] = s_N(j) > 1e-10 * area;
            d(j) = unity[j] ? s_N(j) : s_phi(j);
            EXPECT_GT(d(j), 0.0) << te.name << " node " << j;
            if (te.geom == G::TRIANGLE) {
                // Corners: no share of a uniform traction; mid-sides a third each
                EXPECT_EQ(unity[j], j >= 3) << te.name << " node " << j;
                EXPECT_NEAR(s_N(j), j < 3 ? 0.0 : area / 3.0, TOL * area) << te.name;
            }
        }
        if (te.geom == G::SQUARE) {
            // int N_j = w_a w_b det J(node j) with the GLL weights 1/6, 2/3, 1/6: GLL quadrature
            // with 3 points is exact for l_a(xi) times the affine det J, so d > 0 on any valid quad
            auto linear = LinearElement(te.geom);
            mfem::IsoparametricTransformation map;
            SetMap(te.vertices, *linear, map);
            mfem::H1_FECollection fec(2, 2);
            const mfem::FiniteElement& fe = *fec.FiniteElementForGeometry(G::SQUARE);
            for (int j = 0; j < n; j++) {
                mfem::IntegrationPoint ip = fe.GetNodes().IntPoint(j);
                map.SetIntPoint(&ip);
                auto weight = [](double t) {
                    return std::abs(t - 0.5) < 1e-12 ? 2.0 / 3.0 : 1.0 / 6.0;
                };
                EXPECT_NEAR(s_N(j), weight(ip.x) * weight(ip.y) * map.Weight(), TOL * area)
                    << te.name << " node " << j;
            }
        }
        const mfem::DenseMatrix A = BiorthogonalCoefficients(X, d);
        // Biorthogonality: int psi_i N_j = (A X)_ij = delta_ij d_j
        const mfem::DenseMatrix P = Pairing(A, X);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                EXPECT_NEAR(P(i, j), i == j ? d(j) : 0.0, 1e-12 * area)
                    << te.name << " i " << i << " j " << j;
            }
        }
        // Constants through the unity nodes (9.7c): sum_{i in U} psi_i = 1, i.e. every column
        // of the unity rows of A sums to 1 (the phi_k sum to 1 and are independent)
        for (int k = 0; k < n; k++) {
            double column = 0.0;
            for (int i = 0; i < n; i++) {
                column += unity[i] ? A(i, k) : 0.0;
            }
            EXPECT_NEAR(column, 1.0, 1e-11) << te.name << " column " << k;
        }
        // The crosspoint rule keeps it: drop the nodes of the element side through vertices 0, 1
        // (a box edge), corners and mid-side alike
        mfem::H1_FECollection fec(2, 2);
        const mfem::FiniteElement& fe = *fec.FiniteElementForGeometry(te.geom);
        std::vector<bool> dropped(n, false);
        for (int j = 0; j < n; j++) {
            dropped[j] = std::abs(fe.GetNodes().IntPoint(j).y) < 1e-12; // the y = 0 side
        }
        const mfem::DenseMatrix M = ModifiedCoefficients(edges, A, dropped, unity);
        for (int k = 0; k < n; k++) {
            double column = 0.0;
            for (int i = 0; i < n; i++) {
                column += (unity[i] && !dropped[i]) ? M(i, k) : 0.0;
            }
            EXPECT_NEAR(column, 1.0, 1e-11) << te.name << " modified, column " << k;
        }
        const mfem::DenseMatrix PM = Pairing(M, X);
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (!dropped[i] && !dropped[j]) {
                    EXPECT_NEAR(PM(i, j), i == j ? d(j) : 0.0, 1e-12 * area)
                        << te.name << " modified, i " << i << " j " << j;
                }
            }
        }
    }
}

} // namespace
