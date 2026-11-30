/**
 * @file test_mortar_assembly.cpp
 * @brief Checks the assembled mortar constraint matrix C = [-D | A^m] (AssembleMortarConstraints)
 *
 * Meshes: box [0, 2] x [0, 1] x [0, 1.5], hex and tet, order 1 and 2, both DOF orderings, matching
 * or with the y-max and z-max faces perturbed in plane (non-matching faces and edges). All checks
 * are exact identities of the discrete operator, so they hold at every rank count (registered at
 * 1–4 ranks):
 * - constants: C u = 0 for every constant field (A^m 1 = D 1, theory §11.2);
 * - affine fields u = G X: every row (node i, component c) of C u equals
 *   W_i * (G (Pi(X) - X))_c, with W_i the row's multiplier integral and Pi(X) - X the translation
 *   of the row's face pair or edge (linear reproduction, §11.2, and the right-hand side of (3.8));
 * - matching meshes: C u = 0 for a smooth periodic field u (the nodal traces agree on opposite
 *   faces, so any mix-up of columns, such as a doubled orientation permutation (§11.1), shows);
 * - non-matching meshes: C u is small (interpolation error) for the same field;
 * - D is diagonal on the nodes that carry a multiplier (1 rank; catches a wrong dual basis, which
 *   the identities above would not);
 * - rows: exactly the expected rows carry entries, for full periodicity and two partial masks
 *   (§12), and the multiplier integrals of the rows of the partition of unity add up to the face
 *   areas (also at tet face corners where a neighbouring multiplier is extended; at order 2 on
 *   triangles only the mid-edge rows belong to the partition of unity, theory manual §9.7).
 *
 * In exaconstit_tests (test/exaconstit_tests.hpp):
 *     mpirun -np 3 exaconstit_tests --gtest_filter='*MortarAssembly*'
 */
#include "mfem.hpp"

#include <cmath>
#include <map>
#include <memory>
#include <tuple>

#include "periodic_bcs/mortar_assembly.hpp"
#include "periodic_bcs/mortar_pairing.hpp"
#include "periodic_bcs/periodic_box.hpp"
#include "periodic_bcs/periodic_surface.hpp"
#include "periodic_bcs/periodicity_mask.hpp"
#include <gtest/gtest.h>

namespace {

using namespace exaconstit::periodic;

constexpr double LENGTH[3] = {2.0, 1.0, 1.5};
constexpr int CELLS = 3;
constexpr double AMPLITUDE = 0.05;

struct AssemblyCase {
    std::unique_ptr<mfem::ParMesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    std::unique_ptr<mfem::ParGridFunction> ref_coords;
    std::unique_ptr<PeriodicBox> box;
    std::unique_ptr<PeriodicSurface> surface;
    MortarPairing pairing;
};

AssemblyCase
MakeCase(mfem::Element::Type type, int order, bool perturb, mfem::Ordering::Type ordering) {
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
    AssemblyCase s;
    s.mesh = std::make_unique<mfem::ParMesh>(MPI_COMM_WORLD, serial);
    s.mesh->SetCurvature(order, false, 3, ordering);
    s.fec = std::make_unique<mfem::H1_FECollection>(order, 3);
    s.fes = std::make_unique<mfem::ParFiniteElementSpace>(s.mesh.get(), s.fec.get(), 3, ordering);
    s.ref_coords = std::make_unique<mfem::ParGridFunction>(s.fes.get());
    s.mesh->GetNodes(*s.ref_coords);
    s.box = std::make_unique<PeriodicBox>(*s.ref_coords);
    s.surface = std::make_unique<PeriodicSurface>(*s.box, *s.fes, *s.ref_coords);
    MPI_Comm comm;
    MPI_Comm_dup(MPI_COMM_WORLD, &comm);
    s.pairing = PairMortarElements(*s.box, *s.surface, comm);
    MPI_Comm_free(&comm);
    return s;
}

/// True-DOF vector of the field u(X) on the velocity space
mfem::Vector Field(AssemblyCase& s, std::function<void(const mfem::Vector&, mfem::Vector&)> u) {
    mfem::VectorFunctionCoefficient coef(3, u);
    mfem::ParGridFunction gf(s.fes.get());
    gf.ProjectCoefficient(coef);
    mfem::Vector t(s.fes->GetTrueVSize());
    gf.GetTrueDofs(t);
    return t;
}

/// For every owned row (multiplier true DOF): its surface node and component
struct RowInfo {
    int node;
    int comp;
};

std::vector<RowInfo> Rows(PeriodicSurface& surface) {
    mfem::ParFiniteElementSpace& mfes = surface.GetMultiplierSpace();
    std::vector<RowInfo> rows(mfes.GetTrueVSize(), RowInfo{-1, -1});
    for (int node = 0; node < surface.GetNumNodes(); node++) {
        for (int c = 0; c < 3; c++) {
            const int t = mfes.GetLocalTDofNumber(surface.GetMultiplierVDof(node, c));
            if (t >= 0) {
                rows[t] = {node, c};
            }
        }
    }
    return rows;
}

/// Translation Pi(X) - X of the face pair or edge a constraint row of `loc` belongs to, or false
/// if no row is expected at this node for `mask` and component c
bool RowTranslation(const BoxLocation& loc,
                    int c,
                    const PeriodicBox& box,
                    const PeriodicityMask& mask,
                    double offset[3]) {
    offset[0] = offset[1] = offset[2] = 0.0;
    const int nf = loc.NumFaces();
    if (nf == 0 || nf == 3) {
        return false; // interior or corner: no multiplier
    }
    if (nf == 2) {
        int along = -1;
        for (int d = 0; d < 3; d++) {
            along = loc.side[d] < 0 ? d : along;
        }
        if (mask.EdgeGroupTies(along, c)) {
            // Non-mortar edges: not both transverse sides at the minimum. Pi maps them onto the
            // reference edge at the minimum of both.
            const auto other = PeriodicBox::OtherAxes(along);
            if (loc.side[other[0]] == 0 && loc.side[other[1]] == 0) {
                return false;
            }
            for (int k : other) {
                offset[k] = -loc.side[k] * box.GetLength(k);
            }
            return true;
        }
        // Edge group not tied in c: the node may carry a face row of a tied minimum face it lies on
        // (§12 with the mask-dependent drops). At most one: the node is on the minimum face of
        // `a`, and on some face of the other transverse axis.
        for (int a = 0; a < 3; a++) {
            if (a != along && loc.side[a] == 0 && mask.face_pair[a][c]) {
                offset[a] = box.GetLength(a);
                return true;
            }
        }
        return false;
    }
    for (int a = 0; a < 3; a++) {
        if (loc.side[a] == 0 && mask.face_pair[a][c]) {
            offset[a] = box.GetLength(a);
            return true;
        }
    }
    return false;
}

class MortarAssemblyTest : public ::testing::TestWithParam<
                               std::tuple<mfem::Element::Type, int, bool, mfem::Ordering::Type>> {};

/// Run the identity checks for one mask
void CheckIdentities(AssemblyCase& s, const PeriodicityMask& mask, bool perturb, bool hex) {
    const SurfaceIntegrals integrals = IntegrateSurface(*s.surface, s.pairing);
    AssembledConstraints ac = AssembleMortarConstraints(*s.surface, integrals, *s.fes, mask);
    mfem::HypreParMatrix& C = *ac.C;
    const std::vector<RowInfo> rows = Rows(*s.surface);
    ASSERT_EQ(static_cast<int>(rows.size()), C.Height());
    ac.row_integrals.HostRead();

    // Scale of the entries: largest row integral
    double w_max = 0.0;
    for (int t = 0; t < C.Height(); t++) {
        w_max = std::max(w_max, std::abs(ac.row_integrals(t)));
    }
    MPI_Allreduce(MPI_IN_PLACE, &w_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    const double tol = 1e-12 * w_max * (LENGTH[0] + LENGTH[1] + LENGTH[2]);

    // Surface nodes whose multiplier is in the partition of unity of the face parents holding them
    std::vector<bool> unity_node(s.surface->GetNumNodes(), false);
    for (const SurfaceParent& parent : s.surface->GetFaceParents()) {
        for (size_t k = 0; k < parent.nodes.size(); k++) {
            if (s.surface->IsUnityNode(parent.geom, static_cast<int>(k))) {
                unity_node[parent.nodes[k]] = true;
            }
        }
    }

    mfem::Vector y(C.Height());
    // Constants
    for (int c = 0; c < 3; c++) {
        const mfem::Vector u = Field(s, [c](const mfem::Vector&, mfem::Vector& v) {
            v = 0.0;
            v(c) = 1.0 + c;
        });
        C.Mult(u, y);
        EXPECT_LT(mfem::GlobalLpNorm(mfem::infinity(), y.Normlinf(), MPI_COMM_WORLD), tol)
            << "constant in component " << c;
    }

    // Affine field u = G X
    const double G[3][3] = {{0.3, -1.1, 0.7}, {0.25, 0.9, -0.4}, {-0.6, 0.15, 1.3}};
    const mfem::Vector u = Field(s, [&](const mfem::Vector& X, mfem::Vector& v) {
        for (int i = 0; i < 3; i++) {
            v(i) = G[i][0] * X(0) + G[i][1] * X(1) + G[i][2] * X(2);
        }
    });
    C.Mult(u, y);
    y.HostRead();
    double max_err = 0.0;
    long long num_rows = 0;
    double face_w[3][3] = {}; // [axis][comp]: sum of W over the face rows of the unity nodes
    for (int t = 0; t < C.Height(); t++) {
        const RowInfo& r = rows[t];
        ASSERT_GE(r.node, 0);
        const BoxLocation& loc = s.surface->GetNodeLocation(r.node);
        double off[3];
        const bool expected_row = RowTranslation(loc, r.comp, *s.box, mask, off);
        const double W = ac.row_integrals(t);
        if (!expected_row) {
            EXPECT_EQ(W, 0.0) << "unexpected row at node " << r.node << " comp " << r.comp;
            EXPECT_EQ(y(t), 0.0);
            continue;
        }
        num_rows++;
        EXPECT_GT(W, 0.0) << "row with no multiplier mass, node " << r.node << " comp " << r.comp;
        double expect = 0.0;
        for (int k = 0; k < 3; k++) {
            expect += G[r.comp][k] * off[k];
        }
        expect *= W;
        max_err = std::max(max_err, std::abs(y(t) - expect));
        for (int a = 0; a < 3; a++) {
            if (off[a] > 0.0 && off[(a + 1) % 3] == 0.0 && off[(a + 2) % 3] == 0.0 &&
                unity_node[r.node]) {
                face_w[a][r.comp] += W;
            }
        }
    }
    EXPECT_LT(mfem::GlobalLpNorm(mfem::infinity(), max_err, MPI_COMM_WORLD), tol) << "affine field";
    MPI_Allreduce(MPI_IN_PLACE, &face_w[0][0], 9, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &num_rows, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_GT(num_rows, 0);
    // Multipliers of a tied face pair cover the face (partition of unity)
    for (int a = 0; a < 3; a++) {
        const double area = LENGTH[(a + 1) % 3] * LENGTH[(a + 2) % 3];
        for (int c = 0; c < 3; c++) {
            if (!mask.face_pair[a][c]) {
                EXPECT_EQ(face_w[a][c], 0.0);
            } else {
                // Partition of unity on the whole face, also where elements lost every node's
                // multiplier and are covered by an extended neighbour (tet face corners). At
                // order 2 on triangles the vertex multipliers are outside the partition of unity
                // (their shape functions integrate to zero, theory manual §9.7).
                EXPECT_NEAR(face_w[a][c], area, 1e-12 * area) << "face " << a << " comp " << c;
            }
        }
    }

    // Smooth periodic field (period = box length along every axis)
    const mfem::Vector up = Field(s, [](const mfem::Vector& X, mfem::Vector& v) {
        const double cx = std::cos(2 * M_PI * X(0) / LENGTH[0]);
        const double sy = std::sin(2 * M_PI * X(1) / LENGTH[1]);
        const double cz = std::cos(2 * M_PI * X(2) / LENGTH[2]);
        v(0) = cx * sy + 0.3;
        v(1) = sy * cz - 0.2 * cx;
        v(2) = cz * cx + sy;
    });
    C.Mult(up, y);
    const double periodic_residual = mfem::GlobalLpNorm(
        mfem::infinity(), y.Normlinf(), MPI_COMM_WORLD);
    if (!perturb) {
        EXPECT_LT(periodic_residual, tol) << "periodic field on matching faces";
    } else {
        // Non-matching traces differ by the interpolation error, O(h^2) in the field, times W.
        EXPECT_LT(periodic_residual, 0.2 * w_max) << "periodic field on non-matching faces";
    }
}

/// D diagonal on the kept nodes (§6.3, §7): a row of node i has no entry in the column of another
/// node that carries its own multiplier in the same component. Checked at one rank, where global
/// true DOFs are local and every entry of C is in its diag block.
void CheckDiagonalD(AssemblyCase& s, const PeriodicityMask& mask) {
    const SurfaceIntegrals integrals = IntegrateSurface(*s.surface, s.pairing);
    AssembledConstraints ac = AssembleMortarConstraints(*s.surface, integrals, *s.fes, mask);
    const std::vector<RowInfo> rows = Rows(*s.surface);
    ac.row_activity.HostRead();
    // velocity true DOF (component c) -> row of that node in component c, for nodes with a row
    std::map<HYPRE_BigInt, int> row_of_column;
    for (int t = 0; t < static_cast<int>(rows.size()); t++) {
        if (ac.row_activity(t) > 0.0) {
            row_of_column[s.surface->GetVelocityTrueDof(rows[t].node, rows[t].comp)] = t;
        }
    }
    mfem::SparseMatrix diag;
    ac.C->GetDiag(diag);
    double max_off = 0.0, max_entry = 0.0;
    for (int t = 0; t < diag.Height(); t++) {
        for (int k = diag.GetI()[t]; k < diag.GetI()[t + 1]; k++) {
            const double v = std::abs(diag.GetData()[k]);
            max_entry = std::max(max_entry, v);
            auto it = row_of_column.find(diag.GetJ()[k]);
            if (it != row_of_column.end() && it->second != t) {
                // Only the non-mortar side matters: the column's node must be on the same box
                // entity level as a non-mortar node of this row's pair, i.e. it has its own row.
                const BoxLocation& a = s.surface->GetNodeLocation(rows[t].node);
                const BoxLocation& b = s.surface->GetNodeLocation(rows[it->second].node);
                if (a.NumFaces() == b.NumFaces()) {
                    max_off = std::max(max_off, v);
                }
            }
        }
    }
    // Not even round-off: the kept-kept entries are an identity and are not stored
    EXPECT_GT(max_entry, 0.0);
    EXPECT_EQ(max_off, 0.0) << "D has off-diagonal entries between kept nodes";
}

TEST_P(MortarAssemblyTest, DiagonalOnKeptNodes) {
    int nranks = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nranks);
    if (nranks != 1) {
        GTEST_SKIP() << "checked at one rank";
    }
    const auto [type, order, perturb, ordering] = GetParam();
    AssemblyCase s = MakeCase(type, order, perturb, ordering);
    CheckDiagonalD(s, PeriodicityMask::Full());
    PeriodicityMask x_only;
    x_only.face_pair = {{{true, true, true}, {false, false, false}, {false, false, false}}};
    CheckDiagonalD(s, x_only);
}

TEST_P(MortarAssemblyTest, FullPeriodicity) {
    const auto [type, order, perturb, ordering] = GetParam();
    AssemblyCase s = MakeCase(type, order, perturb, ordering);
    CheckIdentities(s, PeriodicityMask::Full(), perturb, type == mfem::Element::HEXAHEDRON);
}

TEST_P(MortarAssemblyTest, PartialMasks) {
    const auto [type, order, perturb, ordering] = GetParam();
    AssemblyCase s = MakeCase(type, order, perturb, ordering);
    // Only the x face pair, all components: no edge group ties anything, so the x faces tie their
    // whole perimeter (except the corners, which are pinned).
    PeriodicityMask x_only;
    x_only.face_pair = {{{true, true, true}, {false, false, false}, {false, false, false}}};
    CheckIdentities(s, x_only, perturb, type == mfem::Element::HEXAHEDRON);
    // x and y pairs in x and y only (z free): the z-direction edges tie x and y; the x- and z- edge
    // groups tie nothing.
    PeriodicityMask xy;
    xy.face_pair = {{{true, true, false}, {true, true, false}, {false, false, false}}};
    CheckIdentities(s, xy, perturb, type == mfem::Element::HEXAHEDRON);
}

INSTANTIATE_TEST_SUITE_P(
    Meshes,
    MortarAssemblyTest,
    ::testing::Combine(::testing::Values(mfem::Element::HEXAHEDRON, mfem::Element::TETRAHEDRON),
                       ::testing::Values(1, 2),
                       ::testing::Bool(),
                       ::testing::Values(mfem::Ordering::byNODES, mfem::Ordering::byVDIM)));

} // namespace
