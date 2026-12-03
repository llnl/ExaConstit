/**
 * @file test_rigid_mode_correction.cpp
 * @brief Checks the rigid-mode coarse correction (rigid_mode_correction.hpp, theory manual §14.8)
 *
 * A linear elastic cube (4^3 hexahedra, serial, MPI_COMM_SELF) held only at three points, like a
 * periodic box at its corners: its rigid body modes are near-null modes. With B = Jacobi:
 * - the balanced preconditioner M is symmetric;
 * - M is exact on the span of the modes: M (A t) = t;
 * - CG with M needs far fewer iterations than with B, to the same solution;
 * - the iteration count and the number of kept modes do not depend on the length unit or on the
 *   DOF ordering;
 * - modes the selection removes are dropped, and M stays symmetric and exact on the kept ones;
 * - an application equals the balanced form P r + (I - P A) B (I - A P) r, computed step by
 *   step, for a linear B that is not diagonal (the two-reduction form of the default build and
 *   the one-reduction form of the EXACONSTIT_RIGID_MODE_ONE_REDUCTION build);
 * - an operator that is not positive definite on the modes makes SetOperator() throw (the
 *   Newton step then fails and is retried) instead of aborting;
 * - in parallel (suite RigidModeCorrectionParallel, 1, 2 and 4 ranks, a ParMesh and a
 *   HypreParMatrix), M is symmetric and exact on the modes, and CG needs the iterations of the
 *   serial solve of the same problem.
 */
#include <cmath>
#include <stdexcept>

#include "periodic_bcs/rigid_mode_correction.hpp"
#include <gtest/gtest.h>

namespace {

using exaconstit::periodic::RigidModeCorrection;

struct PinnedCube {
    std::unique_ptr<mfem::Mesh> mesh;
    std::unique_ptr<mfem::H1_FECollection> fec;
    std::unique_ptr<mfem::FiniteElementSpace> fes;
    std::unique_ptr<mfem::BilinearForm> form;
    mfem::SparseMatrix A;
    mfem::Vector coords, select, diag;
};

/// Elastic cube of size `unit`, pinned at the origin (all components), at (unit, 0, 0) in y and z,
/// and at (0, unit, 0) in z: just enough to remove the rigid motions
PinnedCube MakeCube(double unit, mfem::Ordering::Type ordering) {
    PinnedCube s;
    s.mesh = std::make_unique<mfem::Mesh>(
        mfem::Mesh::MakeCartesian3D(4, 4, 4, mfem::Element::HEXAHEDRON, unit, unit, unit));
    s.fec = std::make_unique<mfem::H1_FECollection>(1, 3);
    s.fes = std::make_unique<mfem::FiniteElementSpace>(s.mesh.get(), s.fec.get(), 3, ordering);
    // Heterogeneous stiffness, in units that scale with the length like a real tangent
    mfem::FunctionCoefficient lambda([&](const mfem::Vector& x) {
        return (x(0) < 0.5 * unit ? 1.0 : 10.0) / unit;
    });
    mfem::FunctionCoefficient mu([&](const mfem::Vector& x) {
        return (x(1) < 0.5 * unit ? 1.0 : 5.0) / unit;
    });
    s.form = std::make_unique<mfem::BilinearForm>(s.fes.get());
    s.form->AddDomainIntegrator(new mfem::ElasticityIntegrator(lambda, mu));
    s.form->Assemble();
    s.form->Finalize();

    mfem::GridFunction X(s.fes.get());
    s.mesh->SetNodalFESpace(s.fes.get());
    s.mesh->GetNodes(X);
    s.coords = X;
    // The host loops below (and in the tests) read and write vectors with operator(); with a
    // device (e.g. `--device debug`) every such loop first makes its vectors valid on the host
    X.HostRead();
    mfem::Array<int> ess;
    const int nv = s.fes->GetNDofs();
    for (int v = 0; v < nv; v++) {
        double p[3];
        for (int c = 0; c < 3; c++) {
            p[c] = X(s.fes->DofToVDof(v, c));
        }
        const bool origin = std::abs(p[0]) + std::abs(p[1]) + std::abs(p[2]) < 1e-12 * unit;
        const bool x_end = std::abs(p[0] - unit) + std::abs(p[1]) + std::abs(p[2]) < 1e-12 * unit;
        const bool y_end = std::abs(p[0]) + std::abs(p[1] - unit) + std::abs(p[2]) < 1e-12 * unit;
        for (int c = 0; c < 3; c++) {
            if (origin || (x_end && c > 0) || (y_end && c == 2)) {
                ess.Append(s.fes->DofToVDof(v, c));
            }
        }
    }
    s.A = s.form->SpMat();
    s.A.HostReadWriteI();
    s.A.HostReadWriteJ();
    s.A.HostReadWriteData();
    for (int e : ess) {
        s.A.EliminateRowCol(e, mfem::Operator::DIAG_ONE);
    }
    s.select.SetSize(s.A.Height());
    s.select = 1.0;
    for (int e : ess) {
        s.select(e) = 0.0;
    }
    s.A.GetDiag(s.diag);
    return s;
}

/// y = D^-1 x
class Jacobi : public mfem::Solver {
public:
    explicit Jacobi(const mfem::Vector& d) : mfem::Solver(d.Size()), m_d(d) {}
    void SetOperator(const mfem::Operator&) override {}
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
        y.SetSize(x.Size());
        const double* X = x.HostRead();
        const double* D = m_d.HostRead();
        double* Y = y.HostWrite();
        for (int i = 0; i < x.Size(); i++) {
            Y[i] = X[i] / D[i];
        }
    }

private:
    const mfem::Vector& m_d;
};

struct CgResult {
    int iterations;
    mfem::Vector x;
};

CgResult SolveCg(const mfem::SparseMatrix& A, mfem::Solver& prec, const mfem::Vector& b) {
    mfem::CGSolver cg(MPI_COMM_SELF);
    cg.SetRelTol(1e-10);
    cg.SetAbsTol(0.0);
    cg.SetMaxIter(5000);
    cg.SetPreconditioner(prec);
    cg.SetOperator(A);
    CgResult r;
    r.x.SetSize(b.Size());
    r.x = 0.0;
    cg.Mult(b, r.x);
    EXPECT_TRUE(cg.GetConverged());
    r.iterations = cg.GetNumIterations();
    return r;
}

/// A smooth body-force-like right-hand side (zero on the pinned DOFs)
mfem::Vector RightHandSide(const PinnedCube& s) {
    mfem::Vector b(s.A.Height());
    s.select.HostRead();
    for (int i = 0; i < b.Size(); i++) {
        b(i) = s.select(i) * std::sin(1.0 + 0.37 * i);
    }
    return b;
}

TEST(RigidModeCorrection, SymmetricAndExactOnTheModes) {
    PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
    auto modes = RigidModeCorrection::RigidBodyModes(s.coords, s.select, false, MPI_COMM_SELF);
    const std::vector<mfem::Vector> modes_copy = modes;
    Jacobi jacobi(s.diag);
    RigidModeCorrection M(MPI_COMM_SELF, std::move(modes));
    M.SetPreconditioner(jacobi);
    M.SetOperator(s.A);
    EXPECT_EQ(M.NumKeptModes(), 6);

    // Symmetry: x . M y = y . M x
    mfem::Vector x(s.A.Height()), y(s.A.Height()), Mx(s.A.Height()), My(s.A.Height());
    for (int i = 0; i < x.Size(); i++) {
        x(i) = std::cos(0.3 * i);
        y(i) = std::sin(0.7 * i + 0.2);
    }
    M.Mult(x, Mx);
    M.Mult(y, My);
    EXPECT_NEAR(x * My, y * Mx, 1e-12 * std::abs(x * My));

    // Exact on the span: M (A t) = t
    for (const mfem::Vector& t : modes_copy) {
        mfem::Vector At(t.Size()), MAt(t.Size());
        s.A.Mult(t, At);
        M.Mult(At, MAt);
        MAt -= t;
        EXPECT_LT(MAt.Normlinf(), 1e-10 * t.Normlinf());
    }
}

/// Two Jacobi sweeps from zero, y = D^-1 x + D^-1 (x - A D^-1 x): linear, not diagonal
class TwoSweepJacobi : public mfem::Solver {
public:
    TwoSweepJacobi(const mfem::SparseMatrix& A, const mfem::Vector& d)
        : mfem::Solver(d.Size()), m_A(A), m_jacobi(d) {}
    void SetOperator(const mfem::Operator&) override {}
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
        mfem::Vector y1(x.Size()), r(x.Size()), y2(x.Size());
        m_jacobi.Mult(x, y1);
        m_A.Mult(y1, r);
        subtract(x, r, r);
        m_jacobi.Mult(r, y2);
        y.SetSize(x.Size());
        add(y1, y2, y);
    }

private:
    const mfem::SparseMatrix& m_A;
    Jacobi m_jacobi;
};

TEST(RigidModeCorrection, ApplicationIsTheBalancedForm) {
    PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
    const auto modes = RigidModeCorrection::RigidBodyModes(
        s.coords, s.select, false, MPI_COMM_SELF);
    TwoSweepJacobi B(s.A, s.diag);
    RigidModeCorrection M(MPI_COMM_SELF, modes);
    M.SetPreconditioner(B);
    M.SetOperator(s.A);
    ASSERT_EQ(M.NumKeptModes(), 6);

    // The reference, step by step with the raw modes U (P depends only on their span):
    // P v = U (U^T A U)^-1 U^T v, y = P r + B (r - A P r) - P A B (r - A P r)
    const int n = s.A.Height();
    const int k = static_cast<int>(modes.size());
    mfem::DenseMatrix E(k);
    std::vector<mfem::Vector> AU(k, mfem::Vector(n));
    for (int j = 0; j < k; j++) {
        s.A.Mult(modes[j], AU[j]);
        for (int i = 0; i < k; i++) {
            E(i, j) = modes[i] * AU[j];
        }
    }
    mfem::DenseMatrixInverse E_inv(E);
    auto project = [&](const mfem::Vector& v, mfem::Vector& Pv) {
        mfem::Vector Utv(k), c(k);
        for (int i = 0; i < k; i++) {
            Utv(i) = modes[i] * v;
        }
        E_inv.Mult(Utv, c);
        Pv.SetSize(n);
        Pv = 0.0;
        for (int i = 0; i < k; i++) {
            Pv.Add(c(i), modes[i]);
        }
    };
    mfem::Vector r(n), Pr, APr(n), u(n), z(n), Az(n), PAz, reference(n), y(n);
    // Host loop: the modes moved select to the device (`--device debug`)
    s.select.HostRead();
    for (int i = 0; i < n; i++) {
        r(i) = s.select(i) * std::cos(0.3 * i + 0.1);
    }
    project(r, Pr);
    s.A.Mult(Pr, APr);
    subtract(r, APr, u);
    B.Mult(u, z);
    s.A.Mult(z, Az);
    project(Az, PAz);
    add(Pr, z, reference);
    reference -= PAz;

    M.Mult(r, y);
    y -= reference;
    EXPECT_LT(y.Normlinf(), 1e-11 * reference.Normlinf());
}

TEST(RigidModeCorrection, IndefiniteOperatorThrows) {
    PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
    const auto modes = RigidModeCorrection::RigidBodyModes(
        s.coords, s.select, false, MPI_COMM_SELF);
    Jacobi jacobi(s.diag);
    RigidModeCorrection M(MPI_COMM_SELF, modes);
    M.SetPreconditioner(jacobi);
    // -A: every mode has negative energy, as with the tangent of a diverging Newton iterate
    // (an operator, not a scaled copy of the matrix: no host loop under `--device debug`)
    mfem::ScaledOperator minus_A(&s.A, -1.0);
    EXPECT_THROW(M.SetOperator(minus_A), std::runtime_error);
    // The object stays usable: the next operator sets it up again
    M.SetOperator(s.A);
    EXPECT_EQ(M.NumKeptModes(), 6);
}

TEST(RigidModeCorrection, CutsIterationsWithoutChangingTheSolution) {
    PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
    const mfem::Vector b = RightHandSide(s);
    Jacobi jacobi(s.diag);
    const CgResult plain = SolveCg(s.A, jacobi, b);
    RigidModeCorrection M(
        MPI_COMM_SELF,
        RigidModeCorrection::RigidBodyModes(s.coords, s.select, false, MPI_COMM_SELF));
    M.SetPreconditioner(jacobi);
    const CgResult corrected = SolveCg(s.A, M, b);
    std::cout << "  CG iterations, Jacobi " << plain.iterations << ", with the rigid modes "
              << corrected.iterations << "\n";
    EXPECT_LT(corrected.iterations, 0.7 * plain.iterations);
    mfem::Vector diff(plain.x);
    diff -= corrected.x;
    EXPECT_LT(diff.Normlinf(), 1e-7 * plain.x.Normlinf());
}

TEST(RigidModeCorrection, LengthUnitAndOrderingDoNotMatter) {
    int reference = -1;
    for (const auto ordering : {mfem::Ordering::byNODES, mfem::Ordering::byVDIM}) {
        for (const double unit : {1e-6, 1.0, 1e6}) {
            PinnedCube s = MakeCube(unit, ordering);
            const mfem::Vector b = RightHandSide(s);
            Jacobi jacobi(s.diag);
            RigidModeCorrection M(
                MPI_COMM_SELF,
                RigidModeCorrection::RigidBodyModes(
                    s.coords, s.select, ordering == mfem::Ordering::byVDIM, MPI_COMM_SELF));
            M.SetPreconditioner(jacobi);
            const CgResult r = SolveCg(s.A, M, b);
            EXPECT_EQ(M.NumKeptModes(), 6) << "unit " << unit;
            if (reference < 0) {
                reference = r.iterations;
            }
            // Same problem up to scaling and a permutation: the iteration count may differ only
            // by round-off effects
            EXPECT_NEAR(r.iterations, reference, 2) << "unit " << unit << " ordering " << ordering;
        }
    }
}

// Select only the z components: the x and y translations and the rotation about z vanish and are
// dropped; the z translation and the z parts of the x and y rotations stay. The last vanished
// mode is replaced by a combination of two kept ones, which the Gram-Schmidt pass must drop too
// (a non-zero mode that keeps nothing of its norm once projected off the kept ones)
TEST(RigidModeCorrection, DropsModesTheSelectionRemoves) {
    PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
    const int n = s.A.Height(), nv = n / 3;
    s.select.HostReadWrite();
    for (int i = 0; i < 2 * nv; i++) {
        s.select(i) = 0.0; // byNODES: x then y then z components
    }
    auto modes = RigidModeCorrection::RigidBodyModes(s.coords, s.select, false, MPI_COMM_SELF);
    std::vector<int> kept, vanished;
    for (int k = 0; k < static_cast<int>(modes.size()); k++) {
        (modes[k].Normlinf() == 0.0 ? vanished : kept).push_back(k);
    }
    ASSERT_EQ(kept.size(), 3u);
    ASSERT_EQ(vanished.size(), 3u);
    ASSERT_GT(vanished.back(), kept[1]); // processed after the two it combines
    modes[vanished.back()] = modes[kept[0]];
    modes[vanished.back()].Add(-2.0, modes[kept[1]]);
    const std::vector<mfem::Vector> modes_copy = modes;
    Jacobi jacobi(s.diag);
    RigidModeCorrection M(MPI_COMM_SELF, std::move(modes));
    M.SetPreconditioner(jacobi);
    M.SetOperator(s.A);
    EXPECT_EQ(M.NumKeptModes(), 3);
    mfem::Vector x(n), y(n), Mx(n), My(n);
    for (int i = 0; i < n; i++) {
        x(i) = std::cos(0.3 * i);
        y(i) = std::sin(0.7 * i + 0.2);
    }
    M.Mult(x, Mx);
    M.Mult(y, My);
    EXPECT_NEAR(x * My, y * Mx, 1e-12 * std::abs(x * My));
    int nonzero = 0;
    for (const mfem::Vector& t : modes_copy) {
        if (t.Normlinf() == 0.0) {
            continue;
        }
        nonzero++;
        mfem::Vector At(n), MAt(n);
        s.A.Mult(t, At);
        M.Mult(At, MAt);
        MAt -= t;
        EXPECT_LT(MAt.Normlinf(), 1e-10 * t.Normlinf());
    }
    EXPECT_EQ(nonzero, 4); // three kept modes and their combination, exact on the kept span
}

/// Smooth right-hand side from the coordinates, the same function in the serial and parallel runs
double SmoothLoad(const double* p, int c) {
    return std::sin(1.0 + 3.0 * p[0] + 5.0 * p[1] + 7.0 * p[2] + c);
}

/// Pinned at the origin (all), at (1, 0, 0) in y and z and at (0, 1, 0) in z, as MakeCube
bool Pinned(const double* p, int c) {
    const bool origin = std::abs(p[0]) + std::abs(p[1]) + std::abs(p[2]) < 1e-12;
    const bool x_end = std::abs(p[0] - 1.0) + std::abs(p[1]) + std::abs(p[2]) < 1e-12;
    const bool y_end = std::abs(p[0]) + std::abs(p[1] - 1.0) + std::abs(p[2]) < 1e-12;
    return origin || (x_end && c > 0) || (y_end && c == 2);
}

/// y = D^-1 x on a parallel diagonal
class ParJacobi : public mfem::Solver {
public:
    explicit ParJacobi(const mfem::Vector& d) : mfem::Solver(d.Size()), m_d(d) {}
    void SetOperator(const mfem::Operator&) override {}
    void Mult(const mfem::Vector& x, mfem::Vector& y) const override {
        y.SetSize(x.Size());
        const double* X = x.HostRead();
        const double* D = m_d.HostRead();
        double* Y = y.HostWrite();
        for (int i = 0; i < x.Size(); i++) {
            Y[i] = X[i] / D[i];
        }
    }

private:
    const mfem::Vector& m_d;
};

TEST(RigidModeCorrectionParallel, MatchesTheSerialSolve) {
    // Serial reference: the 4^3 cube on every rank, alone
    int serial_iterations = 0;
    {
        PinnedCube s = MakeCube(1.0, mfem::Ordering::byNODES);
        const int n = s.A.Height(), nv = n / 3;
        mfem::Vector b(n);
        s.coords.HostRead();
        s.select.HostRead();
        for (int v = 0; v < nv; v++) {
            const double p[3] = {s.coords(v), s.coords(nv + v), s.coords(2 * nv + v)};
            for (int c = 0; c < 3; c++) {
                b(c * nv + v) = s.select(c * nv + v) * SmoothLoad(p, c);
            }
        }
        Jacobi jacobi(s.diag);
        RigidModeCorrection M(
            MPI_COMM_SELF,
            RigidModeCorrection::RigidBodyModes(s.coords, s.select, false, MPI_COMM_SELF));
        M.SetPreconditioner(jacobi);
        serial_iterations = SolveCg(s.A, M, b).iterations;
    }

    mfem::Mesh serial_mesh = mfem::Mesh::MakeCartesian3D(
        4, 4, 4, mfem::Element::HEXAHEDRON, 1.0, 1.0, 1.0);
    mfem::ParMesh mesh(MPI_COMM_WORLD, serial_mesh);
    mfem::H1_FECollection fec(1, 3);
    mfem::ParFiniteElementSpace fes(&mesh, &fec, 3, mfem::Ordering::byNODES);
    mesh.SetNodalFESpace(&fes);
    mfem::ParGridFunction X(&fes);
    mesh.GetNodes(X);
    mfem::Vector coords;
    X.GetTrueDofs(coords);
    const int n = fes.GetTrueVSize(), nv = n / 3;
    mfem::Array<int> ess;
    mfem::Vector select(n), b(n);
    coords.HostRead();
    for (int v = 0; v < nv; v++) {
        const double p[3] = {coords(v), coords(nv + v), coords(2 * nv + v)};
        for (int c = 0; c < 3; c++) {
            const bool pinned = Pinned(p, c);
            if (pinned) {
                ess.Append(c * nv + v);
            }
            select(c * nv + v) = pinned ? 0.0 : 1.0;
            b(c * nv + v) = pinned ? 0.0 : SmoothLoad(p, c);
        }
    }
    mfem::FunctionCoefficient lambda([](const mfem::Vector& x) {
        return x(0) < 0.5 ? 1.0 : 10.0;
    });
    mfem::FunctionCoefficient mu([](const mfem::Vector& x) {
        return x(1) < 0.5 ? 1.0 : 5.0;
    });
    mfem::ParBilinearForm form(&fes);
    form.AddDomainIntegrator(new mfem::ElasticityIntegrator(lambda, mu));
    form.Assemble();
    form.Finalize();
    mfem::HypreParMatrix A;
    form.FormSystemMatrix(ess, A);
    mfem::Vector diag;
    A.GetDiag(diag);

    auto modes = RigidModeCorrection::RigidBodyModes(coords, select, false, MPI_COMM_WORLD);
    const std::vector<mfem::Vector> modes_copy = modes;
    ParJacobi jacobi(diag);
    RigidModeCorrection M(MPI_COMM_WORLD, std::move(modes));
    M.SetPreconditioner(jacobi);
    M.SetOperator(A);
    EXPECT_EQ(M.NumKeptModes(), 6);

    // Symmetry and exactness, with global inner products
    mfem::Vector x(n), y(n), Mx(n), My(n);
    coords.HostRead();
    for (int v = 0; v < nv; v++) {
        const double p[3] = {coords(v), coords(nv + v), coords(2 * nv + v)};
        for (int c = 0; c < 3; c++) {
            x(c * nv + v) = std::cos(2.0 * p[0] - p[1] + 3.0 * p[2] + c);
            y(c * nv + v) = std::sin(p[0] + 4.0 * p[1] - 2.0 * p[2] + 0.5 * c);
        }
    }
    M.Mult(x, Mx);
    M.Mult(y, My);
    const double xMy = mfem::InnerProduct(MPI_COMM_WORLD, x, My);
    EXPECT_NEAR(xMy, mfem::InnerProduct(MPI_COMM_WORLD, y, Mx), 1e-12 * std::abs(xMy));
    for (const mfem::Vector& t : modes_copy) {
        mfem::Vector At(n), MAt(n);
        A.Mult(t, At);
        M.Mult(At, MAt);
        MAt -= t;
        double err = MAt.Normlinf(), scale = t.Normlinf();
        MPI_Allreduce(MPI_IN_PLACE, &err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &scale, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        EXPECT_LT(err, 1e-10 * scale);
    }

    mfem::CGSolver cg(MPI_COMM_WORLD);
    cg.SetRelTol(1e-10);
    cg.SetAbsTol(0.0);
    cg.SetMaxIter(5000);
    cg.SetPreconditioner(M);
    cg.SetOperator(A);
    mfem::Vector u(n);
    u = 0.0;
    cg.Mult(b, u);
    EXPECT_TRUE(cg.GetConverged());
    // The same problem as the serial one (Jacobi is point-wise, the modes and the load come from
    // the coordinates), so the same iterations up to round-off
    EXPECT_NEAR(cg.GetNumIterations(), serial_iterations, 2);
}

} // namespace
